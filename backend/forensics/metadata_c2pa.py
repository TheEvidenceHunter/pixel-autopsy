"""Metadata, C2PA Content Credentials, generator markers, JPEG tables and hex view."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image

from .common import LayerResult

GENERATORS = ["midjourney", "stable diffusion", "stablediffusion", "dall-e", "dall·e", "firefly", "flux",
              "comfyui", "automatic1111", "novelai", "imagen", "ideogram", "leonardo.ai", "gpt-image"]
EDITORS = ["photoshop", "gimp", "lightroom", "affinity", "pixelmator", "snapseed", "canva", "paint.net",
           "picsart", "facetune"]
AI_SOURCE_TYPES = ("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia")

# IJG (libjpeg) Annex K base tables, natural order
BASE_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99])


def ijg_match(table: list[int]) -> tuple[int, float]:
    """Closest libjpeg quality and mean absolute error against that table."""
    t = np.array(table)
    best = (0, 1e9)
    for q in range(1, 101):
        s = 5000 // q if q < 50 else 200 - 2 * q
        ref = np.clip((BASE_LUMA * s + 50) // 100, 1, 255)
        # compare sorted values so the result does not depend on zigzag/natural order
        err = float(np.abs(np.sort(ref) - np.sort(t)).mean())
        if err < best[1]:
            best = (q, err)
    return best


def jpeg_segments(data: bytes) -> list[tuple[int, int, bytes]]:
    """(marker, offset, payload) for each header segment up to start-of-scan."""
    out, i = [], 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        length = int.from_bytes(data[i + 2:i + 4], "big")
        out.append((marker, i, data[i + 4:i + 2 + length]))
        if marker == 0xDA:
            break
        i += 2 + length
    return out


def hex_dump(data: bytes, limit: int = 1024) -> str:
    lines = []
    for off in range(0, min(len(data), limit), 16):
        row = data[off:off + 16]
        text = "".join(chr(c) if 32 <= c < 127 else "." for c in row)
        lines.append(f"{off:08X}  {row.hex(' '):<47}  {text}")
    return "\n".join(lines)


def read_c2pa(path: Path, data: bytes) -> dict:
    marker = any(s in data for s in (b"c2pa", b"C2PA"))
    try:
        import c2pa
        try:
            with c2pa.Reader(str(path)) as reader:
                store = json.loads(reader.json())
        except Exception as exc:  # the library raises when there is no manifest
            name = type(exc).__name__ + str(exc)
            if "ManifestNotFound" in name or "no JUMBF" in name:
                return {"present": False, "parser": "c2pa-python", "byte_marker": marker}
            return {"present": marker, "parser": "c2pa-python", "error": str(exc)[:300], "byte_marker": marker}
        active = store.get("manifests", {}).get(store.get("active_manifest"), {})
        blob = json.dumps(store)
        return {
            "present": True, "parser": "c2pa-python",
            "validation_state": store.get("validation_state", "unknown"),
            "validation_status": [v.get("code") for v in store.get("validation_status", [])][:10],
            "claim_generator": active.get("claim_generator")
            or ", ".join(x.get("name", "") for x in active.get("claim_generator_info", [])),
            "signer": (active.get("signature_info") or {}).get("issuer"),
            "declares_ai": any(t in blob for t in AI_SOURCE_TYPES),
        }
    except ImportError:
        return {"present": marker, "parser": "byte-scan fallback (c2pa-python not installed)",
                "byte_marker": marker}


def analyze(path: Path, mime: str) -> LayerResult:
    r = LayerResult("metadata", "Metadata, Provenance & JPEG Tables", "declared")
    data = path.read_bytes()
    exif, text_fields, info = {}, {}, {}
    if mime.startswith("image/"):
        with Image.open(io.BytesIO(data)) as im:
            info = {"format": im.format, "width": im.width, "height": im.height, "mode": im.mode}
            ex = im.getexif()
            for src in (ex, ex.get_ifd(0x8769)):
                for tag, val in src.items():
                    if tag in (0x8769, 0x8825, 0x927C):
                        continue
                    exif[ExifTags.TAGS.get(tag, hex(tag))] = str(val)[:300]
            if ex.get_ifd(0x8825):
                exif["GPS"] = "present (coordinates not extracted)"
            text_fields = {str(k): str(v)[:1500] for k, v in im.info.items()
                           if isinstance(v, (str, bytes)) and k not in ("exif", "icc_profile")}
            qtables = {int(k): list(v) for k, v in getattr(im, "quantization", {}).items()}
    else:
        qtables = {}

    c2 = read_c2pa(path, data)
    head = data[:262144] + data[-65536:]
    # only declared metadata is searched, never compressed pixel data (random bytes would match)
    declared = " ".join([*exif.values(), *text_fields.values(), *text_fields.keys()]).lower()
    start = head.find(b"<x:xmpmeta")
    if start >= 0:
        declared += head[start:head.find(b"</x:xmpmeta>", start) + 12].decode("utf-8", "ignore").lower()

    gens = [g for g in GENERATORS if g in declared]
    if "parameters" in text_fields and "steps:" in text_fields["parameters"].lower():
        gens.append("Stable Diffusion generation parameters")
    if "workflow" in text_fields or "prompt" in text_fields:
        gens.append("embedded generation prompt/workflow")
    if any(t.lower() in declared for t in AI_SOURCE_TYPES):
        gens.append("IPTC digital source type: AI-generated")
    editors = [e for e in EDITORS if e in declared]

    jpeg = {}
    if mime == "image/jpeg" and qtables:
        q, err = ijg_match(qtables[0])
        segs = jpeg_segments(data)
        markers = [f"FF{m:02X}@0x{o:X}" for m, o, _ in segs]
        app_ids = [p[:12].split(b"\0")[0].decode("latin1", "ignore") for m, _, p in segs if 0xE0 <= m <= 0xEF]
        if any(a.startswith("Photoshop") or a == "Adobe" for a in app_ids):
            signature = "Adobe software segments present"
        elif exif.get("Make", "").lower().startswith("apple") and err > 0.5:
            signature = "Custom tables with Apple EXIF (consistent with an iPhone camera original)"
        elif err <= 0.5 and not exif:
            signature = ("Standard libjpeg tables and no EXIF: typical of messaging apps (e.g. WhatsApp), "
                         "social platforms or script re-saves")
        elif err <= 0.5:
            signature = "Standard libjpeg tables (software encoder)"
        else:
            signature = "Custom tables (camera firmware or specific software); no unique attribution"
        jpeg = {"quantization_tables": qtables, "closest_ijg_quality": q, "ijg_mean_abs_error": round(err, 2),
                "heuristic_signature": signature, "markers": markers, "app_segments": app_ids,
                "progressive": any(m == 0xC2 for m, _, _ in segs)}
        r.findings.append(f"JPEG tables: closest libjpeg quality {q} (error {err:.2f}). {signature}.")

    r.metrics = {"image": info, "exif": exif, "text_fields": text_fields, "jpeg": jpeg, "c2pa": c2,
                 "generator_markers": gens, "editor_markers": editors,
                 "synthid": "NOT CHECKED - SynthID can only be detected with Google's own detector.",
                 "hex_header": hex_dump(data)}

    score = 0.0
    if c2.get("present") and not c2.get("error"):
        state = str(c2.get("validation_state", ""))
        r.findings.append(f"C2PA manifest found; validation state: {state}; signer: {c2.get('signer') or 'n/a'}.")
        if state == "Invalid":
            score = max(score, 0.8)
            r.findings.append("Content Credentials FAIL validation: the file may have changed after signing.")
        if c2.get("declares_ai"):
            score = 0.97
            r.findings.append("Content Credentials declare AI-generated or AI-composited media.")
    elif c2.get("present"):
        r.findings.append("C2PA markers found but the manifest could not be validated.")
        score = 0.4
    else:
        r.findings.append("No C2PA Content Credentials (normal for most files).")
    if gens:
        score = max(score, 0.95)
        r.findings.append("Metadata names an AI generator or generation data: " + ", ".join(sorted(set(gens))) + ".")
    if editors:
        score = max(score, 0.45)
        r.findings.append("Editing software recorded in metadata: " + ", ".join(editors)
                          + " (editing does not by itself mean deception).")
    if not exif and mime == "image/jpeg":
        r.findings.append("No EXIF data (stripped or never present).")
    r.grade(score)
    return r
