"""Questioned image vs. reference images from a suspected camera.

PRNU: fingerprint K is estimated from the references; the statistic is PCE
(peak-to-correlation energy) at zero shift. It only works for unresized, uncropped
images of identical size and orientation. Use 30+ references (flat, bright scenes
are best); a handful gives a weak fingerprint and a negative result means little.
"""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image

from . import evidence, pipeline, prnu
from .common import gray_f32

CROP = 2048          # same top-left aligned crop for every image, bounds memory
PCE_THRESHOLD = 60   # threshold commonly used in the PRNU literature
MIN_REFERENCES = 30


def pce(residual: np.ndarray, expected: np.ndarray) -> float:
    a, b = residual - residual.mean(), expected - expected.mean()
    cc = np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))))
    peak = cc[0, 0]
    mask = np.ones(cc.shape, bool)
    for dy in range(-5, 6):
        mask[dy, -5:] = False
        mask[dy, :6] = False
    energy = float(np.mean(cc[mask] ** 2))
    return float(np.sign(peak) * peak ** 2 / energy) if energy > 0 else 0.0


def same_shot(a: np.ndarray, b: np.ndarray) -> bool:
    """True when two files show the same picture (re-saved or edited copy), which would
    correlate through shared pixels rather than through the camera."""
    x, y = (cv2.resize(gray_f32(i), (64, 64), interpolation=cv2.INTER_AREA).ravel() for i in (a, b))
    if x.std() < 2 or y.std() < 2:   # flat frames are good references, not copies
        return False
    return float(np.corrcoef(x, y)[0, 1]) > 0.9


def _meta(data: bytes) -> dict:
    with Image.open(io.BytesIO(data)) as im:
        ex = im.getexif()
        tags = {ExifTags.TAGS.get(k, k): str(v).strip("\0 ") for k, v in ex.items()}
        return {"size": list(im.size), "format": im.format, "make": tags.get("Make"), "model": tags.get("Model"),
                "software": tags.get("Software"),
                "dqt": [list(v) for _, v in sorted(getattr(im, "quantization", {}).items())]}


def compare(evidence_id: str, references: list[tuple[str, bytes]]) -> dict:
    record = evidence.load_record(evidence_id)
    if not record["mime_type"].startswith("image/"):
        raise evidence.EvidenceError("Reference comparison works on still images only.")
    if not evidence.verify(evidence_id, "reference comparison")["file_intact"]:
        raise evidence.EvidenceError("INTEGRITY FAILURE: stored file no longer matches its intake hash.")
    if not 1 <= len(references) <= 60:
        raise evidence.EvidenceError("Choose between 1 and 60 reference images.")
    path = evidence.original_path(evidence_id)
    q_img, q = pipeline.load_image(path), _meta(path.read_bytes())

    num = den = None
    used, listed, dqt_match, model_match = 0, [], 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (name, data) in enumerate(references):
            import hashlib
            f = Path(tmp) / f"ref{i}"
            f.write_bytes(data)
            try:
                evidence.sniff(data[:32])
                img, m = pipeline.load_image(f), _meta(data)
            except (evidence.EvidenceError, OSError) as exc:
                raise evidence.EvidenceError(f"Reference '{Path(name).name}': {exc}") from exc
            entry = {"file_name": Path(name).name[:200], "sha256": hashlib.sha256(data).hexdigest(),
                     "duplicate_of_questioned": False, "used_for_prnu": False}
            entry["duplicate_of_questioned"] = entry["sha256"] == record["sha256"] or same_shot(img, q_img)
            listed.append(entry)
            if entry["duplicate_of_questioned"]:
                continue
            dqt_match += bool(q["dqt"]) and m["dqt"] == q["dqt"]
            model_match += bool(q["model"]) and (m["make"], m["model"]) == (q["make"], q["model"])
            if img.shape == q_img.shape:
                g = gray_f32(img[:CROP, :CROP])
                if num is None:
                    num, den = np.zeros_like(g), np.ones_like(g)
                num += prnu.noise_residual(g) * g
                den += g * g
                used += 1
                entry["used_for_prnu"] = True

    compared = sum(not e["duplicate_of_questioned"] for e in listed)
    if not compared:
        raise evidence.EvidenceError("Every reference is the same picture as the questioned file. "
                                     "Use other photos taken by the suspected camera.")
    out = {"references": listed, "prnu_references_used": used, "pce": None, "pce_threshold": PCE_THRESHOLD,
           "questioned": {k: q[k] for k in ("size", "make", "model", "software")},
           "identical_jpeg_tables": f"{dqt_match}/{compared}" if q["dqt"] else "not a JPEG",
           "same_exif_camera": f"{model_match}/{compared}" if q["model"] else "no camera model in questioned file",
           "notes": []}
    if not used:
        out["prnu_result"] = "not_possible"
        out["notes"].append("No reference has the same pixel size and orientation, so sensor noise cannot be compared.")
    else:
        g = gray_f32(q_img[:CROP, :CROP])
        value = pce(prnu.noise_residual(g), g * (num / den).astype(np.float32))
        out["pce"] = round(value, 1)
        out["prnu_result"] = "match" if value > PCE_THRESHOLD else "no_match"
        out["notes"].append("Sensor noise correlates with the reference camera." if value > PCE_THRESHOLD else
                            "No sensor-noise correlation. This does not exclude the camera (resizing, cropping, "
                            "recompression or too few references all destroy it).")
        if used < MIN_REFERENCES:
            out["notes"].append(f"Only {used} usable reference(s); at least {MIN_REFERENCES} are recommended, "
                                "so treat this as indicative only.")
    skipped = len(listed) - compared
    if skipped:
        out["notes"].append(f"{skipped} reference(s) excluded: same picture as the questioned file.")
    out["notes"].append("Matching JPEG tables or EXIF are weak evidence: many devices share them and EXIF is editable.")
    evidence.log_event(evidence_id, "REFERENCE_COMPARISON", **out)
    return out
