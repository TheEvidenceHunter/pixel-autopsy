"""Evidence intake, isolation and a hash-chained chain-of-custody log.

"Read-only" is enforced with file permissions and verified by re-hashing. A user
with administrator rights can still change permissions, and can rewrite a local
log. For real casework, also write the head hash to external WORM storage.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .. import config

_LOCK = threading.Lock()
ID_RE = re.compile(r"^PA-\d{8}-[0-9A-F]{12}$")

SIGNATURES = [
    (b"\xff\xd8\xff", "image/jpeg", ".jpg"),
    (b"\x89PNG\r\n\x1a\n", "image/png", ".png"),
    (b"II*\x00", "image/tiff", ".tif"),
    (b"MM\x00*", "image/tiff", ".tif"),
    (b"BM", "image/bmp", ".bmp"),
]


class EvidenceError(ValueError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def sniff(head: bytes) -> tuple[str, str]:
    """MIME type from magic bytes; the client's filename and header are not trusted."""
    for sig, mime, ext in SIGNATURES:
        if head.startswith(sig):
            return mime, ext
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp", ".webp"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "video/x-msvideo", ".avi"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"heic", b"heix", b"mif1", b"avif"):
            raise EvidenceError("HEIC/AVIF is not supported. Analyse a supported original.")
        return ("video/quicktime", ".mov") if brand == b"qt  " else ("video/mp4", ".mp4")
    raise EvidenceError("Unsupported file type (JPEG, PNG, TIFF, BMP, WEBP, MP4, MOV, AVI).")


def case_dir(evidence_id: str) -> Path:
    if not ID_RE.match(evidence_id):
        raise EvidenceError("Invalid evidence ID")
    d = config.DATA_DIR / evidence_id
    if not d.is_dir():
        raise EvidenceError("Unknown evidence ID")
    return d


def hash_file(path: Path) -> tuple[str, str]:
    h256, h512 = hashlib.sha256(), hashlib.sha512()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h256.update(chunk)
            h512.update(chunk)
    return h256.hexdigest(), h512.hexdigest()


def _entry_hash(entry: dict) -> str:
    body = {k: v for k, v in entry.items() if k != "entry_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def read_log(evidence_id: str) -> list[dict]:
    p = case_dir(evidence_id) / "custody.jsonl"
    return [json.loads(line) for line in p.read_text("utf-8").splitlines() if line]


def log_event(evidence_id: str, action: str, **details) -> dict:
    with _LOCK:
        path = case_dir(evidence_id) / "custody.jsonl"
        prev = read_log(evidence_id)[-1]["entry_sha256"] if path.exists() else "0" * 64
        entry = {"timestamp_utc": utc_now(), "action": action, "details": details, "prev_sha256": prev}
        entry["entry_sha256"] = _entry_hash(entry)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry


def ingest(stream, filename: str, investigator: str) -> dict:
    """Stream to disk while hashing, then lock the file read-only."""
    investigator = investigator.strip()[:120]
    if not investigator:
        raise EvidenceError("Investigator name is required.")
    received = utc_now()
    evidence_id = f"PA-{received[:10].replace('-', '')}-{uuid.uuid4().hex[:12].upper()}"
    d = config.DATA_DIR / evidence_id
    (d / "original").mkdir(parents=True, mode=0o700)
    tmp = d / "original" / "incoming.part"
    h256, h512, size, head = hashlib.sha256(), hashlib.sha512(), 0, b""
    try:
        with open(tmp, "xb") as out:
            while chunk := stream.read(1 << 20):
                size += len(chunk)
                if size > config.MAX_UPLOAD_BYTES:
                    raise EvidenceError("File exceeds the upload limit.")
                head = head or chunk[:32]
                h256.update(chunk)
                h512.update(chunk)
                out.write(chunk)
        mime, ext = sniff(head)
    except Exception:
        tmp.unlink(missing_ok=True)
        (d / "original").rmdir()
        d.rmdir()
        raise
    final = d / "original" / f"evidence{ext}"
    tmp.rename(final)
    os.chmod(final, stat.S_IRUSR | stat.S_IRGRP)
    os.chmod(final.parent, stat.S_IRUSR | stat.S_IXUSR)

    # keep only the base name, strip control characters
    safe_name = "".join(c for c in Path(filename.replace("\\", "/")).name if c.isprintable())[:200] or "unnamed"
    record = {
        "evidence_id": evidence_id, "investigator": investigator, "file_name": safe_name,
        "size_bytes": size, "mime_type": mime, "received_utc": received,
        "sha256": h256.hexdigest(), "sha512": h512.hexdigest(),
    }
    (d / "record.json").write_text(json.dumps(record, indent=2), "utf-8")
    os.chmod(d / "record.json", stat.S_IRUSR)
    log_event(evidence_id, "EVIDENCE_RECEIVED_AND_LOCKED", **{k: v for k, v in record.items() if k != "evidence_id"})
    return record


def load_record(evidence_id: str) -> dict:
    return json.loads((case_dir(evidence_id) / "record.json").read_text("utf-8"))


def original_path(evidence_id: str) -> Path:
    return next((case_dir(evidence_id) / "original").glob("evidence.*"))


def verify(evidence_id: str, purpose: str) -> dict:
    """Re-hash the file and check the log chain against the intake record."""
    rec, log = load_record(evidence_id), read_log(evidence_id)
    s256, s512 = hash_file(original_path(evidence_id))
    chain_ok, prev = True, "0" * 64
    for e in log:
        chain_ok &= e["prev_sha256"] == prev and e["entry_sha256"] == _entry_hash(e)
        prev = e["entry_sha256"]
    intake = log[0]["details"]
    result = {
        "file_intact": s256 == rec["sha256"] == intake["sha256"] and s512 == rec["sha512"] == intake["sha512"],
        "log_chain_intact": bool(chain_ok), "checked_utc": utc_now(),
    }
    log_event(evidence_id, "INTEGRITY_CHECK", purpose=purpose, **result)
    return result
