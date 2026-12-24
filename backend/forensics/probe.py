"""Examiner-selected region compared with every same-sized window of the image."""
import cv2
import numpy as np
import pywt

from . import evidence, pipeline, video_analyzer
from .common import gray_f32


def _maps(img):
    g = gray_f32(img)
    _, (_, _, hh) = pywt.dwt2(g, "db2", mode="periodization")
    noise = cv2.resize(np.abs(hh).astype(np.float32), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    ela = cv2.absdiff(img, cv2.imdecode(buf, cv2.IMREAD_COLOR)).astype(np.float32).mean(axis=2)
    detail = np.abs(cv2.Laplacian(g, cv2.CV_32F))
    return {"noise": noise, "ela": ela, "detail": detail, "brightness": g}


def probe(evidence_id: str, x: int, y: int, w: int, h: int, note: str = "") -> dict:
    record = evidence.load_record(evidence_id)
    if not evidence.verify(evidence_id, "region probe")["file_intact"]:
        raise evidence.EvidenceError("INTEGRITY FAILURE: stored file no longer matches its intake hash.")
    path = evidence.original_path(evidence_id)
    if record["mime_type"].startswith("video/"):
        img = video_analyzer.analyze(path)[1]
    else:
        img = pipeline.load_image(path)
    H, W = img.shape[:2]
    x, y = max(0, min(x, W - 1)), max(0, min(y, H - 1))
    w, h = min(w, W - x), min(h, H - y)
    if w < 16 or h < 16:
        raise evidence.EvidenceError("Select a region of at least 16x16 pixels.")
    metrics = {}
    for name, m in _maps(img).items():
        means = cv2.boxFilter(m, -1, (w, h), anchor=(0, 0), borderType=cv2.BORDER_REFLECT)
        windows = means[:H - h + 1:max(1, h // 4), :W - w + 1:max(1, w // 4)]
        value = float(m[y:y + h, x:x + w].mean())
        below = float((windows < value).mean() + 0.5 * (windows == value).mean())
        metrics[name] = {"value": round(value, 2), "image_median": round(float(np.median(windows)), 2),
                         "percentile": round(100 * below)}
    out = {"region": {"x": x, "y": y, "w": w, "h": h}, "note": note.strip()[:300], "metrics": metrics}
    evidence.log_event(evidence_id, "REGION_PROBE", **out)
    return out
