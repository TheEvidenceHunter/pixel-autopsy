"""Layer 6: temporal consistency of video.

For each sampled key frame a short run of consecutive frames is decoded. Noise and
edge statistics that oscillate inside a continuous shot are flagged. This is a
flicker screen, not a face-swap detector.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .common import LayerResult, data_uri, fit

RUN = 12          # consecutive frames analysed per key frame
MAX_KEYS = 20


def keyframe_indices(path: Path, total: int, fps: float) -> tuple[list[int], str]:
    if shutil.which("ffprobe"):
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0",
                 "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", str(path)],
                capture_output=True, text=True, timeout=120, check=True).stdout
            pkts = [line.split(",") for line in out.splitlines() if "," in line]
            times = sorted((float(p[0]), "K" in p[1]) for p in pkts if p[0] not in ("", "N/A"))
            idx = [i for i, (_, key) in enumerate(times) if key]
            if len(idx) >= 4:
                return idx, "I-frames (ffprobe)"
        except (subprocess.SubprocessError, ValueError):
            pass
    step = max(RUN, total // MAX_KEYS)
    return list(range(0, max(total - RUN, 1), step)), "uniform sampling (too few I-frames or ffprobe unavailable)"


def _stats(frame: np.ndarray) -> tuple[float, float, np.ndarray]:
    g = cv2.cvtColor(fit(frame, 960), cv2.COLOR_BGR2GRAY)
    res = g.astype(np.float32) - cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)
    noise = float(np.median(np.abs(res))) + float(np.abs(res).mean())
    edges = float(cv2.Canny(g, 60, 150).mean() / 255)
    hist = cv2.calcHist([g], [0], None, [64], [0, 256])
    return noise, edges, cv2.normalize(hist, None).flatten()


def analyze(path: Path) -> tuple[LayerResult, np.ndarray | None]:
    """Returns the layer result and the first key frame (for the still-image layers)."""
    r = LayerResult("temporal", "Video Temporal Consistency", "temporal")
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not cap.isOpened() or total < 2:
        cap.release()
        return r.skip("Video could not be decoded.", "error"), None
    keys, method = keyframe_indices(path, total, fps)
    keys = keys[:: max(1, len(keys) // MAX_KEYS)][:MAX_KEYS]

    first, thumbs, events, series, analysed = None, [], [], [], 0
    for k in keys:
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        run = []
        for _ in range(RUN):
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[0] * frame.shape[1] > 40_000_000:
                break
            if first is None:
                first = frame.copy()
            if not run:
                thumbs.append((k, fit(frame, 240)))
            run.append(_stats(frame))
        analysed += len(run)
        if len(run) < 5:
            continue
        noise = np.array([s[0] for s in run])
        edge = np.array([s[1] for s in run])
        cut = [cv2.compareHist(run[i - 1][2], run[i][2], cv2.HISTCMP_CORREL) < 0.9 for i in range(1, len(run))]
        series.extend(float(v) for v in noise)
        if any(cut):
            continue
        for name, v, floor in (("noise", noise, 0.08), ("edge density", edge, 0.004)):
            # second difference isolates frame-to-frame oscillation from smooth motion
            jitter = float(np.median(np.abs(np.diff(v, 2))) / max(v.mean(), floor))
            if jitter > (0.12 if name == "noise" else 0.18):
                events.append({"frame": k, "time_s": round(k / fps, 2), "metric": name, "jitter": round(jitter, 3)})
    cap.release()
    if first is None:
        return r.skip("No frames decoded.", "error"), None

    r.metrics = {"frames_total": total, "fps": round(fps, 2), "frames_analysed": analysed,
                 "sampling": method, "events": events, "noise_series": [round(v, 3) for v in series]}
    frac = len({e["frame"] for e in events}) / max(len(keys), 1)
    r.grade(min(0.35 + frac, 0.85) if events else 0.0, 0.4, 0.7)
    for e in events[:5]:
        r.findings.append(f"Temporal {e['metric']} flicker near t={e['time_s']}s (frame {e['frame']}).")
    if not events:
        r.findings.append("No abnormal frame-to-frame noise or edge flicker in the sampled shots. "
                          "This does not rule out a deepfake.")

    cells = []
    bad = {e["frame"] for e in events}
    for k, t in thumbs[:20]:
        cell = np.zeros((250, 250, 3), np.uint8)
        cell[5:5 + t.shape[0], 5:5 + t.shape[1]] = t
        cv2.rectangle(cell, (2, 2), (247, 247), (68, 68, 239) if k in bad else (70, 60, 40), 3)
        cv2.putText(cell, f"#{k}", (10, 238), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (250, 248, 248), 1)
        cells.append(cell)
    while len(cells) % 5:
        cells.append(np.zeros((250, 250, 3), np.uint8))
    sheet = np.vstack([np.hstack(cells[i:i + 5]) for i in range(0, len(cells), 5)])
    r.maps["Key-frame sheet"] = data_uri(sheet)
    return r, first
