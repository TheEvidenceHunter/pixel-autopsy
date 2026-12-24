"""Layer 5d: luminance gradient and lighting direction (examiner aid only).

A 2-D gradient cannot separate illumination from surface shape and albedo, so
this layer never contributes to the verdict.
"""
import cv2
import numpy as np

from .common import LayerResult, data_uri, gray_f32

GRID = 6


def analyze(img: np.ndarray) -> LayerResult:
    r = LayerResult("lighting", "Luminance Gradient & Lighting", "lighting")
    g = gray_f32(img)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    scale = 127 / max(float(np.percentile(mag, 99)), 1)
    grad = np.dstack([np.full_like(g, 128), 128 + gy * scale, 128 + gx * scale])
    r.maps["Luminance gradient"] = data_uri(np.clip(grad, 0, 255).astype(np.uint8))

    smooth = cv2.GaussianBlur(g, (0, 0), max(g.shape) / 100)
    sx, sy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    out = img.copy()
    h, w = g.shape
    vectors = []
    for i in range(GRID):
        for j in range(GRID):
            sl = (slice(i * h // GRID, (i + 1) * h // GRID), slice(j * w // GRID, (j + 1) * w // GRID))
            v = np.array([sx[sl].sum(), sy[sl].sum()])
            total = float(np.hypot(sx[sl], sy[sl]).sum())
            if total <= 0:
                continue
            coherence = float(np.linalg.norm(v) / total)
            if coherence > 0.15:
                u = v / np.linalg.norm(v)
                c = np.array([(j + 0.5) * w / GRID, (i + 0.5) * h / GRID])
                tip = c + u * min(h, w) / GRID * 0.4
                cv2.arrowedLine(out, c.astype(int).tolist(), tip.astype(int).tolist(),
                                (212, 182, 6), max(2, w // 400), cv2.LINE_AA, tipLength=0.3)
                vectors.append(u * coherence)
    r.maps["Lighting vectors"] = data_uri(out)
    if vectors:
        mean = np.sum(vectors, axis=0) / np.sum(np.linalg.norm(vectors, axis=1))
        r.metrics = {"cells_with_direction": len(vectors),
                     "direction_agreement": round(float(np.linalg.norm(mean)), 3),
                     "mean_direction_deg": round(float(np.degrees(np.arctan2(-mean[1], mean[0]))), 1)}
    r.findings.append("Informational only: review the arrows for objects lit from incompatible directions. "
                      "Not scored.")
    return r
