"""Layer 2: sensor-noise (PRNU-style) residual consistency.

Without reference images from the suspect camera, true PRNU identification is not
possible. This layer extracts the wavelet-denoising residual (Lukas/Fridrich) and
looks for areas where its energy collapses or jumps. If reference images exist,
use build_fingerprint() and correlate() for a genuine camera match.
"""
import cv2
import numpy as np
import pywt
from scipy import ndimage

from .common import LayerResult, block_size_for, block_view, clusters, data_uri, gray_f32, heat_overlay, where


def noise_residual(gray: np.ndarray, sigma: float = 3.0, levels: int = 4) -> np.ndarray:
    levels = min(levels, pywt.dwt_max_level(min(gray.shape), 8))
    coeffs = pywt.wavedec2(gray, "db4", mode="symmetric", level=max(levels, 1))
    coeffs[0] = np.zeros_like(coeffs[0])
    for i in range(1, len(coeffs)):
        bands = []
        for c in coeffs[i]:
            # adaptive Wiener shrinkage: keep what looks like noise
            var = np.full_like(c, np.inf)
            for win in (3, 5, 7, 9):
                var = np.minimum(var, np.maximum(ndimage.uniform_filter(c * c, win) - sigma ** 2, 0))
            bands.append(c * (sigma ** 2 / (var + sigma ** 2)))
        coeffs[i] = tuple(bands)
    res = pywt.waverec2(coeffs, "db4", mode="symmetric")[: gray.shape[0], : gray.shape[1]]
    res -= res.mean(axis=0, keepdims=True)   # remove column/row (non-unique) artifacts
    res -= res.mean(axis=1, keepdims=True)
    return res.astype(np.float32)


def build_fingerprint(grays: list[np.ndarray]) -> np.ndarray:
    """Maximum-likelihood PRNU estimate from same-size reference images of one camera."""
    num = sum(noise_residual(g) * g for g in grays)
    den = sum(g * g for g in grays) + 1.0
    return num / den


def correlate(gray: np.ndarray, fingerprint: np.ndarray) -> float:
    a, b = noise_residual(gray), gray * fingerprint
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def analyze(img: np.ndarray) -> LayerResult:
    r = LayerResult("prnu", "Sensor Noise Consistency (PRNU residual)", "noise")
    g = gray_f32(img)
    res = noise_residual(g)
    r.maps["Noise residual"] = data_uri(np.clip(res * 24 + 128, 0, 255).astype(np.uint8))
    b = block_size_for(img)
    energy = block_view(res, b).std(axis=2)
    bright = block_view(g, b).mean(axis=2)
    tex = block_view(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), b)
    tex = np.median(tex, axis=2)
    usable = (bright > 20) & (bright < 235)
    if usable.sum() < 30:
        return r.skip("Too few unclipped blocks for a noise comparison.")
    med = float(np.median(energy[usable]))
    r.metrics = {"median_residual_std": round(med, 3), "block_px": b}
    if med < 0.6:
        return r.skip("Residual noise is near zero everywhere (heavy denoising, strong compression or a "
                      "rendered image). Spatial consistency cannot be judged.")
    ratio = energy / med
    floor = float(np.percentile(energy[usable], 25))
    r.metrics["residual_floor"] = round(floor, 3)
    low, lr = clusters(usable & (energy < 0.4 * floor) & (floor > 0.8), b, 6, "noise missing")
    high, hr = clusters(usable & (ratio > 2.8) & (tex < np.median(tex)), b, 6, "noise excess")
    r.regions = lr + hr
    frac = float((low | high).sum() / usable.sum())
    r.metrics["anomalous_block_fraction"] = round(frac, 4)
    r.grade(0.0 if not r.regions or frac > 0.4
            else 0.4 + min(max(x["blocks"] for x in r.regions) / 60, 0.4))
    heat = np.where(usable, np.clip(np.abs(np.log2(ratio + 1e-3)) / 3, 0, 1), 0) * (low | high)
    full = np.zeros(g.shape, np.float32)
    full[: heat.shape[0] * b, : heat.shape[1] * b] = np.kron(heat, np.ones((b, b)))
    r.maps["Noise anomaly"] = data_uri(heat_overlay(img, full))
    for reg in r.regions[:3]:
        word = "Sensor-like noise is largely absent" if reg["label"] == "noise missing" else "Noise energy is unusually high"
        r.findings.append(f"{word} in the {where(reg, img.shape)}.")
    if not r.regions:
        r.findings.append("Noise residual energy is spatially consistent.")
    r.findings.append("No reference camera fingerprint supplied: this is a consistency test, not camera attribution.")
    return r
