"""Layer 5a/5c: CFA demosaicing periodicity and wavelet noise variance."""
import numpy as np
import pywt

from .common import LayerResult, block_size_for, block_view, clusters, data_uri, gray_f32, heat_overlay, where


def _upsample(blocks: np.ndarray, b: int, shape: tuple) -> np.ndarray:
    full = np.zeros(shape, np.float32)
    full[: blocks.shape[0] * b, : blocks.shape[1] * b] = np.kron(blocks, np.ones((b, b)))
    return full


def analyze_cfa(img: np.ndarray) -> LayerResult:
    """Ferrara-style feature: in a demosaiced image, the green prediction error
    differs between the two quincunx lattices. Resizing and JPEG destroy this."""
    r = LayerResult("cfa", "CFA Demosaicing Artifacts", "demosaic")
    g = img[..., 1].astype(np.float32)
    pred = g.copy()
    pred[1:-1, 1:-1] = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]) / 4
    err2 = (g - pred) ** 2
    yy, xx = np.indices(g.shape)
    even = ((yy + xx) % 2 == 0)
    b = block_size_for(img)
    n = block_view(even.astype(np.float32), b).sum(axis=2)
    e0 = block_view(np.where(even, err2, 0), b).sum(axis=2) / n
    e1 = block_view(np.where(even, 0, err2), b).sum(axis=2) / (b * b - n)
    feat = np.log((e0 + 0.5) / (e1 + 0.5))
    bright = block_view(g, b).mean(axis=2)
    usable = ((e0 + e1) > 2) & (bright > 15) & (bright < 240)
    if usable.sum() < 30:
        return r.skip("Not enough textured blocks to measure demosaicing periodicity.")
    med = float(np.median(feat[usable]))
    r.metrics = {"median_lattice_log_ratio": round(med, 3), "block_px": b}
    if abs(med) < 0.3:
        return r.skip("No global CFA periodicity (resized, recompressed or synthetic image). "
                      "Local splicing cannot be tested this way, and absence alone is not evidence.")
    signed = feat * np.sign(med)
    mask, r.regions = clusters(usable & (signed < 0.15 * abs(med)), b, 6, "CFA break")
    frac = float(mask.sum() / usable.sum())
    r.metrics["broken_block_fraction"] = round(frac, 4)
    r.grade(0.0 if not r.regions or frac > 0.35 else 0.45 + min(r.regions[0]["blocks"] / 60, 0.35))
    heat = np.where(usable, np.clip(1 - signed / abs(med), 0, 1), 0)
    r.maps["CFA breaks"] = data_uri(heat_overlay(img, _upsample(heat.astype(np.float32), b, g.shape)))
    for reg in r.regions[:3]:
        r.findings.append(f"Demosaicing pattern disappears in the {where(reg, img.shape)}, unlike the rest of the image.")
    if not r.regions:
        r.findings.append("Demosaicing periodicity is consistent across textured areas.")
    return r


def analyze_noise_variance(img: np.ndarray) -> LayerResult:
    """Block-wise noise sigma from the diagonal DWT band (robust MAD estimator)."""
    r = LayerResult("wavelet", "Local Noise Variance (Wavelet)", "noise")
    g = gray_f32(img)
    _, (_, _, hh) = pywt.dwt2(g, "db2", mode="periodization")
    b = block_size_for(img)
    sigma = np.median(np.abs(block_view(hh, b // 2)), axis=2) / 0.6745
    bright = block_view(g, b).mean(axis=2)
    rows, cols = min(sigma.shape[0], bright.shape[0]), min(sigma.shape[1], bright.shape[1])
    sigma, bright = sigma[:rows, :cols], bright[:rows, :cols]
    usable = (bright > 20) & (bright < 235)
    if usable.sum() < 30:
        return r.skip("Too few unclipped blocks.")
    floor = float(np.percentile(sigma[usable], 25))   # noise in the calmer parts of the picture
    r.metrics = {"noise_floor_sigma": round(floor, 3), "block_px": b}
    lo, hi = np.percentile(sigma, [1, 99])
    vis = np.clip((sigma - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
    gray_map = _upsample(vis.astype(np.float32), b, g.shape).astype(np.uint8)
    r.maps["Wavelet noise"] = data_uri(np.dstack([gray_map] * 3))
    if floor < 1.2:
        return r.skip("Large parts of the image are nearly noise-free, so locally smooth patches are not distinctive.")
    mask, r.regions = clusters(usable & (sigma < 0.35 * floor), b, 6, "unnaturally smooth")
    frac = float(mask.sum() / usable.sum())
    r.metrics["smooth_block_fraction"] = round(frac, 4)
    r.grade(0.0 if not r.regions or frac > 0.4 else 0.45 + min(r.regions[0]["blocks"] / 60, 0.4))
    r.maps["Smooth regions"] = data_uri(heat_overlay(img, _upsample(mask.astype(np.float32), b, g.shape)))
    for reg in r.regions[:3]:
        r.findings.append(f"Unnaturally smooth area (possible inpainting or retouching) in the {where(reg, img.shape)}.")
    if not r.regions:
        r.findings.append("No compact region is markedly smoother than the image's noise floor.")
    return r
