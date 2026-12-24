"""Layer 1: Error Level Analysis.

The image is re-encoded at a known JPEG quality and differenced against itself.
Raw ELA mostly follows texture, so blocks are compared only after normalising by
local gradient energy.
"""
import cv2
import numpy as np

from .common import LayerResult, block_size_for, block_view, clusters, data_uri, draw_regions, gray_f32, where

QUALITY = 90


def analyze(img: np.ndarray, is_jpeg: bool, quality: int = QUALITY) -> LayerResult:
    r = LayerResult("ela", "Error Level Analysis", "compression")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return r.skip("JPEG re-encoding failed", "error")
    diff = cv2.absdiff(img, cv2.imdecode(buf, cv2.IMREAD_COLOR)).astype(np.float32)
    gain = 255.0 / max(float(np.percentile(diff, 99.5)), 8.0)
    r.maps["ELA"] = data_uri(np.clip(diff * gain, 0, 255).astype(np.uint8))
    r.metrics = {"resave_quality": quality, "mean_error": round(float(diff.mean()), 3),
                 "amplification": round(gain, 1)}
    if not is_jpeg:
        return r.skip("Source is not a JPEG, so error levels carry no compression history. Map is shown for reference.")

    b = block_size_for(img)
    g = gray_f32(img)
    texture = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    err = block_view(diff.mean(axis=2), b).mean(axis=2)
    tex = block_view(texture, b).mean(axis=2)
    bright = block_view(g, b).mean(axis=2)
    usable = (bright > 8) & (bright < 247) & (tex > 8)
    if usable.sum() < 30:
        return r.skip("Too little textured, unclipped content to compare error levels.")
    # fit log(error) against log(texture), then look at the residuals
    x, y = np.log(tex[usable]), np.log(err[usable] + 0.05)
    slope, icpt = np.polyfit(x, y, 1)
    resid = np.log(err + 0.05) - (slope * np.log(tex + 1e-3) + icpt)
    mad = 1.4826 * np.median(np.abs(resid[usable] - np.median(resid[usable])))
    z = (resid - np.median(resid[usable])) / max(mad, 0.15)
    mask, r.regions = clusters(usable & (z > 3.5), b, 6, "ELA outlier")
    frac = mask.sum() / usable.sum()
    r.metrics.update(block_px=b, outlier_block_fraction=round(float(frac), 4))
    # large "outlier" areas usually mean mixed content rather than an edit
    strength = 0.0 if not r.regions or frac > 0.35 else 0.4 + min(r.regions[0]["blocks"] / 60, 0.35)
    r.grade(strength)
    if r.regions:
        r.maps["ELA regions"] = data_uri(draw_regions(img, r.regions))
        for reg in r.regions[:3]:
            r.findings.append(f"Error level higher than texture explains in the {where(reg, img.shape)}.")
    else:
        r.findings.append("No compact region with error levels inconsistent with its texture.")
    return r
