"""Layer 3: FFT / DCT spectral fingerprint.

Looks for isolated periodic peaks in the averaged spectrum of the high-pass
residual (up-sampling "checkerboard" artifacts, resampling). Many current
diffusion images show no such peaks, so a clean spectrum proves nothing.
"""
import cv2
import numpy as np
from scipy import ndimage

from .common import LayerResult, data_uri, gray_f32

N = 256


def _welch_spectrum(res: np.ndarray) -> np.ndarray:
    win = np.outer(np.hanning(N), np.hanning(N)).astype(np.float32)
    ys = range(0, res.shape[0] - N + 1, N // 2)
    xs = range(0, res.shape[1] - N + 1, N // 2)
    tiles = [(y, x) for y in ys for x in xs]
    tiles = tiles[:: max(1, len(tiles) // 200)]
    acc = np.zeros((N, N))
    for y, x in tiles:
        acc += np.abs(np.fft.fft2(res[y:y + N, x:x + N] * win)) ** 2
    return np.fft.fftshift(acc / len(tiles))


def _dct_energy(g: np.ndarray) -> np.ndarray:
    h, w = (g.shape[0] // 8) * 8, (g.shape[1] // 8) * 8
    blocks = g[:h, :w].reshape(h // 8, 8, w // 8, 8).swapaxes(1, 2).reshape(-1, 8, 8)
    blocks = blocks[:: max(1, len(blocks) // 6000)]
    return np.mean([np.abs(cv2.dct(b - 128)) for b in blocks], axis=0)


def analyze(img: np.ndarray) -> LayerResult:
    r = LayerResult("fft", "Spatial Frequency (FFT / DCT)", "frequency")
    g = gray_f32(img)
    full = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))))
    full = cv2.normalize(full, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    r.maps["FFT spectrum"] = data_uri(cv2.applyColorMap(full, cv2.COLORMAP_INFERNO), 1024)
    if min(g.shape) < N:
        return r.skip(f"Image is smaller than {N} px on one side; peak analysis needs more data.")

    spec = _welch_spectrum(g - cv2.GaussianBlur(g, (0, 0), 1.0))
    logs = np.log(spec + 1e-6)
    prom = logs - ndimage.median_filter(logs, 11, mode="wrap")
    yy, xx = np.mgrid[-N // 2:N // 2, -N // 2:N // 2]
    valid = np.hypot(xx, yy) > N * 0.08
    valid &= (np.abs(xx) > 2) & (np.abs(yy) > 2)               # straight edges
    step = N // 8                                              # JPEG 8x8 grid harmonics
    on_grid = lambda v: np.abs((v + step // 2) % step - step // 2) <= 1
    valid &= ~(on_grid(xx) & on_grid(yy))
    peaks = (prom > 2.2) & (prom == ndimage.maximum_filter(prom, 5, mode="wrap")) & valid
    coords = sorted(zip(*np.nonzero(peaks)), key=lambda p: -prom[p])
    n = len(coords)
    strongest = float(prom[coords[0]]) if coords else 0.0

    vis = cv2.normalize(np.log1p(spec), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    vis = cv2.resize(cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO), (768, 768), interpolation=cv2.INTER_NEAREST)
    for y, x in coords[:40]:
        cv2.circle(vis, (int(x) * 3 + 1, int(y) * 3 + 1), 11, (212, 182, 6), 2)
    r.maps["Residual spectrum peaks"] = data_uri(vis)
    dct = _dct_energy(g)
    r.metrics = {"isolated_peaks": n, "strongest_peak_log_ratio": round(strongest, 2),
                 "dct_high_freq_ratio": round(float(dct[4:, 4:].sum() / (dct.sum() - dct[0, 0] + 1e-6)), 4),
                 "dct_mean_energy_8x8": np.round(dct, 1).tolist()}
    score = 0.0 if n < 2 else 0.3 + 0.08 * min(n, 6) + 0.06 * min(strongest - 2.2, 3)
    r.grade(score, 0.4, 1.01)   # capped at "review": textures also make peaks
    if r.level == "none":
        r.findings.append("No significant isolated periodic peaks. This does not rule out AI generation.")
    else:
        r.findings.append(f"{n} isolated high-frequency FFT peaks detected: periodic structure consistent with "
                          "resampling or generator up-sampling (screens, fabrics and halftones also cause this).")
    return r
