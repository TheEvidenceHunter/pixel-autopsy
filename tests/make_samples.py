"""Builds known-answer samples from photographs bundled with scikit-image.

    python -m tests.make_samples samples/     (needs: pip install scikit-image)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo


def photo(name: str) -> np.ndarray:
    from skimage import data
    return cv2.cvtColor(getattr(data, name)(), cv2.COLOR_RGB2BGR)


def make(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name in ("astronaut", "coffee", "chelsea", "rocket"):
        cv2.imwrite(str(out / f"clean_{name}.jpg"), photo(name), [cv2.IMWRITE_JPEG_QUALITY, 92])

    img = photo("coffee")
    img[20:140, 440:580] = img[200:320, 40:180]                 # copy-move
    cv2.imwrite(str(out / "copymove.png"), img)

    rng = np.random.default_rng(7)
    noisy = np.clip(photo("astronaut") + rng.normal(0, 4, (512, 512, 3)), 0, 255).astype(np.uint8)
    noisy[260:450, 40:230] = cv2.GaussianBlur(noisy[260:450, 40:230], (0, 0), 3)   # fake inpainting
    cv2.imwrite(str(out / "smoothed.png"), noisy)

    info = PngInfo()
    info.add_text("parameters", "a portrait\nSteps: 30, Sampler: Euler a, Model: sdxl")
    Image.fromarray(cv2.cvtColor(photo("chelsea"), cv2.COLOR_BGR2RGB)).save(out / "ai_metadata.png", pnginfo=info)

    vw = cv2.VideoWriter(str(out / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (600, 400))
    base = photo("coffee")
    for i in range(100):
        vw.write(np.roll(base, i, axis=1))
    vw.release()


if __name__ == "__main__":
    make(Path(sys.argv[1] if len(sys.argv) > 1 else "samples"))
