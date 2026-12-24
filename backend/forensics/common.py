"""Shared types and image helpers used by every forensic layer.

Conventions: images are uint8 BGR in *stored* pixel orientation (EXIF rotation is
deliberately not applied, so coordinates always refer to the recorded data).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from .. import config

Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS
VIEW_MAX = 1600  # longest side of analytical maps sent to the browser


@dataclass
class LayerResult:
    id: str
    name: str
    family: str                      # correlated layers share a family
    status: str = "ok"               # ok | not_applicable | not_available | error
    score: float | None = None       # 0..1 indicator strength (NOT a probability)
    level: str = "none"              # none | review | flag
    findings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    regions: list[dict] = field(default_factory=list)
    maps: dict[str, str] = field(default_factory=dict)  # title -> data URI

    def grade(self, score: float, review: float = 0.35, flag: float = 0.6) -> None:
        self.score = round(float(np.clip(score, 0, 1)), 3)
        self.level = "flag" if self.score >= flag else "review" if self.score >= review else "none"

    def skip(self, reason: str, status: str = "not_applicable") -> "LayerResult":
        self.status, self.score, self.level = status, None, "none"
        self.findings.append(reason)
        return self

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def fit(img: np.ndarray, max_side: int = VIEW_MAX) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    s = max_side / max(h, w)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def data_uri(img: np.ndarray, max_side: int = VIEW_MAX) -> str:
    ok, buf = cv2.imencode(".png", fit(img, max_side))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def decode_data_uri(uri: str) -> np.ndarray:
    raw = base64.b64decode(uri.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def gray_f32(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def block_view(a: np.ndarray, size: int) -> np.ndarray:
    """(rows, cols, size*size) view of non-overlapping blocks (edge remainder dropped)."""
    h, w = (a.shape[0] // size) * size, (a.shape[1] // size) * size
    b = a[:h, :w].reshape(h // size, size, w // size, size).swapaxes(1, 2)
    return b.reshape(h // size, w // size, size * size)


def block_size_for(img: np.ndarray) -> int:
    return int(np.clip(round(min(img.shape[:2]) / 32 / 8) * 8, 16, 64))


def clusters(mask: np.ndarray, block: int, min_blocks: int, label: str) -> tuple[np.ndarray, list[dict]]:
    """Keep connected groups of flagged blocks and report their bounding boxes."""
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    keep, regions = np.zeros_like(mask, bool), []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        comp = lab[sl] == i
        n = int(comp.sum())
        # compact clusters only: thin lines of blocks are usually object edges
        if n < min_blocks or min(comp.shape) < 2:
            continue
        keep[sl] |= comp
        ys, xs = sl
        regions.append({"x": xs.start * block, "y": ys.start * block,
                        "w": (xs.stop - xs.start) * block, "h": (ys.stop - ys.start) * block,
                        "blocks": n, "label": label})
    regions.sort(key=lambda r: -r["blocks"])
    return keep, regions[:8]


def where(region: dict, shape: tuple) -> str:
    h, w = shape[:2]
    cx, cy = region["x"] + region["w"] / 2, region["y"] + region["h"] / 2
    v = "upper" if cy < h / 3 else "lower" if cy > 2 * h / 3 else "middle"
    hz = "left" if cx < w / 3 else "right" if cx > 2 * w / 3 else "centre"
    return f"{v}-{hz} (x={region['x']}, y={region['y']}, {region['w']}x{region['h']} px)"


def draw_regions(img: np.ndarray, regions: list[dict], color=(68, 68, 239)) -> np.ndarray:
    out = img.copy()
    t = max(2, max(img.shape[:2]) // 500)
    for r in regions:
        cv2.rectangle(out, (r["x"], r["y"]), (r["x"] + r["w"], r["y"] + r["h"]), color, t)
    return out


def heat_overlay(img: np.ndarray, heat: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    """Crimson overlay whose opacity follows heat (0..1)."""
    heat = cv2.resize(heat.astype(np.float32), (img.shape[1], img.shape[0]))
    a = (np.clip(heat, 0, 1) * alpha)[..., None]
    base = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * 0.6
    red = np.empty_like(img)
    red[:] = (68, 68, 239)
    return (base * (1 - a) + red * a).astype(np.uint8)
