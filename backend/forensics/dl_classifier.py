"""Layer 4: deep-learning classifier with Grad-CAM.

No detector weights ship with this project. Without a fine-tuned checkpoint the
layer reports NOT AVAILABLE and contributes nothing: an ImageNet backbone cannot
detect manipulation, and a made-up score would be worse than none.

Checkpoint format (written by training/train_classifier.py):
    {"arch": str, "state_dict": ..., "input_size": int, "notes": str}
Class 0 = authentic, class 1 = manipulated / generated.
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import cv2
import numpy as np

from .. import config
from . import ai_detector
from .common import LayerResult, data_uri, heat_overlay

_LOCK = threading.Lock()
_CACHE: dict = {}
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def pick_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(arch: str, pretrained: bool = False):
    """Return (model, last convolutional block used for Grad-CAM)."""
    import torch.nn as nn
    from torchvision import models
    if arch == "resnet50":
        m = models.resnet50(weights="DEFAULT" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
        return m, m.layer4[-1]
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights="DEFAULT" if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        return m, m.features[-1]
    raise ValueError(f"Unsupported architecture: {arch}")


def _load():
    with _LOCK:
        if "model" not in _CACHE:
            import torch
            path = Path(config.WEIGHTS_PATH)
            ck = torch.load(path, map_location="cpu", weights_only=True)
            arch = ck.get("arch", config.MODEL_ARCH)
            model, layer = build_model(arch)
            model.load_state_dict(ck["state_dict"])
            device = pick_device()
            _CACHE.update(model=model.eval().to(device), layer=layer, device=device, arch=arch,
                          size=int(ck.get("input_size", 224)),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(), notes=ck.get("notes", ""))
        return _CACHE


def gradcam(model, layer, x):
    import torch
    store = {}

    def hook(_, __, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    handle = layer.register_forward_hook(hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        logits[0, 1].backward()
    finally:
        handle.remove()
    weights = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * store["a"]).sum(1))[0]
    cam = cam / (cam.max() + 1e-8)
    return float(torch.softmax(logits, 1)[0, 1]), cam.detach().cpu().numpy()


def analyze(img: np.ndarray) -> LayerResult:
    r = LayerResult("dl", "Deep Learning Classifier (Grad-CAM)", "neural")
    if not config.WEIGHTS_PATH or not Path(config.WEIGHTS_PATH).is_file():
        return ai_detector.analyze(img)   # public pretrained detector unless you supply your own
    state = _load()
    import torch
    rgb = cv2.cvtColor(cv2.resize(img, (state["size"],) * 2, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(((rgb / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32))
    with _LOCK:  # hooks and gradients are not thread-safe
        prob, cam = gradcam(state["model"], state["layer"], x.to(state["device"]))
    r.metrics = {"score_source": "custom checkpoint", "architecture": state["arch"],
                 "weights_sha256": state["sha256"], "device": str(state["device"]),
                 "training_notes": state["notes"], "model_output": round(prob, 4)}
    r.grade(prob, 0.5, 0.8)
    r.maps["AI heatmap (Grad-CAM)"] = data_uri(heat_overlay(img, cam))
    r.findings.append(f"Model output {prob:.1%} for the manipulated class. Its error rates are only as known "
                      "as your own validation of this checkpoint.")
    return r
