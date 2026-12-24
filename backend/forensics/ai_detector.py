"""Pretrained AI-generated image detector: Community Forensics ViT-S/16 384 (MIT licence).

Paper: arXiv:2411.04125. Weights: OwensLab/commfor-model-384, fetched once by get_model.py;
analysis itself never touches the network. It judges whether a WHOLE image looks generated.
It is not a detector of local edits, and it misses many images from newer generators.
"""
from __future__ import annotations

import hashlib
import threading

import cv2
import numpy as np

from .. import config
from .common import LayerResult, data_uri, heat_overlay

MODEL_DIR = config.BASE_DIR / "models" / "commfor-384"
WEIGHTS = MODEL_DIR / "model.safetensors"
REPO, REVISION = "OwensLab/commfor-model-384", "6076002bf0d9dd37537f965ee2f06f826c333b61"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
_LOCK = threading.Lock()
_CACHE: dict = {}


def build():
    import timm
    return timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1)


def _load():
    if "model" not in _CACHE:
        from safetensors.torch import load_file

        from .dl_classifier import pick_device
        state = load_file(str(WEIGHTS))
        # the published checkpoint wraps the timm model; strip whatever prefix it uses
        prefix = next(k for k in state if k.endswith("cls_token"))[: -len("cls_token")]
        model = build()
        model.load_state_dict({k[len(prefix):]: v for k, v in state.items()}, strict=True)
        device = pick_device()
        _CACHE.update(model=model.eval().to(device), device=device,
                      sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest())
    return _CACHE


def preprocess(img: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Short edge to 440, centre crop 384. Also returns the crop box in original pixels."""
    h, w = img.shape[:2]
    s = 440 / min(h, w)
    nh, nw = max(440, round(h * s)), max(440, round(w * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    top, left = (nh - 384) // 2, (nw - 384) // 2
    rgb = cv2.cvtColor(small[top:top + 384, left:left + 384], cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    box = (round(left / s), round(top / s), round(384 / s), round(384 / s))
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)[None], box


def analyze(img: np.ndarray) -> LayerResult:
    r = LayerResult("dl", "AI-Generation Detector (Community Forensics ViT)", "neural")
    if not WEIGHTS.is_file():
        r.metrics = {"score_source": "NONE - model not downloaded"}
        return r.skip("AI detector model is not downloaded (run get_model.py). AI generation was NOT tested.",
                      "not_available")
    import torch
    x, (bx, by, bw, bh) = preprocess(img)
    with _LOCK:  # hooks and gradients are not thread-safe
        state = _load()
        model, store = state["model"], {}

        def hook(_, __, out):
            store["a"] = out
            out.register_hook(lambda g: store.__setitem__("g", g))

        handle = model.blocks[-1].norm1.register_forward_hook(hook)
        try:
            model.zero_grad(set_to_none=True)
            logit = model(torch.from_numpy(x).to(state["device"]))[0, 0]
            logit.backward()
        finally:
            handle.remove()
        prob = float(torch.sigmoid(logit.detach()))
        # Grad-CAM over the 24x24 patch tokens (token 0 is the class token)
        acts, grads = store["a"][0, 1:].detach(), store["g"][0, 1:]
        cam = torch.relu((acts * grads.mean(0)).sum(1)).reshape(24, 24).cpu().numpy()
    cam /= cam.max() + 1e-8

    heat = np.zeros(img.shape[:2], np.float32)
    heat[by:by + bh, bx:bx + bw] = cv2.resize(cam, (bw, bh))[: img.shape[0] - by, : img.shape[1] - bx]
    r.maps["AI heatmap (Grad-CAM)"] = data_uri(heat_overlay(img, heat))
    r.metrics = {"score_source": f"{REPO} (pretrained, MIT)", "weights_sha256": state["sha256"],
                 "device": str(state["device"]), "model_output": round(prob, 4)}
    r.grade(prob, 0.35, 0.8)
    if r.level == "none":
        r.findings.append(f"Detector output {prob:.1%}. A low value does NOT show the image is real: detectors "
                          "like this miss many images from the newest generators.")
    else:
        r.findings.append(f"Detector output {prob:.1%} for AI-generated imagery. This is a model score, not a "
                          "proven probability; corroborate it with provenance and other layers.")
    r.findings.append("Judges the centre square of the image as a whole; it does not locate edits.")
    return r
