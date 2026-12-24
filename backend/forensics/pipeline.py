"""Runs all layers concurrently and assembles the case result."""
from __future__ import annotations

import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
from PIL import Image

from .. import config
from . import cfa_wavelet, cmfd, dl_classifier, ela, evidence, fft_dct, luminance, metadata_c2pa, prnu, verdict, video_analyzer
from .common import LayerResult, data_uri


def load_image(path) -> np.ndarray:
    with Image.open(path) as im:           # size check before decoding (decompression bombs)
        if im.width * im.height > config.MAX_IMAGE_PIXELS:
            raise evidence.EvidenceError("Image exceeds the megapixel limit.")
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise evidence.EvidenceError("The image could not be decoded.")
    if min(img.shape[:2]) < 64:
        raise evidence.EvidenceError("Images must be at least 64 px on each side.")
    return img


def _safe(fn, layer_id, name, *args) -> LayerResult:
    start = time.perf_counter()
    try:
        result = fn(*args)
        result.metrics["elapsed_ms"] = round((time.perf_counter() - start) * 1000)
        return result
    except Exception as exc:  # one failing layer must not lose the others
        return LayerResult(layer_id, name, "error").skip(f"Layer failed: {type(exc).__name__}: {exc}", "error")


def analyze_case(evidence_id: str, on_layer=None) -> dict:
    record = evidence.load_record(evidence_id)
    path = evidence.original_path(evidence_id)
    before = evidence.verify(evidence_id, "before analysis")
    if not before["file_intact"]:
        raise evidence.EvidenceError("INTEGRITY FAILURE: stored file no longer matches its intake hash.")
    evidence.log_event(evidence_id, "ANALYSIS_STARTED", engine=config.ENGINE_VERSION)

    mime = record["mime_type"]
    temporal = None
    if mime.startswith("video/"):
        temporal, img = video_analyzer.analyze(path)
        if img is None:
            raise evidence.EvidenceError("The video could not be decoded.")
    else:
        img = load_image(path)

    is_jpeg = mime == "image/jpeg"
    jobs = [
        (ela.analyze, "ela", "Error Level Analysis", img, is_jpeg),
        (prnu.analyze, "prnu", "Sensor Noise Consistency", img),
        (fft_dct.analyze, "fft", "Spatial Frequency", img),
        (dl_classifier.analyze, "dl", "Deep Learning Classifier", img),
        (cfa_wavelet.analyze_cfa, "cfa", "CFA Demosaicing", img),
        (cmfd.analyze, "cmfd", "Copy-Move Detection", img),
        (cfa_wavelet.analyze_noise_variance, "wavelet", "Wavelet Noise", img),
        (luminance.analyze, "lighting", "Luminance Gradient", img),
        (metadata_c2pa.analyze, "metadata", "Metadata & Provenance", path, mime),
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_safe, *j) for j in jobs]
        if on_layer:
            for done in as_completed(futures):
                on_layer(done.result())
        layers = [f.result() for f in futures]

    if temporal is not None:
        # still-image statistics on a compressed video frame are context only
        for layer in layers:
            if layer.family not in ("declared", "neural", "geometry") and layer.status == "ok":
                layer.score, layer.level = None, "none"
                layer.status = "not_applicable"
                layer.findings.insert(0, "Shown for the first key frame only; not scored for video.")
        temporal.family = "temporal"
        layers.append(temporal)
        verdict.RELIABILITY.setdefault("temporal", 0.6)

    result = {
        "evidence": record,
        "analysed_utc": evidence.utc_now(),
        "media": "video" if temporal is not None else "image",
        "width": img.shape[1], "height": img.shape[0],
        "original": data_uri(img, 4096),
        "layers": [l.to_dict() for l in layers],
        "verdict": verdict.fuse(layers),
        "environment": {"engine": config.ENGINE_VERSION, "python": platform.python_version(),
                        "opencv": cv2.__version__, "numpy": np.__version__},
    }
    out = evidence.case_dir(evidence_id) / "result.json"
    out.write_text(json.dumps(result), "utf-8")
    result_hash = evidence.hash_file(out)[0]
    after = evidence.verify(evidence_id, "after analysis")
    evidence.log_event(evidence_id, "ANALYSIS_COMPLETED", verdict=result["verdict"]["key"],
                       result_sha256=result_hash)
    result["integrity"] = after
    return result
