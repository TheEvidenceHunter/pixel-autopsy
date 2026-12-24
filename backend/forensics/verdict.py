"""Transparent, rule-based fusion of layer results.

The number produced is an *indicator score*, not a probability: no validation
dataset has been used to calibrate it.
"""
from .common import LayerResult

LABELS = {
    "tampered": "TAMPERING / AI INDICATORS DETECTED",
    "review": "INCONCLUSIVE - EXAMINER REVIEW REQUIRED",
    "clean": "NO TAMPERING INDICATORS DETECTED",
}
# how much one layer's finding can count on its own
RELIABILITY = {"declared": 1.0, "geometry": 0.9, "neural": 0.75, "noise": 0.55, "demosaic": 0.5,
               "compression": 0.45, "frequency": 0.4}


def fuse(layers: list[LayerResult]) -> dict:
    families: dict[str, float] = {}
    for layer in layers:
        if layer.status == "ok" and layer.score is not None and layer.family in RELIABILITY:
            # correlated layers count once (maximum, not sum)
            families[layer.family] = max(families.get(layer.family, 0), layer.score * RELIABILITY[layer.family])
    remaining = 1.0
    for v in families.values():
        remaining *= 1 - v
    score = 1 - remaining

    by_family = lambda lvl: {l.family for l in layers if l.status == "ok" and l.level == lvl}
    flags, reviews = by_family("flag"), by_family("review")
    strong = flags & {"declared", "geometry", "neural"}
    if strong or len(flags) >= 2:
        key = "tampered"
        score = max(score, 0.65)
    elif flags or reviews:
        key = "review"
        score = min(max(score, 0.3), 0.64)
    else:
        key = "clean"
        score = min(score, 0.29)

    tested = sorted({l.name for l in layers if l.status == "ok" and l.family in RELIABILITY})
    untested = sorted({l.name for l in layers if l.status != "ok"})
    if key == "clean" and len(tested) < 3:
        key, score = "review", 0.3
    reasons = [f"{l.name}: {l.findings[0]}" for l in layers if l.level != "none" and l.findings]
    if not reasons:
        reasons = ["No applicable layer raised an indicator." if key == "clean"
                   else "Too few layers could be applied to this file to support a finding."]
    return {
        "key": key, "label": LABELS[key], "indicator_score": round(float(score), 3), "reasons": reasons,
        "layers_applied": tested, "layers_not_applied": untested,
        "caveat": "Automated screening result. The score is not a probability of manipulation. "
                  "A negative result does not establish authenticity.",
    }
