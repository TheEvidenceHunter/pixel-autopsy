"""Measure per-layer error rates on YOUR labelled data.

    python -m tests.benchmark DATA     with DATA/authentic/* and DATA/manipulated/*

A layer counts as positive at "review" level or above. Files where a layer does not
apply are excluded from that layer's figures (see n). Results are written to
benchmark_results.json and then appear in the UI and the PDF report.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

from backend import config
from backend.forensics import evidence, pipeline


def wilson(k, n, z=1.96):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(max(0, (mid - half) / d), 3), round(min(1, (mid + half) / d), 3)]


def auc(neg, pos):
    if not neg or not pos:
        return None
    return round(sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg)), 3)


def roc(neg, pos):
    if not neg or not pos:
        return []
    return [[t / 20, round(sum(s >= t / 20 for s in neg) / len(neg), 3),
             round(sum(s >= t / 20 for s in pos) / len(pos), 3)] for t in range(21)]


def run(data: Path) -> dict:
    rows, counts, skipped = {}, {}, []
    with tempfile.TemporaryDirectory() as tmp:
        saved, config.DATA_DIR = config.DATA_DIR, Path(tmp)
        try:
            for label, folder in enumerate(("authentic", "manipulated")):
                files = sorted(p for p in (data / folder).rglob("*") if p.is_file())
                if not files:
                    raise SystemExit(f"No files in {data / folder}")
                for i, f in enumerate(files, 1):
                    print(f"{folder} {i}/{len(files)} {f.name}")
                    try:
                        with open(f, "rb") as fh:
                            rec = evidence.ingest(fh, f.name, "benchmark")
                        res = pipeline.analyze_case(rec["evidence_id"])
                    except evidence.EvidenceError as exc:
                        skipped.append(f"{f.name}: {exc}")
                        continue
                    counts[folder] = counts.get(folder, 0) + 1
                    v = res["verdict"]
                    rows.setdefault("OVERALL VERDICT", ([], []))[label].append(
                        (v["indicator_score"], v["key"] != "clean"))
                    for layer in res["layers"]:
                        if layer["status"] == "ok" and layer["score"] is not None:
                            rows.setdefault(layer["name"], ([], []))[label].append(
                                (layer["score"], layer["level"] != "none"))
        finally:
            config.DATA_DIR = saved
    layers = []
    for name, (neg, pos) in rows.items():
        fp, tp = sum(f for _, f in neg), sum(f for _, f in pos)
        ns, ps = [s for s, _ in neg], [s for s, _ in pos]
        layers.append({"layer": name, "n_authentic": len(neg), "n_manipulated": len(pos),
                       "false_positive_rate": round(fp / len(neg), 3) if neg else None, "fpr_95ci": wilson(fp, len(neg)),
                       "detection_rate": round(tp / len(pos), 3) if pos else None, "tpr_95ci": wilson(tp, len(pos)),
                       "auc": auc(ns, ps), "roc_threshold_fpr_tpr": roc(ns, ps)})
    return {"run_utc": evidence.utc_now(), "engine": config.ENGINE_VERSION, "dataset": data.name,
            "files": counts, "skipped": skipped, "layers": layers}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    result = run(Path(sys.argv[1]))
    config.BENCHMARK_PATH.write_text(json.dumps(result, indent=2), "utf-8")
    for r in result["layers"]:
        print(f"{r['layer']:45} FPR={r['false_positive_rate']}  detection={r['detection_rate']}  AUC={r['auc']}")
    print("saved", config.BENCHMARK_PATH)
