"""End-to-end known-answer tests through the HTTP API.   pytest -q tests"""
import json
import os
import stat

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.main import app
from tests import benchmark
from tests.make_samples import make

client = TestClient(app)


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    config.DATA_DIR = tmp_path_factory.mktemp("store")
    out = tmp_path_factory.mktemp("samples")
    make(out)
    return out


def run(path):
    with open(path, "rb") as f:
        rec = client.post("/api/evidence", files={"file": (path.name, f)}, data={"investigator": "Test <b>&"})
    assert rec.status_code == 200, rec.text
    res = client.post(f"/api/evidence/{rec.json()['evidence_id']}/analyze")
    assert res.status_code == 200, res.text
    result = res.json()
    assert not [l for l in result["layers"] if l["status"] == "error"]
    return result


def layer(result, lid):
    return next(l for l in result["layers"] if l["id"] == lid)


def test_copy_move_is_located(samples):
    res = run(samples / "copymove.png")
    assert res["verdict"]["key"] == "tampered"
    assert len(layer(res, "cmfd")["regions"]) >= 2


def test_smoothed_patch_is_found(samples):
    res = run(samples / "smoothed.png")
    assert layer(res, "wavelet")["level"] != "none"
    assert res["verdict"]["key"] != "clean"


def test_generator_metadata(samples):
    assert run(samples / "ai_metadata.png")["verdict"]["key"] == "tampered"


@pytest.mark.parametrize("name", ["astronaut", "coffee", "chelsea", "rocket"])
def test_clean_photos_are_not_called_tampered(samples, name):
    assert run(samples / f"clean_{name}.jpg")["verdict"]["key"] != "tampered"


def test_video(samples):
    assert layer(run(samples / "clip.mp4"), "temporal")["status"] == "ok"


def test_report_custody_and_tamper_evidence(samples):
    res = run(samples / "clean_coffee.jpg")
    eid = res["evidence"]["evidence_id"]
    pdf = client.get(f"/api/evidence/{eid}/report.pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    assert client.get(f"/api/evidence/{eid}/verify").json()["file_intact"]
    path = next((config.DATA_DIR / eid / "original").glob("evidence.*"))
    assert not stat.S_IMODE(path.stat().st_mode) & 0o222
    os.chmod(path.parent, 0o700)
    os.chmod(path, 0o600)
    with open(path, "ab") as f:
        f.write(b"x")
    assert not client.get(f"/api/evidence/{eid}/verify").json()["file_intact"]
    assert client.post(f"/api/evidence/{eid}/analyze").status_code == 400


def test_rejects_bad_input(samples):
    bad = client.post("/api/evidence", files={"file": ("x.jpg", b"not an image")}, data={"investigator": "a"})
    assert bad.status_code == 400
    assert client.get("/api/evidence/..%2F..%2Fetc/verify").status_code in (400, 404)
    assert client.get("/api/evidence/PA-20000101-000000000000/custody").status_code == 400


def test_stream_probe_and_history(samples):
    with open(samples / "smoothed.png", "rb") as f:
        eid = client.post("/api/evidence", files={"file": ("s.png", f)}, data={"investigator": "أمير"}).json()["evidence_id"]
    lines = [json.loads(x) for x in client.post(f"/api/evidence/{eid}/analyze-stream").text.splitlines()]
    assert len(lines) == 10 and "result" in lines[-1]
    p = client.post(f"/api/evidence/{eid}/probe",
                    json={"x": 60, "y": 280, "w": 150, "h": 150, "note": "منطقة مشبوهة"}).json()
    assert p["metrics"]["noise"]["percentile"] < 15
    assert any(c["evidence_id"] == eid for c in client.get("/api/cases").json())
    assert client.get(f"/api/evidence/{eid}/result").status_code == 200
    assert client.get(f"/api/evidence/{eid}/report.pdf").content.startswith(b"%PDF")


def test_reference_camera_match_and_benchmark(samples, tmp_path):
    """Synthetic sensor: a fixed multiplicative pattern that only 'camera A' images carry."""
    rng = np.random.default_rng(1)
    k = rng.normal(0, 0.02, (384, 384))

    def shot(pattern):
        base = cv2.resize(rng.uniform(80, 180, (6, 6)), (384, 384), interpolation=cv2.INTER_CUBIC)
        img = np.clip(base * (1 + pattern) + rng.normal(0, 1.5, base.shape), 0, 255).astype(np.uint8)
        return cv2.imencode(".png", cv2.merge([img] * 3))[1].tobytes()

    refs = [("files", (f"r{i}.png", shot(k))) for i in range(8)]
    for pattern, expected in ((k, "match"), (rng.normal(0, 0.02, k.shape), "no_match")):
        eid = client.post("/api/evidence", files={"file": ("q.png", shot(pattern))},
                          data={"investigator": "a"}).json()["evidence_id"]
        out = client.post(f"/api/evidence/{eid}/reference", files=refs)
        assert out.status_code == 200, out.text
        assert out.json()["prnu_result"] == expected, out.json()["pce"]

    for folder, name in (("authentic", "clean_coffee.jpg"), ("manipulated", "copymove.png")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / name).write_bytes((samples / name).read_bytes())
    rows = {r["layer"]: r for r in benchmark.run(tmp_path)["layers"]}
    assert rows["Copy-Move Forgery Detection"]["detection_rate"] == 1.0


def test_reference_rejects_copies_of_the_same_shot(samples):
    with open(samples / "copymove.png", "rb") as f:
        eid = client.post("/api/evidence", files={"file": ("q.png", f)}, data={"investigator": "a"}).json()["evidence_id"]
    with open(samples / "clean_coffee.jpg", "rb") as f:
        out = client.post(f"/api/evidence/{eid}/reference", files=[("files", ("copy.jpg", f.read()))])
    assert out.status_code == 400
