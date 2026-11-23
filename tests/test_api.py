from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import WEIGHTS_PATH, app

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "samples" / "page1.png"

pytestmark = pytest.mark.skipif(
    not (WEIGHTS_PATH.is_file() and IMAGE.is_file()),
    reason="weights or sample image missing",
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # the "with" runs startup, so the model loads
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_detections(client):
    with open(IMAGE, "rb") as f:
        r = client.post("/predict", files={"file": ("page1.png", f, "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["image_width"] > 0 and body["image_height"] > 0
    assert len(body["detections"]) > 0
    for d in body["detections"]:
        assert d["label"]
        assert 0.0 <= d["confidence"] <= 1.0
        assert len(d["box_xyxy"]) == 4


def test_predict_rejects_non_image(client):
    r = client.post("/predict", files={"file": ("notes.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_predict_rejects_oversized_file(client):
    big = b"0" * (10 * 1024 * 1024 + 1)
    r = client.post("/predict", files={"file": ("big.png", big, "image/png")})
    assert r.status_code == 413