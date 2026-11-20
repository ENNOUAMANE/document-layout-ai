from pathlib import Path

import pytest
from PIL import Image

from inference.detector import Detection, LayoutDetector

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "model_v_1" / "best.pt"
IMAGE = ROOT / "samples" / "page1.png"

needs_files = pytest.mark.skipif(
    not (WEIGHTS.is_file() and IMAGE.is_file()),
    reason="weights or sample image missing",
)


def test_missing_weights_raises():
    with pytest.raises(FileNotFoundError):
        LayoutDetector(ROOT / "does_not_exist.pt")


@pytest.fixture(scope="module")
def detector():
    return LayoutDetector(WEIGHTS)  # loaded once for all tests in this file


@needs_files
def test_predict_returns_valid_detections(detector):
    width, height = Image.open(IMAGE).size
    detections = detector.predict(IMAGE)

    assert len(detections) > 0
    for d in detections:
        assert isinstance(d, Detection)
        assert d.label
        assert 0.0 <= d.confidence <= 1.0
        x1, y1, x2, y2 = d.box_xyxy
        assert x1 < x2 and y1 < y2
        assert -1 <= x1 and x2 <= width + 1
        assert -1 <= y1 and y2 <= height + 1