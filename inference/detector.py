from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]  # pixels: x1, y1, x2, y2


class LayoutDetector:
    def __init__(self, weights_path: str | Path, conf: float = 0.25, device: str = "cpu") -> None:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Weights not found: {path}")
        self._model = YOLO(str(path))  # loaded once, reused for every call
        self._conf = conf
        self._device = device
        logger.info("Loaded model from %s", path)

    def predict(self, image) -> list[Detection]:
        """image: file path, numpy array (BGR), or PIL image."""
        result = self._model.predict(
            source=image, conf=self._conf, device=self._device, verbose=False
        )[0]
        return [
            Detection(
                label=result.names[int(b.cls.item())],
                confidence=float(b.conf.item()),
                box_xyxy=tuple(float(v) for v in b.xyxy[0].tolist()),
            )
            for b in result.boxes
        ]