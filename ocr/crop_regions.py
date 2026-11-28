from __future__ import annotations

import argparse
import logging
from pathlib import Path

from PIL import Image

from inference.detector import LayoutDetector

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS = Path("models") / "model_v_1" / "best.pt"


def crop_label(image: Image.Image, detector: LayoutDetector, label: str, pad: int = 8) -> list[tuple[Image.Image, float]]:
    """Return (crop, confidence) for every detection with the given label."""
    width, height = image.size
    detections = detector.predict(image)
    logger.info("detected: %s", [(d.label, round(d.confidence, 2)) for d in detections])
    crops: list[tuple[Image.Image, float]] = []
    for det in detections:
        if det.label.lower() != label.lower():
            continue
        x1, y1, x2, y2 = det.box_xyxy
        box = (
            max(0, int(round(x1)) - pad),
            max(0, int(round(y1)) - pad),
            min(width, int(round(x2)) + pad),
            min(height, int(round(y2)) + pad),
        )
        crops.append((image.crop(box), det.confidence))
    return crops


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop detected regions of one label from a page image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--label", default="Text")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", type=Path, default=Path("outputs") / "crops")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    detector = LayoutDetector(args.weights, conf=args.conf)
    image = Image.open(args.image).convert("RGB")

    crops = crop_label(image, detector, args.label)
    args.out.mkdir(parents=True, exist_ok=True)
    for i, (crop, conf) in enumerate(crops):
        path = args.out / f"{args.image.stem}_{args.label.lower()}{i}_conf{conf:.2f}.png"
        crop.save(path)
        logger.info("saved %s (%s x %s px)", path, *crop.size)
    if not crops:
        logger.warning("no '%s' region found", args.label)


if __name__ == "__main__":
    main()