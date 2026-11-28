from __future__ import annotations

import argparse
import logging
from pathlib import Path

from PIL import Image

from inference.detector import LayoutDetector

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS = Path("models") / "model_v_1" / "best.pt"


def crop_tables(image: Image.Image, detector: LayoutDetector, pad: int = 8) -> list[tuple[Image.Image, float]]:
    """Return (crop, confidence) for every detection whose label contains 'table'."""
    width, height = image.size
    crops: list[tuple[Image.Image, float]] = []
    for det in detector.predict(image):
        if "table" not in det.label.lower():
            continue
        x1, y1, x2, y2 = det.box_xyxy
        left = max(0, int(round(x1)) - pad)
        top = max(0, int(round(y1)) - pad)
        right = min(width, int(round(x2)) + pad)
        bottom = min(height, int(round(y2)) + pad)
        crops.append((image.crop((left, top, right, bottom)), det.confidence))
    return crops


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop detected tables from a page image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", type=Path, default=Path("outputs") / "crops")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    detector = LayoutDetector(args.weights, conf=args.conf)
    image = Image.open(args.image).convert("RGB")
    logger.info("page size: %s x %s", *image.size)

    crops = crop_tables(image, detector)
    args.out.mkdir(parents=True, exist_ok=True)
    for i, (crop, conf) in enumerate(crops):
        path = args.out / f"{args.image.stem}_table{i}_conf{conf:.2f}.png"
        crop.save(path)
        logger.info("saved %s (%s x %s px)", path, *crop.size)
    if not crops:
        logger.warning("no table detected")


if __name__ == "__main__":
    main()