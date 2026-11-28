from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from PIL import Image
from rapidocr import RapidOCR

from ocr.tables.table_to_json import cluster_rows, recognize


def _to_array(image):
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))[:, :, ::-1]  # OpenCV-style BGR
    return image  # file path or ndarray


def extract_text(engine: RapidOCR, image) -> str:
    """OCR one text region; lines are joined with newlines."""
    pieces = recognize(engine, _to_array(image))
    if not pieces:
        return ""
    lines = [
        " ".join(p.text for p in sorted(row, key=lambda p: p.left))
        for row in cluster_rows(pieces)
    ]
    return "\n".join(lines)


def main() -> None:
    from inference.detector import LayoutDetector
    from ocr.crop_regions import DEFAULT_WEIGHTS, crop_label

    parser = argparse.ArgumentParser(description="Detect regions of one label on a page and OCR each.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--label", default="Text")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    detector = LayoutDetector(DEFAULT_WEIGHTS, conf=args.conf)
    engine = RapidOCR()
    page = Image.open(args.image).convert("RGB")

    for i, (crop, conf) in enumerate(crop_label(page, detector, args.label)):
        print(f"--- {args.label} {i} (detector conf {conf:.2f}, {crop.size[0]}x{crop.size[1]} px)")
        print(extract_text(engine, crop))


if __name__ == "__main__":
    main()