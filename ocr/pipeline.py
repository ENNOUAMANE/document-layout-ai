from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from PIL import Image
from rapidocr import RapidOCR

from ocr.tables.table_to_json import build_grid, recognize
from ocr.text.extract_text import _to_array, extract_text

logger = logging.getLogger(__name__)


def crop_box(page: Image.Image, box_xyxy, pad: int = 8) -> Image.Image | None:
    width, height = page.size
    x1, y1, x2, y2 = box_xyxy
    left = max(0, int(round(x1)) - pad)
    top = max(0, int(round(y1)) - pad)
    right = min(width, int(round(x2)) + pad)
    bottom = min(height, int(round(y2)) + pad)
    if right <= left or bottom <= top:
        return None
    return page.crop((left, top, right, bottom))


def _table_content(engine: RapidOCR, image: Image.Image) -> dict:
    grid = build_grid(recognize(engine, _to_array(image)))
    return {"n_rows": len(grid), "n_cols": len(grid[0]) if grid else 0, "rows": grid}


def _text_content(engine: RapidOCR, image: Image.Image) -> dict:
    return {"text": extract_text(engine, image)}


HANDLERS = {"table": _table_content, "text": _text_content}


def add_content(page: Image.Image, detections: list[dict], engine: RapidOCR, pad: int = 8) -> list[dict]:
    """Return a copy of `detections` with a `content` field added to each."""
    enriched = []
    for det in detections:
        content = None
        handler = HANDLERS.get(str(det["label"]).lower())
        if handler is not None:
            crop = crop_box(page, det["box_xyxy"], pad)
            if crop is not None:
                try:
                    content = handler(engine, crop)
                except Exception:
                    logger.exception("OCR failed for %s box %s", det["label"], det["box_xyxy"])
        enriched.append({**det, "content": content})
    return enriched



def main() -> None:
    parser = argparse.ArgumentParser(description="Add OCR content to a detector's JSON output.")
    parser.add_argument("image", type=Path, help="the page image the detections were made on")
    parser.add_argument("detections", type=Path, help="JSON from the detector (the /predict response)")
    parser.add_argument("--out", type=Path, default=Path("outputs") / "page_result.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    page = Image.open(args.image).convert("RGB")
    data = json.loads(args.detections.read_text(encoding="utf-8"))

    if (data["image_width"], data["image_height"]) != page.size:
        raise SystemExit(
            f"Size mismatch: the JSON is for {data['image_width']}x{data['image_height']}, "
            f"the image is {page.width}x{page.height}. Use the same image the detector saw."
        )

    start = time.perf_counter()
    data["detections"] = add_content(page, data["detections"], RapidOCR())
    logger.info("add_content: %d boxes in %.1fs", len(data["detections"]), time.perf_counter() - start)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("saved %s", args.out)


if __name__ == "__main__":
    main()