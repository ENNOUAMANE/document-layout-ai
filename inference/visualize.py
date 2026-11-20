from __future__ import annotations

import colorsys
import math
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw

if TYPE_CHECKING:  # type hints only, so this file never imports Ultralytics
    from inference.detector import Detection, LayoutDetector

DEFAULT_COLOR = (255, 0, 0)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def build_color_map(class_names: list[str]) -> dict[str, tuple[int, int, int]]:
    """Give every class its own color (golden-ratio hue step, so hues never repeat)."""
    colors = {}
    for i, name in enumerate(class_names):
        hue = (i * 0.61803398875) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
        colors[name] = (int(r * 255), int(g * 255), int(b * 255))
    return colors


def draw_detections(
    image_path: str | Path,
    detections: list[Detection],
    class_names: list[str] | None = None,
) -> Image.Image:
    """Return a copy of the image with one colored box and label per detection."""
    names = class_names if class_names else sorted({d.label for d in detections})
    color_map = build_color_map(names)

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    for d in detections:
        x1, y1, x2, y2 = d.box_xyxy
        color = color_map.get(d.label, DEFAULT_COLOR)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)

        text = f"{d.label} {d.confidence:.2f}"
        tx, ty = x1, max(y1 - 14, 0)
        left, top, right, bottom = draw.textbbox((tx, ty), text)
        draw.rectangle((left - 2, top - 2, right + 2, bottom + 2), fill=color)
        draw.text((tx, ty), text, fill="white")
    return img


def show_detections(
    image_path: str | Path,
    detections: list[Detection],
    class_names: list[str] | None = None,
) -> None:
    """Open one annotated image in your default image viewer."""
    draw_detections(image_path, detections, class_names).show()


def list_images(folder: str | Path) -> list[Path]:
    """Image files directly inside the folder, sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def stack_images(
    images: list[Image.Image],
    columns: int = 3,
    margin: int = 10,
    background: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Arrange images in a grid on one canvas."""
    columns = max(1, min(columns, len(images)))
    rows = math.ceil(len(images) / columns)
    cell_w = max(im.width for im in images)
    cell_h = max(im.height for im in images)
    sheet = Image.new(
        "RGB",
        (columns * cell_w + (columns + 1) * margin, rows * cell_h + (rows + 1) * margin),
        background,
    )
    for idx, im in enumerate(images):
        row, col = divmod(idx, columns)
        sheet.paste(im, (margin + col * (cell_w + margin), margin + row * (cell_h + margin)))
    return sheet


def stack_folder_predictions(
    folder: str | Path,
    detector: LayoutDetector,
    class_names: list[str] | None = None,
    columns: int = 3,
    thumb_width: int = 600,
    max_images: int | None = None,
    output_path: str | Path | None = None,
) -> Image.Image:
    """Run the detector on every page in a folder and return one stacked image.

    class_names: the model's full class list, if you have it. Without it, colors
    are assigned from the labels found across this folder, so they are consistent
    within the sheet but can differ from another run.
    """
    paths = list_images(folder)
    if max_images:
        paths = paths[:max_images]
    if not paths:
        raise ValueError(f"No images found in {folder}")

    results = [(p, detector.predict(p)) for p in paths]  # model runs once per page

    names = class_names or sorted({d.label for _, dets in results for d in dets})

    tiles = []
    for path, dets in results:
        annotated = draw_detections(path, dets, names)
        height = round(annotated.height * thumb_width / annotated.width)
        tiles.append(annotated.resize((thumb_width, height), Image.Resampling.LANCZOS))

    sheet = stack_images(tiles, columns=columns)
    if output_path:
        sheet.save(output_path)
    return sheet