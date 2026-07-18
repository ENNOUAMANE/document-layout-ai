import os
import random

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from experiments.config.config import CLASS_NAMES
 


# One distinct color per class so boxes are easy to tell apart at a glance.
CLASS_COLORS = {0: "red", 1: "lime", 2: "deepskyblue"}


def load_yolo_labels(label_path: str) -> list:
    """Read a YOLO .txt label file, return list of (class_id, x_c, y_c, w, h)
    with coordinates still normalized (0-1)."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes  # no labels for this image — shouldn't normally happen

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls_id = int(parts[0])
            x_c, y_c, w, h = map(float, parts[1:5])
            boxes.append((cls_id, x_c, y_c, w, h))
    return boxes


def draw_boxes_on_ax(ax, img: Image.Image, boxes: list):
    """Draw normalized YOLO boxes on a matplotlib axis over the given image."""
    img_w, img_h = img.size
    ax.imshow(img)

    for cls_id, x_c, y_c, w, h in boxes:
        # convert normalized center-based -> pixel top-left-based, for drawing
        box_w = w * img_w
        box_h = h * img_h
        x0 = (x_c * img_w) - box_w / 2
        y0 = (y_c * img_h) - box_h / 2

        color = CLASS_COLORS.get(cls_id, "yellow")
        rect = patches.Rectangle(
            (x0, y0), box_w, box_h,
            linewidth=2, edgecolor=color, facecolor="none"
        )
        ax.add_patch(rect)
        ax.text(
            x0, max(y0 - 5, 0), CLASS_NAMES.get(cls_id, str(cls_id)),
            color="white", fontsize=8, weight="bold",
            bbox=dict(facecolor=color, alpha=0.7, pad=1, edgecolor="none"),
        )

    ax.set_title(f"{len(boxes)} boxes", fontsize=9)
    ax.axis("off")


def spot_check(images_dir: str, labels_dir: str, n: int = 8, seed: int = None):
    """Randomly sample n image/label pairs and display them in a grid with
    boxes drawn on top, for visual sanity-checking of the exported dataset."""
    if seed is not None:
        random.seed(seed)

    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(".jpg")]
    if not image_files:
        print(f"  no .jpg files found in {images_dir}")
        return

    sample = random.sample(image_files, min(n, len(image_files)))

    cols = 4
    rows = (len(sample) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = axes.flatten() if len(sample) > 1 else [axes]

    for ax, img_file in zip(axes, sample):
        stem = os.path.splitext(img_file)[0]
        img_path = os.path.join(images_dir, img_file)
        label_path = os.path.join(labels_dir, f"{stem}.txt")

        img = Image.open(img_path).convert("RGB")
        boxes = load_yolo_labels(label_path)
        draw_boxes_on_ax(ax, img, boxes)

    # hide any unused subplot slots
    for ax in axes[len(sample):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    spot_check(
        images_dir=r"C:\Users\lenovo\OneDrive\Desktop\projects\document-layout-ai\datasets\doclaynet\images\train",
        labels_dir=r"C:\Users\lenovo\OneDrive\Desktop\projects\document-layout-ai\datasets\doclaynet\labels\train",
        n=8,
    )