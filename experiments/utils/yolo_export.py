import os


def bbox_to_yolo(bbox, img_w, img_h):
    """Convert [x_top_left, y_top_left, w, h] -> normalized [x_c, y_c, w, h]."""
    x, y, w, h = bbox
    x_center = (x + w / 2) / img_w
    y_center = (y + h / 2) / img_h
    w_norm = w / img_w
    h_norm = h / img_h
    return x_center, y_center, w_norm, h_norm


def save_subset_to_yolo(subset: list, images_dir: str, labels_dir: str):
    """Write each page's image (.jpg) and label (.txt) to disk in YOLO format."""
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    for example in subset:
        img = example["image"]
        img_w, img_h = img.size
        filename = example["metadata"]["page_hash"]  # unique, avoids collisions

        img_path = os.path.join(images_dir, f"{filename}.jpg")
        img.convert("RGB").save(img_path)

        label_path = os.path.join(labels_dir, f"{filename}.txt")
        with open(label_path, "w") as f:
            for bbox, cat_id in zip(example["bboxes"], example["category_id"]):
                x_c, y_c, w_n, h_n = bbox_to_yolo(bbox, img_w, img_h)
                f.write(f"{cat_id} {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}\n")

    print(f"  saved {len(subset)} pages -> {images_dir} | {labels_dir}")


def write_yolo_yaml(output_root: str, class_names: dict, yaml_path: str = None):
    """Write yolo.yaml describing the dataset. By default, writes it inside
    output_root (so it's included when output_root gets zipped/uploaded) —
    pass yaml_path explicitly to override that location."""
    if yaml_path is None:
        yaml_path = os.path.join(output_root, "yolo.yaml")

    lines = [
        f"train: {output_root}/images/train",
        f"val: {output_root}/images/val",
        f"test: {output_root}/images/test",
        "",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for idx, name in sorted(class_names.items()):
        lines.append(f"  {idx}: {name}")

    with open(yaml_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"  wrote {yaml_path}")