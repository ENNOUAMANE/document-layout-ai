import os
import yaml


def verify_yolo_yaml(yaml_path: str, expected_class_names: dict = None):
    """Sanity-check a yolo.yaml against what's actually on disk:
    - file parses as valid YAML
    - train/val/test paths exist and contain at least one image
    - image count roughly matches label count per split
    - nc matches len(names)
    - if expected_class_names is given, compares against it
    - scans a sample of label files to confirm class IDs are in [0, nc)
    """
    print(f"Checking {yaml_path}\n")

    if not os.path.exists(yaml_path):
        print(f"  FAIL: {yaml_path} does not exist")
        return

    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)

    print("Raw contents:")
    print(cfg)
    print()

    ok = True

    # --- 1. check nc matches names count ---
    nc = cfg.get("nc")
    names = cfg.get("names", {})
    if nc != len(names):
        print(f"  FAIL: nc={nc} but names has {len(names)} entries")
        ok = False
    else:
        print(f"  OK: nc={nc} matches {len(names)} names")

    # --- 2. compare against expected class names, if provided ---
    if expected_class_names is not None:
        # yaml.safe_load may give string keys ("0") depending on how it was written —
        # normalize both sides to int keys before comparing
        names_int = {int(k): v for k, v in names.items()}
        if names_int != expected_class_names:
            print(f"  FAIL: names {names_int} != expected {expected_class_names}")
            ok = False
        else:
            print(f"  OK: names match expected {expected_class_names}")

    # --- 3. check each split path exists and has images/labels ---
    for split in ("train", "val", "test"):
        img_dir = cfg.get(split)
        if img_dir is None:
            print(f"  FAIL: '{split}' key missing from yaml")
            ok = False
            continue

        if not os.path.isdir(img_dir):
            print(f"  FAIL: {split} path does not exist: {img_dir}")
            ok = False
            continue

        images = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if not images:
            print(f"  FAIL: {split} path has no images: {img_dir}")
            ok = False
            continue

        # infer the matching labels dir by replacing "images" with "labels" in the path
        label_dir = img_dir.replace("images", "labels")
        labels = [f for f in os.listdir(label_dir) if f.endswith(".txt")] if os.path.isdir(label_dir) else []

        print(f"  {split}: {len(images)} images, {len(labels)} labels -> {img_dir}")
        if len(images) != len(labels):
            print(f"    WARNING: image/label count mismatch ({len(images)} vs {len(labels)})")

        # --- 4. spot-check class IDs in a sample of label files ---
        sample_labels = labels[:20]
        bad_ids = set()
        for lf in sample_labels:
            with open(os.path.join(label_dir, lf), "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    cls_id = int(parts[0])
                    if cls_id < 0 or cls_id >= nc:
                        bad_ids.add(cls_id)
        if bad_ids:
            print(f"    FAIL: found out-of-range class IDs in sample: {bad_ids} (nc={nc})")
            ok = False

    print()
    print("RESULT: PASSED" if ok else "RESULT: FAILED — see above")
    return ok


if __name__ == "__main__":
    
    expected = {0: "Picture", 1: "Table", 2: "Text"}
    verify_yolo_yaml(r"C:\Users\lenovo\OneDrive\Desktop\projects\document-layout-ai\experiments\notebooks\yolo.yaml",
                      expected_class_names=expected)