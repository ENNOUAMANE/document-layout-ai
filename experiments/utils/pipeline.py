import os
from config.config import HF_SPLIT_NAMES, SUBSET_SIZES, OUTPUT_ROOT, CLASS_NAMES
from utils.filtering import build_filtered_stream, collect_subset
from utils.yolo_export import save_subset_to_yolo, write_yolo_yaml


def run_pipeline():
    for split in ("train", "val", "test"):
        print(f"\n[{split}] streaming + filtering...")
        stream = build_filtered_stream(HF_SPLIT_NAMES[split])

        print(f"[{split}] collecting subset...")
        subset = collect_subset(stream, SUBSET_SIZES[split])

        print(f"[{split}] saving to YOLO format...")
        images_dir = os.path.join(OUTPUT_ROOT, "images", split)
        labels_dir = os.path.join(OUTPUT_ROOT, "labels", split)
        save_subset_to_yolo(subset, images_dir, labels_dir)

    print("\nwriting yolo.yaml...")
    write_yolo_yaml(OUTPUT_ROOT, CLASS_NAMES)

    print("\nPipeline complete.")


if __name__ == "__main__":
    run_pipeline()