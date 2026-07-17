import os
import shutil

from experiments.config.config import (
    HF_SPLIT_NAMES,
    SUBSET_SIZES,
    OUTPUT_ROOT,
    CLASS_NAMES,
)

from experiments.utils.filtering import (
    compute_target_proportions,
    collect_subset_stratified,
    download_subset_stratified,
)
from experiments.utils.yolo_export import save_subset_to_yolo, write_yolo_yaml


def run_pipeline():
    print("computing target doc_category proportions from test...")
    target_proportions = compute_target_proportions(hf_split_name="test", max_shards=5)
    print(f"  target proportions: {target_proportions}")
    results = {}

    for split in ("train", "val", "test"):
        print(f"\n[{split}] collecting subset...")
        #subset
        selected_pointers, class_instance_counts = collect_subset_stratified(
            HF_SPLIT_NAMES[split], SUBSET_SIZES[split], target_proportions
        )
        results[split]= class_instance_counts
        """
        print(f"[{split}] saving to YOLO format...")
        images_dir = os.path.join(OUTPUT_ROOT, "images", split)
        labels_dir = os.path.join(OUTPUT_ROOT, "labels", split)
        save_subset_to_yolo(subset, images_dir, labels_dir)
        """
    #print("\nwriting yolo.yaml...")
    #write_yolo_yaml(OUTPUT_ROOT, CLASS_NAMES)
    print("\nPipeline complete.")
    return results



def run_download_pipeline():
    print("computing target doc_category proportions from test...")
    target_proportions = compute_target_proportions(hf_split_name="test", max_shards=5)
    print(f"  target proportions: {target_proportions}")
    results = {}

    for split in ("train", "val", "test"):
        print(f"\n[{split}] collecting subset...")
        subset, class_instance_counts = download_subset_stratified(
            HF_SPLIT_NAMES[split], SUBSET_SIZES[split], target_proportions
        )
        results[split] = class_instance_counts

        print(f"[{split}] saving to YOLO format...")
        images_dir = os.path.join(OUTPUT_ROOT, "images", split)
        labels_dir = os.path.join(OUTPUT_ROOT, "labels", split)
        save_subset_to_yolo(subset, images_dir, labels_dir)

    print("\nwriting yolo.yaml...")
    write_yolo_yaml(OUTPUT_ROOT, CLASS_NAMES)

    print("\nzipping dataset...")
    zip_path = shutil.make_archive(r"C:\Users\lenovo\OneDrive\Desktop\projects\document-layout-ai\datasets\doclaynet_subset",
                                    "zip", OUTPUT_ROOT)
    print(f"  wrote {zip_path}")

    print("\nPipeline complete.")
    return results


if __name__ == "__main__":
    run_pipeline()