"""
DocLayNet -> YOLO Pipeline
==========================
Streams DocLayNet-v1.1 (train/val/test) without downloading the full dataset,
filters down to 3 target classes (Picture, Table, Text), takes a shuffled
subset of each split, and writes everything to disk in YOLO folder format.
 
Folder structure produced:
    data/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
"""

 
# ----------------------------------------------------------------------------
# 1. CONFIG
# ----------------------------------------------------------------------------

DATASET_NAME = "ds4sd/DocLayNet-v1.1"

# Original DocLayNet category_ids you want to keep
TARGET_IDS = [7, 9, 10]  # Picture, Table, Text

# Remap kept ids to contiguous YOLO class ids (0, 1, 2, ...)
ID_REMAP = {orig_id: new_id for new_id, orig_id in enumerate(sorted(TARGET_IDS))}
CLASS_NAMES = {0: "Picture", 1: "Table", 2: "Text"}  # keep in sync with ID_REMAP order

# How many pages to keep per split after filtering
SUBSET_SIZES = {
    "train": 3000,
    "val": 700,
    "test": 700,
}

# Maps our split names -> actual HF split names
HF_SPLIT_NAMES = {
    "train": "train",
    "val": "val",
    "test": "test",
}

SHUFFLE_SEED = 42
# SHUFFLE_BUFFER_SIZE removed — no longer streaming, so no buffer to fill

OUTPUT_ROOT = r"C:\Users\lenovo\OneDrive\Desktop\projects\document-layout-ai\datasets\doclaynet"
HF_CACHE_DIR = "hf_cache"  # parquet shards land here temporarily, deleted after use


LOG_PATH = "/content/document-layout-ai/evaluation_results/experiment_log.csv"