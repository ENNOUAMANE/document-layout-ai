import io
import os
import random
from collections import Counter

import pyarrow.parquet as pq
from huggingface_hub import list_repo_files, HfFileSystem
from PIL import Image

from experiments.config.config import (
    DATASET_NAME,
    TARGET_IDS,
    ID_REMAP,
    SHUFFLE_SEED,
)

_fs = HfFileSystem()
LIGHT_COLUMNS = ["category_id", "bboxes", "segmentation", "area", "metadata"]


def _remote_path(shard_path: str) -> str:
    return f"datasets/{DATASET_NAME}/{shard_path}"


def scan_shard_lightweight(shard_path: str):
    """Column-pruned remote read — image bytes never cross the wire."""
    with _fs.open(_remote_path(shard_path), "rb") as f:
        return pq.read_table(f, columns=LIGHT_COLUMNS)


def filter_page(example: dict) -> dict:
    """Keep only boxes belonging to TARGET_IDS, remap their category_id,
    and keep all parallel arrays (bboxes, segmentation, area) in sync."""
    keep_idx = [i for i, c in enumerate(example["category_id"]) if c in TARGET_IDS]

    example["bboxes"] = [example["bboxes"][i] for i in keep_idx]
    example["segmentation"] = [example["segmentation"][i] for i in keep_idx]
    example["area"] = [example["area"][i] for i in keep_idx]
    example["category_id"] = [ID_REMAP[example["category_id"][i]] for i in keep_idx]

    return example


def has_boxes(example: dict) -> bool:
    """Drop pages that ended up with zero boxes after filtering."""
    return len(example["bboxes"]) > 0


def get_shard_files(hf_split_name: str) -> list:
    """List parquet shard paths on the Hub for a given split, e.g. 'data/train-00007-of-00029-...parquet'."""
    all_files = list_repo_files(DATASET_NAME, repo_type="dataset")
    prefix = f"data/{hf_split_name}-"
    return sorted(f for f in all_files if f.startswith(prefix) and f.endswith(".parquet"))


def get_doc_category_stats(hf_split_name: str, max_shards: int = None) -> Counter:
    """Count doc_category occurrences across shards of a split.
    Reads only the 'metadata' column via a remote projected read —
    no full-shard download, no image bytes fetched."""
    shard_files = get_shard_files(hf_split_name)
    if max_shards:
        shard_files = shard_files[:max_shards]

    counts = Counter()
    for shard_path in shard_files:
        with _fs.open(_remote_path(shard_path), "rb") as f:
            table = pq.read_table(f, columns=["metadata"])
        metadata_col = table.column("metadata").to_pylist()

        for meta in metadata_col:
            counts[meta["doc_category"]] += 1

    return counts


def compute_target_proportions(hf_split_name: str = "train", max_shards: int = 5) -> dict:
    """Estimate doc_category proportions from a sample of shards.
    Used as the shared target for stratifying val and test."""
    counts = get_doc_category_stats(hf_split_name, max_shards=max_shards)
    total = sum(counts.values())
    return {cat: n / total for cat, n in counts.items()}


def collect_subset_stratified(hf_split_name: str, n: int, target_proportions: dict) -> list:
    """Two-phase collection filling a per-category quota (n * target_proportions[cat]):
    Phase 1 scans shards remotely, light-columns-only, and records (shard_path, row_idx)
    pointers for rows that pass the box filter and still have quota room — stops the
    instant every quota is full, even mid-shard. Phase 2 fetches the image column only
    for the rows actually kept, grouped by shard so each shard is opened once.
    Calling this with the same target_proportions for val and test guarantees both
    end up with matching category distributions."""
    shard_files = get_shard_files(hf_split_name)
    random.seed(SHUFFLE_SEED)
    random.shuffle(shard_files)  # randomize shard order to avoid doc-clustering bias

    quotas = {cat: round(n * p) for cat, p in target_proportions.items()}
    selected = {cat: [] for cat in target_proportions}  # cat -> [(shard_path, row_idx), ...]
    class_instance_counts = {0: 0, 1: 0, 2: 0}  # Picture, Table, Text

    # --- Phase 1: scan light columns, record pointers only ---
    for shard_path in shard_files:
        if all(len(selected[c]) >= quotas[c] for c in quotas):
            break

        table = scan_shard_lightweight(shard_path)

        for row_idx in range(table.num_rows):
            if all(len(selected[c]) >= quotas[c] for c in quotas):
                break  # early exit mid-shard once every quota is satisfied

            cat_ids = table["category_id"][row_idx].as_py()
            keep_idx = [i for i, c in enumerate(cat_ids) if c in TARGET_IDS]
            if not keep_idx:
                continue  # equivalent to has_boxes, checked before any image fetch

            cat = table["metadata"][row_idx].as_py()["doc_category"]
            if cat in selected and len(selected[cat]) < quotas[cat]:
                selected[cat].append((shard_path, row_idx))
                for i in keep_idx:
                    class_instance_counts[ID_REMAP[cat_ids[i]]] += 1

        progress = {c: f"{len(selected[c])}/{quotas[c]}" for c in quotas}
        print(f"  scanned {os.path.basename(shard_path)}: {progress}")

    # --- Phase 2: fetch images only for kept rows, grouped by shard ---
    """
    by_shard = {}
    for cat, pairs in selected.items():
        for shard_path, row_idx in pairs:
            by_shard.setdefault(shard_path, []).append(row_idx)

    subset = []
    for shard_path, row_indices in by_shard.items():
        with _fs.open(_remote_path(shard_path), "rb") as f:
            full_table = pq.read_table(f, columns=LIGHT_COLUMNS + ["image"]).take(row_indices)

        for row in full_table.to_pylist():
            keep_idx = [i for i, c in enumerate(row["category_id"]) if c in TARGET_IDS]
            row["bboxes"] = [row["bboxes"][i] for i in keep_idx]
            row["segmentation"] = [row["segmentation"][i] for i in keep_idx]
            row["area"] = [row["area"][i] for i in keep_idx]
            row["category_id"] = [ID_REMAP[row["category_id"][i]] for i in keep_idx]
            # raw parquet gives back {'bytes': b'...', 'path': None} instead of
            # a decoded image — decode it here so save_subset_to_yolo gets a
            # real PIL Image, same as datasets' auto-decoding used to provide.
            row["image"] = Image.open(io.BytesIO(row["image"]["bytes"]))
            subset.append(row)
    
    random.shuffle(subset)
    print(f"  collected {len(subset)} / {n} requested pages, by category: "
          f"{ {c: len(selected[c]) for c in selected} }")
    return subset
    """
    # random.shuffle(subset)
    print(f"  collected pages by category: "
          f"{ {c: f'{len(selected[c])}/{quotas[c]}' for c in selected} }")
    print(f"  class instance counts (Picture/Table/Text): {class_instance_counts}")

    return selected, class_instance_counts  # dict of pointers, not actual data — fine for counting




def download_subset_stratified(hf_split_name: str, n: int, target_proportions: dict) -> list:
    """Two-phase collection filling a per-category quota (n * target_proportions[cat]):
    Phase 1 scans shards remotely, light-columns-only, and records (shard_path, row_idx)
    pointers for rows that pass the box filter and still have quota room — stops the
    instant every quota is full, even mid-shard. Phase 2 fetches the image column only
    for the rows actually kept, grouped by shard so each shard is opened once.
    Calling this with the same target_proportions for val and test guarantees both
    end up with matching category distributions."""
    shard_files = get_shard_files(hf_split_name)
    random.seed(SHUFFLE_SEED)
    random.shuffle(shard_files)  # randomize shard order to avoid doc-clustering bias
    quotas = {cat: round(n * p) for cat, p in target_proportions.items()}
    selected = {cat: [] for cat in target_proportions}  # cat -> [(shard_path, row_idx), ...]
    class_instance_counts = {0: 0, 1: 0, 2: 0}  # Picture, Table, Text
    # --- Phase 1: scan light columns, record pointers only ---
    for shard_path in shard_files:
        if all(len(selected[c]) >= quotas[c] for c in quotas):
            break
        table = scan_shard_lightweight(shard_path)
        for row_idx in range(table.num_rows):
            if all(len(selected[c]) >= quotas[c] for c in quotas):
                break  # early exit mid-shard once every quota is satisfied
            cat_ids = table["category_id"][row_idx].as_py()
            keep_idx = [i for i, c in enumerate(cat_ids) if c in TARGET_IDS]
            if not keep_idx:
                continue  # equivalent to has_boxes, checked before any image fetch
            cat = table["metadata"][row_idx].as_py()["doc_category"]
            if cat in selected and len(selected[cat]) < quotas[cat]:
                selected[cat].append((shard_path, row_idx))
                for i in keep_idx:
                    class_instance_counts[ID_REMAP[cat_ids[i]]] += 1
        progress = {c: f"{len(selected[c])}/{quotas[c]}" for c in quotas}
        print(f"  scanned {os.path.basename(shard_path)}: {progress}")
    # --- Phase 2: fetch images only for kept rows, grouped by shard ---
    by_shard = {}
    for cat, pairs in selected.items():
        for shard_path, row_idx in pairs:
            by_shard.setdefault(shard_path, []).append(row_idx)
    subset = []
    for shard_path, row_indices in by_shard.items():
        with _fs.open(_remote_path(shard_path), "rb") as f:
            full_table = pq.read_table(f, columns=LIGHT_COLUMNS + ["image"]).take(row_indices)
        for row in full_table.to_pylist():
            keep_idx = [i for i, c in enumerate(row["category_id"]) if c in TARGET_IDS]
            row["bboxes"] = [row["bboxes"][i] for i in keep_idx]
            row["segmentation"] = [row["segmentation"][i] for i in keep_idx]
            row["area"] = [row["area"][i] for i in keep_idx]
            row["category_id"] = [ID_REMAP[row["category_id"][i]] for i in keep_idx]
            # raw parquet gives back {'bytes': b'...', 'path': None} instead of
            # a decoded image — decode it here so save_subset_to_yolo gets a
            # real PIL Image, same as datasets' auto-decoding used to provide.
            row["image"] = Image.open(io.BytesIO(row["image"]["bytes"]))
            subset.append(row)
    random.shuffle(subset)
    print(f"  collected {len(subset)} / {n} requested pages, by category: "
          f"{ {c: f'{len(selected[c])}/{quotas[c]}' for c in selected} }")
    print(f"  class instance counts (Picture/Table/Text): {class_instance_counts}")
    return subset, class_instance_counts