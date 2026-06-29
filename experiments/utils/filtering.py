import os
import random
from collections import Counter

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import hf_hub_download, list_repo_files

from experiments.config.config import (
    DATASET_NAME,
    TARGET_IDS,
    ID_REMAP,
    SHUFFLE_SEED,
    HF_CACHE_DIR,
)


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
    Reads only the 'metadata' column (skips image bytes for speed),
    downloads each shard, counts, then deletes it before moving on."""
    shard_files = get_shard_files(hf_split_name)
    if max_shards:
        shard_files = shard_files[:max_shards]

    counts = Counter()
    for shard_path in shard_files:
        local_path = hf_hub_download(
            repo_id=DATASET_NAME,
            repo_type="dataset",
            filename=shard_path,
            local_dir=HF_CACHE_DIR,
        )

        table = pq.read_table(local_path, columns=["metadata"])
        metadata_col = table.column("metadata").to_pylist()

        for meta in metadata_col:
            counts[meta["doc_category"]] += 1

        os.remove(local_path)

    return counts


def compute_target_proportions(hf_split_name: str = "train", max_shards: int = 5) -> dict:
    """Estimate doc_category proportions from a sample of shards.
    Used as the shared target for stratifying val and test."""
    counts = get_doc_category_stats(hf_split_name, max_shards=max_shards)
    total = sum(counts.values())
    return {cat: n / total for cat, n in counts.items()}


def collect_subset_stratified(hf_split_name: str, n: int, target_proportions: dict) -> list:
    """Download shards one at a time (resumable), filter locally, delete shard, repeat —
    filling a per-category quota (n * target_proportions[cat]) instead of grabbing rows
    indiscriminately. Calling this with the same target_proportions for val and test
    guarantees both end up with matching category distributions."""
    shard_files = get_shard_files(hf_split_name)
    random.seed(SHUFFLE_SEED)
    random.shuffle(shard_files)  # randomize shard order to avoid doc-clustering bias

    quotas = {cat: round(n * p) for cat, p in target_proportions.items()}
    buckets = {cat: [] for cat in target_proportions}

    for shard_path in shard_files:
        if all(len(buckets[c]) >= quotas[c] for c in quotas):
            break

        local_path = hf_hub_download(
            repo_id=DATASET_NAME,
            repo_type="dataset",
            filename=shard_path,
            local_dir=HF_CACHE_DIR,
        )  # resumable download — a dropped connection resumes from byte offset, not from 0

        shard_ds = load_dataset("parquet", data_files=local_path, split="train")
        shard_ds = shard_ds.map(filter_page).filter(has_boxes)

        for row in shard_ds:
            cat = row["metadata"]["doc_category"]
            if cat in buckets and len(buckets[cat]) < quotas[cat]:
                buckets[cat].append(row)

        os.remove(local_path)  # free disk before next shard
        progress = {c: f"{len(buckets[c])}/{quotas[c]}" for c in quotas}
        print(f"  shard {os.path.basename(shard_path)}: {progress}")

    subset = [row for rows in buckets.values() for row in rows]
    random.shuffle(subset)
    print(f"  collected {len(subset)} / {n} requested pages, by category: "
          f"{ {c: len(buckets[c]) for c in buckets} }")
    return subset