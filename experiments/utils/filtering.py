from itertools import islice
from datasets import load_dataset
from config.config import DATASET_NAME, TARGET_IDS, ID_REMAP, SHUFFLE_SEED, SHUFFLE_BUFFER_SIZE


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


def build_filtered_stream(hf_split_name: str):
    """Stream a split from HF, filter to target classes, shuffle, return iterator."""
    ds = load_dataset(DATASET_NAME, split=hf_split_name, streaming=True)
    ds = ds.map(filter_page)
    ds = ds.filter(has_boxes)
    ds = ds.shuffle(seed=SHUFFLE_SEED, buffer_size=SHUFFLE_BUFFER_SIZE)
    return ds


def collect_subset(stream, n: int) -> list:
    """Materialize the first n examples from a (filtered, shuffled) stream."""
    subset = list(islice(stream, n))
    print(f"  collected {len(subset)} / {n} requested pages")
    return subset