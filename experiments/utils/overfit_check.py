import os
import random
import shutil
from experiments.config.config import CLASS_NAMES


def make_overfit_subset(src_root, dst_root, n=150, seed=0, min_per_class=10):
    """Copy a small, fixed sample of train images/labels into their own
    folder — used to see if the model can memorize this exact small set.
    Guarantees at least `min_per_class` instances of every class in
    CLASS_NAMES end up in the sample, instead of relying on plain random
    chance (which could under-represent rarer classes like Table).
    No val copy is made; evaluation uses the original full val set."""
    random.seed(seed)
    src_images = os.path.join(src_root, "images/train")
    src_labels = os.path.join(src_root, "labels/train")

    all_files = [f for f in os.listdir(src_images) if f.endswith(".jpg")]
    random.shuffle(all_files)

    class_counts = {c: 0 for c in CLASS_NAMES}
    selected = []

    # first pass: greedily add images until every class has min_per_class
    # instances covered, without exceeding the overall n budget
    for f in all_files:
        if len(selected) >= n:
            break
        if all(class_counts[c] >= min_per_class for c in class_counts):
            break

        stem = os.path.splitext(f)[0]
        label_path = os.path.join(src_labels, f"{stem}.txt")
        if not os.path.exists(label_path):
            continue

        with open(label_path) as lf:
            img_classes = [int(line.split()[0]) for line in lf if line.strip()]

        needed = any(class_counts[c] < min_per_class for c in img_classes)
        if needed:
            selected.append(f)
            for c in img_classes:
                if c in class_counts:
                    class_counts[c] += 1

    # second pass: fill remaining budget with plain random images
    remaining_pool = [f for f in all_files if f not in selected]
    fill_needed = n - len(selected)
    if fill_needed > 0:
        selected.extend(random.sample(remaining_pool, min(fill_needed, len(remaining_pool))))

    print(f"  class instance counts in sample: {class_counts}")

    img_dst = os.path.join(dst_root, "images", "train")
    lbl_dst = os.path.join(dst_root, "labels", "train")
    os.makedirs(img_dst, exist_ok=True)
    os.makedirs(lbl_dst, exist_ok=True)
    for f in selected:
        stem = os.path.splitext(f)[0]
        shutil.copy(os.path.join(src_images, f), img_dst)
        shutil.copy(os.path.join(src_labels, f"{stem}.txt"), lbl_dst)

    print(f"  copied {len(selected)} images into {dst_root}")

    SOURCE_FOLDER = dst_root
    ZIP_OUTPUT_BASENAME = os.path.join(dst_root, "overfit_data")
    zip_path = shutil.make_archive(ZIP_OUTPUT_BASENAME, "zip", SOURCE_FOLDER)
    print(f"wrote {zip_path}")




if __name__ == "__main__":
    make_overfit_subset(r"C:\Users\lenovo\OneDrive\Desktop\projects\document-layout-ai\datasets\doclaynet",
                    r"C:\Users\lenovo\OneDrive\Desktop\projects\document-layout-ai\datasets\overfit_data",
                    n=150,
                    min_per_class=30)