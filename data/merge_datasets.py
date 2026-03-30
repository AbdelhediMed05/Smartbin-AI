import shutil
from pathlib import Path
from collections import Counter

# ─── PATHS ────────────────────────────────────────────────────────────────────
BASE        = Path("C:/Users/MSI/Desktop/trash_ai/data")
TACO_V2     = BASE / "smartbin_augmented_v2"
TN_AUG      = BASE / "trashnet_augmented"
OUT         = BASE / "smartbin_v3_merged"
# ──────────────────────────────────────────────────────────────────────────────

CLASSES  = ["Plastic", "Glass", "Metal", "Paper"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def find_image(images_dir: Path, stem: str):
    for ext in IMG_EXTS:
        p = images_dir / (stem + ext)
        if p.exists():
            return p
    for p in images_dir.rglob(stem + ".*"):
        if p.suffix in IMG_EXTS:
            return p
    return None


def copy_split(src_img, src_lbl, dst_img, dst_lbl, prefix=""):
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)
    copied = 0
    if not src_lbl.exists():
        print(f"    WARNING: {src_lbl} not found")
        return 0
    for lbl_path in sorted(src_lbl.rglob("*.txt")):
        stem     = lbl_path.stem
        new_stem = prefix + stem
        img_path = find_image(src_img, stem)
        if img_path is None:
            continue
        shutil.copy2(img_path,  dst_img / (new_stem + img_path.suffix))
        shutil.copy2(lbl_path,  dst_lbl / (new_stem + ".txt"))
        copied += 1
    return copied


def class_distribution(labels_dir):
    counter = Counter()
    for lbl_path in labels_dir.rglob("*.txt"):
        for line in lbl_path.read_text().strip().splitlines():
            parts = line.strip().split()
            if parts:
                counter[int(float(parts[0]))] += 1
    return counter


# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("MERGING -> smartbin_v3_merged")
print("=" * 60)

print("\n[TRAIN split]")
n_taco = copy_split(
    src_img = TACO_V2 / "images" / "train",
    src_lbl = TACO_V2 / "labels" / "train",
    dst_img = OUT / "images" / "train",
    dst_lbl = OUT / "labels" / "train",
    prefix  = "taco_",
)
print(f"  TACO augmented v2 : {n_taco:>6} images")

n_tn = copy_split(
    src_img = TN_AUG / "images" / "train",
    src_lbl = TN_AUG / "labels" / "train",
    dst_img = OUT / "images" / "train",
    dst_lbl = OUT / "labels" / "train",
    prefix  = "tn_",
)
print(f"  TrashNet augmented: {n_tn:>6} images")
print(f"  TOTAL train       : {n_taco + n_tn:>6} images")

print("\n[VAL split - TACO original only]")
n_val = copy_split(
    src_img = TACO_V2 / "images" / "val",
    src_lbl = TACO_V2 / "labels" / "val",
    dst_img = OUT / "images" / "val",
    dst_lbl = OUT / "labels" / "val",
    prefix  = "",
)
print(f"  Val images: {n_val}")

print("\n[TEST split - TACO original only]")
n_test = copy_split(
    src_img = TACO_V2 / "images" / "test",
    src_lbl = TACO_V2 / "labels" / "test",
    dst_img = OUT / "images" / "test",
    dst_lbl = OUT / "labels" / "test",
    prefix  = "",
)
print(f"  Test images: {n_test}")

print("\n[Class distribution - merged TRAIN set]")
dist      = class_distribution(OUT / "labels" / "train")
total_ann = sum(dist.values())
for cid, name in enumerate(CLASSES):
    count = dist.get(cid, 0)
    pct   = 100 * count / total_ann if total_ann else 0
    bar   = "█" * int(pct / 2)
    print(f"  [{cid}] {name:<10} {count:>7} ann  ({pct:5.1f}%)  {bar}")

counts = [dist.get(i, 1) for i in range(4)]
ratio  = max(counts) / max(min(counts), 1)
health = "healthy" if ratio < 3.0 else "acceptable" if ratio < 5.0 else "WARNING: high imbalance"
print(f"\n  Imbalance ratio: {ratio:.2f}x  - {health}")

yaml_path = OUT / "dataset.yaml"
yaml_content = f"""# Smart Bin v3 Merged Dataset
# Sources: TACO augmented v2 + TrashNet (Roboflow) augmented
# Val/test: TACO original only (comparable to all previous runs)

path: {OUT.as_posix()}
train: images/train
val:   images/val
test:  images/test

nc: 4
names: {CLASSES}

# Train composition:
#   TACO augmented v2 : {n_taco} images
#   TrashNet augmented: {n_tn} images
#   Total             : {n_taco + n_tn} images
# Val  : {n_val} images (TACO original)
# Test : {n_test} images (TACO original)
"""
yaml_path.write_text(yaml_content)

print("\n" + "=" * 60)
print("MERGE COMPLETE")
print(f"  Output : {OUT}")
print(f"  Train  : {n_taco + n_tn} images")
print(f"  Val    : {n_val} images")
print(f"  Test   : {n_test} images")
print("=" * 60)
print("\nv9 train.py settings:")
print(f'  DATASET_YAML  = Path(r"{yaml_path}")')
print(f'  model         = YOLO(".../smartbin_v5/weights/best_combined.pt")')
print(f'  RUN_NAME      = "smartbin_v9"')
print(f'  freeze        = None')
print(f'  cls           = 1.5')
print(f'  patience      = 20')
print(f'  best_combined = 0.0')
print(f'  cache         = True')
print(f'  workers       = 4')
print("=" * 60)