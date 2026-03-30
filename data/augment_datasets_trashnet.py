import cv2
import shutil
import random
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
import albumentations as A

random.seed(42)
np.random.seed(42)

# ─── PATHS ────────────────────────────────────────────────────────────────────
BASE    = Path("C:/Users/MSI/Desktop/trash_ai/data")
SRC     = BASE / "trashnet_prepared"
OUT     = BASE / "trashnet_augmented"
# ──────────────────────────────────────────────────────────────────────────────

# ── Oversampling factors for TrashNet train ───────────────────────────────────
# TrashNet already has Roboflow augmentation (3x outputs per image)
# but we still need to boost Glass which is underrepresented
OVERSAMPLE = {
    0: 2,   # Plastic  ← slight boost to match Paper
    1: 1,   # Glass    ← no boost, already well represented
    2: 2,   # Metal    ← smallest class, keep boost
    3: 1,   # Paper    ← already dominant, no boost
}

YOUR_CLASSES = {0: "Plastic", 1: "Glass", 2: "Metal", 3: "Paper"}
IMG_EXTS     = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

# ── Base transforms (same philosophy as TACO augmentation) ───────────────────
BASE_TRANSFORMS = [
    A.RandomRotate90(p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Affine(
        translate_percent={"x": (-0.06, 0.06), "y": (-0.06, 0.06)},
        scale=(0.85, 1.15),
        rotate=(-45, 45),
        p=0.8,
    ),
    A.Perspective(scale=(0.03, 0.07), p=0.4),
    A.RandomBrightnessContrast(
        brightness_limit=0.3,
        contrast_limit=0.3,
        p=0.8,
    ),
    A.HueSaturationValue(
        hue_shift_limit=15,
        sat_shift_limit=30,
        val_shift_limit=20,
        p=0.6,
    ),
    A.GaussNoise(p=0.5),
    A.OneOf([
        A.MotionBlur(blur_limit=5, p=1.0),
        A.GaussianBlur(blur_limit=5, p=1.0),
    ], p=0.4),
    A.ImageCompression(quality_range=(60, 95), p=0.4),
]

# ── Extra transforms specific to TrashNet (white background disruption) ───────
EXTRA_TRANSFORMS = [
    A.RandomShadow(
        shadow_roi=(0, 0, 1, 1),
        num_shadows_limit=(1, 3),
        shadow_dimension=5,
        p=0.5,
    ),
    A.RandomFog(
        fog_coef_range=(0.1, 0.3),
        alpha_coef=0.1,
        p=0.3,
    ),
    A.CoarseDropout(
        num_holes_range=(2, 8),
        hole_height_range=(15, 50),
        hole_width_range=(15, 50),
        p=0.5,
    ),
]

ALL_TRANSFORMS = A.Compose(
    BASE_TRANSFORMS + EXTRA_TRANSFORMS,
    bbox_params=A.BboxParams(
        format="albumentations",
        label_fields=["class_ids"],
        min_visibility=0.2,
    ),
)


# ─── Helpers ─────────────────────────────────────────────────────────────────
def read_yolo_labels(path: Path):
    labels = []
    if path.exists():
        for line in path.read_text().strip().splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                labels.append([int(parts[0])] + [float(x) for x in parts[1:]])
    return labels


def write_yolo_labels(path: Path, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{l[0]} {l[1]:.6f} {l[2]:.6f} {l[3]:.6f} {l[4]:.6f}"
        for l in labels
    ]
    path.write_text("\n".join(lines) + "\n" if lines else "")


def yolo_to_albu(labels):
    bboxes, class_ids = [], []
    for lbl in labels:
        cid, cx, cy, bw, bh = lbl
        x1 = max(0.0, cx - bw / 2)
        y1 = max(0.0, cy - bh / 2)
        x2 = min(1.0, cx + bw / 2)
        y2 = min(1.0, cy + bh / 2)
        if x2 > x1 and y2 > y1:
            bboxes.append([x1, y1, x2, y2])
            class_ids.append(cid)
    return bboxes, class_ids


def albu_to_yolo(bboxes, class_ids):
    labels = []
    for bbox, cid in zip(bboxes, class_ids):
        x1, y1, x2, y2 = bbox
        labels.append([
            cid,
            (x1 + x2) / 2,
            (y1 + y2) / 2,
            x2 - x1,
            y2 - y1,
        ])
    return labels


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        p = images_dir / (stem + ext)
        if p.exists():
            return p
    for p in images_dir.rglob(stem + ".*"):
        if p.suffix in IMG_EXTS:
            return p
    return None


def get_dominant_class(labels):
    if not labels:
        return -1
    return Counter(l[0] for l in labels).most_common(1)[0][0]


def build_class_index(images_dir: Path, labels_dir: Path):
    index = defaultdict(list)
    for lbl_path in sorted(labels_dir.rglob("*.txt")):
        labels = read_yolo_labels(lbl_path)
        if not labels:
            continue
        dom = get_dominant_class(labels)
        img = find_image(images_dir, lbl_path.stem)
        if img:
            index[dom].append((img, lbl_path))
    return index


# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("AUGMENT TRASHNET")
print("=" * 60)

# ── TRAIN split — augment ─────────────────────────────────────────────────────
src_img = SRC / "train" / "images"
src_lbl = SRC / "train" / "labels"
dst_img = OUT / "images" / "train"
dst_lbl = OUT / "labels" / "train"
dst_img.mkdir(parents=True, exist_ok=True)
dst_lbl.mkdir(parents=True, exist_ok=True)

print("\n[TRAIN — augmenting]")

# Copy originals
orig_copied = 0
for lbl_path in sorted(src_lbl.rglob("*.txt")):
    img_path = find_image(src_img, lbl_path.stem)
    if img_path:
        shutil.copy2(img_path, dst_img / img_path.name)
        shutil.copy2(lbl_path, dst_lbl / lbl_path.name)
        orig_copied += 1

print(f"  Original images copied: {orig_copied}")

# Class distribution before oversampling
class_index = build_class_index(src_img, src_lbl)
print(f"  Class distribution:")
for cid in sorted(class_index.keys()):
    name = YOUR_CLASSES.get(cid, f"unknown_{cid}")
    factor = OVERSAMPLE.get(cid, 1)
    print(f"    [{cid}] {name:<10}: {len(class_index[cid])} images × {factor} = ~{len(class_index[cid]) * factor}")

# Augment by class
aug_count = 0
for cid, factor in OVERSAMPLE.items():
    if factor <= 1:
        continue
    items = class_index.get(cid, [])
    if not items:
        print(f"  WARNING: class {cid} has no images")
        continue

    target    = len(items) * (factor - 1)
    generated = 0

    while generated < target:
        img_path, lbl_path = random.choice(items)
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        labels  = read_yolo_labels(lbl_path)
        bboxes, class_ids = yolo_to_albu(labels)
        if not bboxes:
            continue

        try:
            result = ALL_TRANSFORMS(
                image=img_rgb,
                bboxes=bboxes,
                class_ids=class_ids,
            )
        except Exception:
            continue

        if not result["bboxes"]:
            continue

        aug_labels = albu_to_yolo(result["bboxes"], result["class_ids"])
        aug_img    = cv2.cvtColor(result["image"], cv2.COLOR_RGB2BGR)

        suffix  = f"_aug{aug_count:06d}"
        out_img = dst_img / (img_path.stem + suffix + img_path.suffix)
        out_lbl = dst_lbl / (lbl_path.stem + suffix + ".txt")

        cv2.imwrite(str(out_img), aug_img)
        write_yolo_labels(out_lbl, aug_labels)

        aug_count += 1
        generated += 1

total_train = orig_copied + aug_count
print(f"\n  Augmented added : {aug_count}")
print(f"  Total train     : {total_train}")

# ── VALID and TEST — copy as-is ───────────────────────────────────────────────
for split in ["valid", "test"]:
    src_i = SRC / split / "images"
    src_l = SRC / split / "labels"
    dst_i = OUT / "images" / split
    dst_l = OUT / "labels" / split

    if not src_l.exists():
        continue

    dst_i.mkdir(parents=True, exist_ok=True)
    dst_l.mkdir(parents=True, exist_ok=True)
    n = 0
    for lbl_path in sorted(src_l.rglob("*.txt")):
        img_path = find_image(src_i, lbl_path.stem)
        if img_path:
            shutil.copy2(img_path, dst_i / img_path.name)
            shutil.copy2(lbl_path, dst_l / lbl_path.name)
            n += 1
    print(f"\n  [{split}] copied {n} images (no augmentation)")

print("\n" + "=" * 60)
print("AUGMENTATION COMPLETE")
print(f"  Output → {OUT}")
print(f"  Train  : {total_train} images")
print("Run merge_datasets.py next.")
print("=" * 60)