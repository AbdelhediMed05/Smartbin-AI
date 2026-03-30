import os
import cv2
import json
import shutil
import random
import numpy as np
from pathlib import Path
from collections import defaultdict
import albumentations as A

DATASET_DIR = Path("C:/Users/MSI/Desktop/trash_ai/data/smartbin_dataset")
OUTPUT_DIR  = Path("C:/Users/MSI/Desktop/trash_ai/data/smartbin_augmented_v2")
TARGET_CLASSES = ["Plastic", "Glass", "Metal", "Paper"]

# ── How many times to augment each image per class ────────────────────────────
# Glass gets 6x, Metal/Paper get 3x, Plastic gets 1x
# This directly addresses the class imbalance


# OVERSAMPLE_FACTOR = {
#     0: 1,   # Plastic  — already dominant
#     1: 6,   # Glass    — severely underrepresented
#     2: 3,   # Metal
#     3: 3,   # Paper
# }

#better impovment for v6 train
OVERSAMPLE_FACTOR = {
    0: 1,    # Plastic  — reduce dominance (was 1, keep but will rebalance)
    1: 10,   # Glass    — was 6, raise to 10 (critical underperformer)
    2: 4,    # Metal    — was 3, slight increase
    3: 4,    # Paper    — was 3, slight increase
}

# ── Augmentation pipeline — tuned for top-down bin camera ─────────────────────
def get_transform():
    return A.Compose([

        # GEOMETRIC — heavy rotation since items land at any angle
        A.RandomRotate90(p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.06,
            scale_limit=0.15,      # items vary in size as they fall
            rotate_limit=45,
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.8
        ),

        # PERSPECTIVE — simulate camera not being perfectly level
        A.Perspective(
            scale=(0.03, 0.07),
            p=0.4
        ),

        # PHOTOMETRIC — bin lighting varies (LED, fluorescent, shadows)
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.8
        ),
        A.HueSaturationValue(
            hue_shift_limit=15,
            sat_shift_limit=30,
            val_shift_limit=20,
            p=0.6
        ),
        A.RandomGamma(gamma_limit=(80, 120), p=0.4),
        A.CLAHE(clip_limit=2.0, p=0.3),  # handle overexposure from flash

        # NOISE & BLUR — ESP32 camera is low quality
        A.OneOf([
            A.GaussNoise(var_limit=(10, 50), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
        ], p=0.5),
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1.0),   # item in free-fall blur
            A.GaussianBlur(blur_limit=3, p=1.0),
        ], p=0.4),

        # OCCLUSION — items partially covered by other waste
        A.CoarseDropout(
            max_holes=4,
            max_height=30,
            max_width=30,
            min_holes=1,
            fill_value=0,
            p=0.3
        ),

        # JPEG COMPRESSION — ESP32 streams compressed images
        A.ImageCompression(quality_lower=60, quality_upper=95, p=0.4),

    ], bbox_params=A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_visibility=0.3,        # drop boxes if <30% visible after transform
        clip=True
    ))


# ── Helpers ───────────────────────────────────────────────────────────────────
def read_yolo_labels(label_path):
    boxes, classes = [], []
    if not label_path.exists():
        return boxes, classes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls = int(parts[0])
                box = list(map(float, parts[1:]))
                # clamp to valid range
                box = [max(0.0, min(1.0, v)) for v in box]
                classes.append(cls)
                boxes.append(box)
    return boxes, classes


def write_yolo_labels(label_path, boxes, classes):
    with open(label_path, "w") as f:
        for cls, box in zip(classes, boxes):
            f.write(f"{cls} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n")


def dominant_class(classes):
    if not classes:
        return -1
    counts = defaultdict(int)
    for c in classes:
        counts[c] += 1
    return max(counts, key=counts.get)


# ── Main augmentation loop ────────────────────────────────────────────────────
def augment_split(split):
    src_img_dir = DATASET_DIR / "images" / split
    src_lbl_dir = DATASET_DIR / "labels" / split
    dst_img_dir = OUTPUT_DIR  / "images" / split
    dst_lbl_dir = OUTPUT_DIR  / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    image_files = list(src_img_dir.glob("*.jpg"))
    transform   = get_transform()

    original_count  = 0
    augmented_count = 0
    skipped_count   = 0

    for img_path in image_files:
        stem      = img_path.stem
        lbl_path  = src_lbl_dir / f"{stem}.txt"
        boxes, classes = read_yolo_labels(lbl_path)

        if not boxes:
            skipped_count += 1
            continue

        # ── Copy original ──────────────────────────────────────────────────
        shutil.copy(img_path, dst_img_dir / img_path.name)
        write_yolo_labels(dst_lbl_dir / f"{stem}.txt", boxes, classes)
        original_count += 1

        # ── Only augment train split ───────────────────────────────────────
        if split != "train":
            continue

        # determine how many augmented copies to make
        dom_cls = dominant_class(classes)
        n_aug   = OVERSAMPLE_FACTOR.get(dom_cls, 1)

        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  WARNING: could not read {img_path}")
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        for i in range(n_aug):
            try:
                result = transform(
                    image=image,
                    bboxes=boxes,
                    class_labels=classes
                )
                aug_boxes   = list(result["bboxes"])
                aug_classes = list(result["class_labels"])

                if not aug_boxes:
                    continue  # all boxes became invisible, skip

                aug_name = f"{stem}_aug{i:02d}"
                cv2.imwrite(
                    str(dst_img_dir / f"{aug_name}.jpg"),
                    cv2.cvtColor(result["image"], cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92]
                )
                write_yolo_labels(
                    dst_lbl_dir / f"{aug_name}.txt",
                    aug_boxes, aug_classes
                )
                augmented_count += 1

            except Exception as e:
                print(f"  ERROR augmenting {stem} iter {i}: {e}")
                continue

    return original_count, augmented_count, skipped_count


# ── Copy dataset.yaml ─────────────────────────────────────────────────────────
def write_yaml():
    yaml_content = f"""path: {OUTPUT_DIR.as_posix()}
train: images/train
val:   images/val
test:  images/test

nc: 4
names: [Plastic, Glass, Metal, Paper]
"""
    with open(OUTPUT_DIR / "dataset.yaml", "w") as f:
        f.write(yaml_content)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("Smart Bin — Augmentation Pipeline")
    print("=" * 55)

    total_orig = total_aug = total_skip = 0

    for split in ["train", "val", "test"]:
        print(f"\nProcessing {split}...")
        orig, aug, skip = augment_split(split)
        print(f"  Original images copied : {orig}")
        if split == "train":
            print(f"  Augmented images added : {aug}")
            print(f"  Skipped (no labels)    : {skip}")
        total_orig += orig
        total_aug  += aug
        total_skip += skip

    write_yaml()

    print("\n" + "=" * 55)
    print(f"Original images   : {total_orig}")
    print(f"Augmented added   : {total_aug}")
    print(f"Total train size  : {total_orig + total_aug}")
    print(f"Skipped           : {total_skip}")
    print(f"\nOutput → {OUTPUT_DIR}")
    print(f"YAML   → {OUTPUT_DIR / 'dataset.yaml'}")
    print("=" * 55)