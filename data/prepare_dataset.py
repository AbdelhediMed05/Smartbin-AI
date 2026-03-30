import json
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
from collections import defaultdict

TACO_ROOT = Path("C:/Users/MSI/Desktop/trash_ai/data")
OUT_DIR   = TACO_ROOT / "smartbin_dataset"

# ── 1. Corrected CLASS_MAP using exact TACO category names ────────────────────
CLASS_MAP = {
    # PLASTIC
    "Other plastic bottle"      : "Plastic",
    "Clear plastic bottle"      : "Plastic",
    "Plastic film"              : "Plastic",
    "Single-use carrier bag"    : "Plastic",
    "Polypropylene bag"         : "Plastic",
    "Other plastic wrapper"     : "Plastic",
    "Crisp packet"              : "Plastic",
    "Garbage bag"               : "Plastic",
    "Six pack rings"            : "Plastic",
    "Plastic lid"               : "Plastic",
    "Plastic bottle cap"        : "Plastic",
    "Plastic straw"             : "Plastic",
    "Plastic utensils"          : "Plastic",
    "Disposable plastic cup"    : "Plastic",
    "Other plastic cup"         : "Plastic",
    "Foam cup"                  : "Plastic",
    "Spread tub"                : "Plastic",
    "Tupperware"                : "Plastic",
    "Disposable food container" : "Plastic",
    "Foam food container"       : "Plastic",
    "Other plastic container"   : "Plastic",
    "Plastic glooves"           : "Plastic",   # note TACO typo: "glooves"
    "Styrofoam piece"           : "Plastic",
    "Squeezable tube"           : "Plastic",
    "Other plastic"             : "Plastic",

    # GLASS
    "Glass bottle"              : "Glass",
    "Glass cup"                 : "Glass",
    "Glass jar"                 : "Glass",
    "Broken glass"              : "Glass",

    # METAL
    "Aluminium foil"            : "Metal",
    "Aluminium blister pack"    : "Metal",
    "Carded blister pack"       : "Metal",
    "Metal bottle cap"          : "Metal",
    "Metal lid"                 : "Metal",
    "Food Can"                  : "Metal",
    "Aerosol"                   : "Metal",
    "Drink can"                 : "Metal",
    "Pop tab"                   : "Metal",
    "Scrap metal"               : "Metal",

    # PAPER / CARDBOARD
    "Magazine paper"            : "Paper",
    "Tissues"                   : "Paper",
    "Wrapping paper"            : "Paper",
    "Normal paper"              : "Paper",
    "Paper bag"                 : "Paper",
    "Plastified paper bag"      : "Paper",
    "Paper cup"                 : "Paper",
    "Paper straw"               : "Paper",
    "Toilet tube"               : "Paper",
    "Other carton"              : "Paper",
    "Egg carton"                : "Paper",
    "Drink carton"              : "Paper",
    "Corrugated carton"         : "Paper",
    "Meal carton"               : "Paper",
    "Pizza box"                 : "Paper",

    # IGNORED (not in your 4 classes)
    # "Battery", "Food waste", "Rope & strings",
    # "Shoe", "Unlabeled litter", "Cigarette"
}

TARGET_CLASSES = ["Plastic", "Glass", "Metal", "Paper"]

# ── 2. Read each batch annotation separately (safest approach) ────────────────
print("Scanning batch folders...")

merged_images  = {}   # global_img_id → metadata
merged_anns    = []   # unified annotation list
global_img_id  = 0
global_ann_id  = 0

batch_folders = sorted(
    [d for d in TACO_ROOT.iterdir() if d.is_dir() and d.name.startswith("batch_")],
    key=lambda d: int(d.name.split("_")[1])
)
print(f"Found {len(batch_folders)} batches: {[b.name for b in batch_folders]}")

for batch_dir in batch_folders:
    ann_file = batch_dir / "annotations.json"
    if not ann_file.exists():
        print(f"  WARNING: no annotations.json in {batch_dir.name}")
        continue

    with open(ann_file, encoding="utf-8") as f:
        data = json.load(f)

    # local category id → name
    local_cat = {c["id"]: c["name"] for c in data.get("categories", [])}

    # local image id → global id
    local_to_global = {}
    for img in data.get("images", []):
        global_img_id += 1
        local_to_global[img["id"]] = global_img_id

        # build the correct path: batch_X / filename
        fname = img["file_name"]
        if "/" in fname or "\\" in fname:
            # already has a path prefix, keep as-is
            full_path = fname
        else:
            full_path = f"{batch_dir.name}/{fname}"

        merged_images[global_img_id] = {
            "id"       : global_img_id,
            "file_name": full_path,
            "width"    : img["width"],
            "height"   : img["height"],
            "batch"    : batch_dir.name,
        }

    # remap annotations
    for ann in data.get("annotations", []):
        global_ann_id += 1
        merged_anns.append({
            "id"           : global_ann_id,
            "image_id"     : local_to_global[ann["image_id"]],
            "category_name": local_cat.get(ann["category_id"], ""),
            "bbox"         : ann["bbox"],
        })

print(f"\nTotal images merged      : {len(merged_images)}")
print(f"Total annotations merged : {len(merged_anns)}")

# ── 3. Map to 4 classes ────────────────────────────────────────────────────────
img_annotations = defaultdict(list)
skipped_cats    = defaultdict(int)
mapped = 0

for ann in merged_anns:
    cat_name  = ann["category_name"]
    target    = CLASS_MAP.get(cat_name)
    if target is None:
        skipped_cats[cat_name] += 1
        continue
    class_idx = TARGET_CLASSES.index(target)
    img_annotations[ann["image_id"]].append((class_idx, ann["bbox"]))
    mapped += 1

print(f"\nAnnotations mapped       : {mapped}")
print(f"Annotations skipped      : {sum(skipped_cats.values())}")
if skipped_cats:
    print("Skipped category breakdown:")
    for cat, count in sorted(skipped_cats.items(), key=lambda x: -x[1]):
        print(f"  '{cat}': {count}")

# Class distribution
class_counts = defaultdict(int)
for anns in img_annotations.values():
    for cls, _ in anns:
        class_counts[TARGET_CLASSES[cls]] += 1

print(f"\nClass distribution:")
for cls in TARGET_CLASSES:
    print(f"  {cls:10s}: {class_counts[cls]}")

print(f"\nImages with usable labels: {len(img_annotations)}")

# ── 4. COCO bbox → YOLO ───────────────────────────────────────────────────────
def coco_to_yolo(bbox, img_w, img_h):
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    return cx, cy, w / img_w, h / img_h

# ── 5. Stratified split ────────────────────────────────────────────────────────
def dominant_class(anns):
    counts = defaultdict(int)
    for cls, _ in anns:
        counts[cls] += 1
    return max(counts, key=counts.get)

valid_ids        = list(img_annotations.keys())
labels_for_split = [dominant_class(img_annotations[i]) for i in valid_ids]

train_ids, temp_ids, _, temp_labels = train_test_split(
    valid_ids, labels_for_split,
    test_size=0.30, stratify=labels_for_split, random_state=42
)
val_ids, test_ids,_,_ = train_test_split(
    temp_ids, temp_labels,
    test_size=0.33, stratify=temp_labels, random_state=42
)

print(f"\nSplit:")
print(f"  Train : {len(train_ids)}")
print(f"  Val   : {len(val_ids)}")
print(f"  Test  : {len(test_ids)}")

# ── 6. Copy images + write labels ─────────────────────────────────────────────
missing = 0

for split, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
    (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    for img_id in ids:
        meta = merged_images[img_id]
        src  = TACO_ROOT / meta["file_name"]

        # handle .jpg / .JPG extension mismatch
        if not src.exists():
            src = src.with_suffix(".JPG")
        if not src.exists():
            src = src.with_suffix(".jpg")
        if not src.exists():
            print(f"  MISSING: {meta['file_name']}")
            missing += 1
            continue

        shutil.copy(src, OUT_DIR / "images" / split / f"{img_id}.jpg")

        with open(OUT_DIR / "labels" / split / f"{img_id}.txt", "w") as lf:
            for cls_idx, bbox in img_annotations[img_id]:
                cx, cy, w, h = coco_to_yolo(bbox, meta["width"], meta["height"])
                lf.write(f"{cls_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

print(f"Missing files            : {missing}")

# ── 7. dataset.yaml ───────────────────────────────────────────────────────────
yaml_content = f"""path: {OUT_DIR.as_posix()}
train: images/train
val:   images/val
test:  images/test

nc: 4
names: [Plastic, Glass, Metal, Paper]
"""
with open(OUT_DIR / "dataset.yaml", "w") as f:
    f.write(yaml_content)

print(f"\nDone → {OUT_DIR}")