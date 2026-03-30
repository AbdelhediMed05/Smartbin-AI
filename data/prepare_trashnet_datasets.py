import shutil
from pathlib import Path
from collections import Counter

# ─── PATHS ────────────────────────────────────────────────────────────────────
BASE         = Path("C:/Users/MSI/Desktop/trash_ai/data")
TRASHNET_DIR = BASE / "trashnet"
OUT_DIR      = BASE / "trashnet_prepared"
# ──────────────────────────────────────────────────────────────────────────────

# TrashNet → your 4 classes
# 0=cardboard → Paper(3)
# 1=glass     → Glass(1)
# 2=metal     → Metal(2)
# 3=paper     → Paper(3)
# 4=plastic   → Plastic(0)
# 5=trash     → SKIP (ambiguous)
REMAP = {
    0: 3,    # cardboard → Paper
    1: 1,    # glass     → Glass
    2: 2,    # metal     → Metal
    3: 3,    # paper     → Paper
    4: 0,    # plastic   → Plastic
    5: None, # trash     → SKIP
}

YOUR_CLASSES   = {0: "Plastic", 1: "Glass", 2: "Metal", 3: "Paper"}
TRASHNET_NAMES = {0: "cardboard", 1: "glass", 2: "metal",
                  3: "paper", 4: "plastic", 5: "trash"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def remap_label_file(src: Path, dst: Path, remap: dict) -> Counter:
    stats = Counter()
    if not src.exists():
        return stats

    lines_out = []
    for line in src.read_text().strip().splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        src_id = int(parts[0])
        dst_id = remap.get(src_id)
        if dst_id is None:
            stats["skipped"] += 1
            continue
        parts[0] = str(dst_id)
        lines_out.append(" ".join(parts))
        stats[f"class_{dst_id}"] += 1
        stats["kept"] += 1

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines_out) + "\n" if lines_out else "")
    if lines_out:
        stats["files_written"] += 1
    else:
        stats["empty"] += 1
    return stats


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        p = images_dir / (stem + ext)
        if p.exists():
            return p
    for p in images_dir.rglob(stem + ".*"):
        if p.suffix in IMG_EXTS:
            return p
    return None


# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("PREPARE TRASHNET")
print("=" * 60)

print("\nClass mapping:")
for src_id, dst_id in REMAP.items():
    src_name = TRASHNET_NAMES[src_id]
    dst_name = YOUR_CLASSES[dst_id] if dst_id is not None else "SKIP"
    arrow = "→"
    print(f"  [{src_id}] {src_name:<12} {arrow} {dst_name}")

total_stats = Counter()

for split in ["train", "valid", "test"]:
    src_lbl_dir = TRASHNET_DIR / split / "labels"
    src_img_dir = TRASHNET_DIR / split / "images"
    dst_lbl_dir = OUT_DIR / split / "labels"
    dst_img_dir = OUT_DIR / split / "images"

    if not src_lbl_dir.exists():
        print(f"\n  [{split}] SKIP — no labels directory")
        continue

    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    dst_img_dir.mkdir(parents=True, exist_ok=True)

    split_stats = Counter()
    img_copied  = 0
    img_missing = 0

    for lbl_path in sorted(src_lbl_dir.rglob("*.txt")):
        stem    = lbl_path.stem
        dst_lbl = dst_lbl_dir / lbl_path.name
        stats   = remap_label_file(lbl_path, dst_lbl, REMAP)
        split_stats += stats

        img_path = find_image(src_img_dir, stem)
        if img_path:
            shutil.copy2(img_path, dst_img_dir / img_path.name)
            img_copied += 1
        else:
            img_missing += 1

    total_stats += split_stats
    print(f"\n  [{split}]")
    print(f"    Images copied    : {img_copied}")
    print(f"    Images missing   : {img_missing}")
    print(f"    Annotations kept : {split_stats['kept']}")
    print(f"    Annotations skip : {split_stats['skipped']}")
    print(f"    Per-class kept:")
    for cid, name in YOUR_CLASSES.items():
        print(f"      [{cid}] {name:<10}: {split_stats[f'class_{cid}']}")

print("\n" + "=" * 60)
print("PREPARE COMPLETE")
print(f"  Output → {OUT_DIR}")
print(f"  Total annotations kept  : {total_stats['kept']}")
print(f"  Total annotations skipped: {total_stats['skipped']}")
print("Run augment_trashnet.py next.")
print("=" * 60)