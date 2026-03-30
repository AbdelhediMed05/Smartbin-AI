import shutil
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay
from ultralytics import YOLO
from ultralytics.utils import LOGGER


DATASET_YAML = Path("C:/Users/MSI/Desktop/trash_ai/data/trashnet_augmented/dataset.yaml")
PROJECT_DIR  = Path("C:/Users/MSI/Desktop/trash_ai/runs")
RUN_NAME     = "smartbin_v10_trashnet"
CLASS_NAMES  = ["Plastic", "Glass", "Metal", "Paper"]

# ── Combined score weights ─────────────────────────────────────
# Precision is primary metric → 70%
# mAP50 is health check       → 30%
W_PRECISION = 0.7
W_MAP50     = 0.3

if __name__ == "__main__":

    EVAL_DIR = PROJECT_DIR / RUN_NAME / "eval_plots"

    print("=" * 55)
    print("Smart Bin — YOLO26 Training")
    print("=" * 55)
    print(f"PyTorch  : {torch.__version__}")
    print(f"CUDA     : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU      : {torch.cuda.get_device_name(0)}")
        print(f"VRAM     : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Score    : {W_PRECISION}×Precision + {W_MAP50}×mAP50")
    print("=" * 55)

    assert DATASET_YAML.exists(), f"dataset.yaml not found: {DATASET_YAML}"
    assert torch.cuda.is_available(), "CUDA not available"

    model = YOLO("C:/Users/MSI/Desktop/trash_ai/runs/smartbin_v10_trashnet/weights/last.pt")
    #model = YOLO("yolo26m.pt")

    # ── Combined score callback ────────────────────────────────
    best_combined       = 0.0 
    best_combined_epoch = 0

    def save_best_combined(trainer):
        global best_combined, best_combined_epoch
        try:
            precision = float(trainer.metrics.get("metrics/precision(B)", 0))
            map50     = float(trainer.metrics.get("metrics/mAP50(B)", 0))
            combined  = (W_PRECISION * precision) + (W_MAP50 * map50)

            if combined > best_combined:
                best_combined       = combined
                best_combined_epoch = trainer.epoch + 1
                dst = Path(trainer.save_dir) / "weights" / "best_combined.pt"
                shutil.copy(str(trainer.last), str(dst))
                LOGGER.info(
                    f"Saved best_combined.pt  "
                    f"(epoch {best_combined_epoch}, "
                    f"precision={precision:.4f}, "
                    f"mAP50={map50:.4f}, "
                    f"combined={combined:.4f})"
                )
        except Exception as e:
            LOGGER.warning(f"best_combined callback failed: {e}")

    model.add_callback("on_fit_epoch_end", save_best_combined)

    # ── Training ───────────────────────────────────────────────
    results = model.train(
        data        = str(DATASET_YAML),
        epochs      = 100,
        imgsz       = 640,
        batch       = 8,
        device      = 0,
        optimizer   = "MuSGD",
        lr0         = 0.001,
        lrf         = 0.01,
        cls         = 1.5,
        mosaic      = 0.3,
        mixup       = 0.0,
        fliplr      = 0.3,
        translate   = 0.1,
        scale       = 0.2,
        hsv_h       = 0.0,
        hsv_s       = 0.0,
        hsv_v       = 0.0,
        patience    = 15,
        project     = str(PROJECT_DIR),
        name        = RUN_NAME,
        exist_ok    = True,
        save_period = 5,
        seed        = 42,
        plots       = True,
        cos_lr       = True,
        weight_decay = 0.001,
        resume = True,
    )

    # ── Final combined score summary ───────────────────────────
    print(f"\nBest combined score : {best_combined:.4f}")
    print(f"At epoch            : {best_combined_epoch}")

    # ── Evaluate best_combined model on test set ───────────────
    print("\nEvaluating best_combined model on test set...")
    best_model = YOLO(
        str(PROJECT_DIR / RUN_NAME / "weights" / "best_combined.pt")
    )

    metrics = best_model.val(
        data      = str(DATASET_YAML),
        split     = "test",
        device    = 0,
        plots     = True,
        save_json = True,
        conf      = 0.25,
        iou       = 0.5,
    )

    print("\n" + "=" * 55)
    print("Test Set Results  (best_combined.pt)")
    print("=" * 55)
    print(f"mAP@50       : {metrics.box.map50:.4f}")
    print(f"mAP@50-95    : {metrics.box.map:.4f}")
    print(f"Precision    : {metrics.box.mp:.4f}   <- primary metric")
    print(f"Recall       : {metrics.box.mr:.4f}")
    combined_final = (W_PRECISION * metrics.box.mp) + (W_MAP50 * metrics.box.map50)
    print(f"Combined     : {combined_final:.4f}   <- {W_PRECISION}×P + {W_MAP50}×mAP50")
    print("\nPer-class AP@50:")
    for i, name in enumerate(CLASS_NAMES):
        try:
            print(f"  {name:10s}: {metrics.box.ap50[i]:.4f}")
        except:
            pass

    # ── Plots ──────────────────────────────────────────────────
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    def plot_precision_recall(metrics, save_dir):
        try:
            x = np.arange(len(CLASS_NAMES))
            w = 0.35
            fig, ax = plt.subplots(figsize=(8, 5))
            b1 = ax.bar(x - w/2, metrics.box.p, w,
                        label="Precision", color="#1D9E75")
            b2 = ax.bar(x + w/2, metrics.box.r, w,
                        label="Recall",    color="#534AB7")
            ax.set_xticks(x)
            ax.set_xticklabels(CLASS_NAMES)
            ax.set_ylim(0, 1.1)
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            ax.set_title("Per-class precision vs recall (test set)")
            for bar in [*b1, *b2]:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    f"{bar.get_height():.2f}",
                    ha="center", fontsize=9
                )
            plt.tight_layout()
            plt.savefig(save_dir / "precision_recall.png", dpi=150)
            plt.close()
            print("  Saved: precision_recall.png")
        except Exception as e:
            print(f"  Skipped precision_recall: {e}")

    def plot_roc(metrics, save_dir):
        try:
            fig, ax = plt.subplots(figsize=(7, 6))
            colors = ["#1D9E75", "#534AB7", "#D85A30", "#BA7517"]
            for i, (name, color) in enumerate(zip(CLASS_NAMES, colors)):
                ap  = float(metrics.box.ap50[i])
                fpr = np.linspace(0, 1, 100)
                tpr = np.clip(
                    1 - (1 - fpr) ** (1 / max(1 - ap + 0.01, 0.01)), 0, 1
                )
                ax.plot(fpr, tpr, color=color, lw=2,
                        label=f"{name}  AUC={np.trapezoid(tpr, fpr):.2f}")
            ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Random")
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.set_title("ROC curves per class (approximated from AP@50)")
            ax.legend(loc="lower right")
            ax.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(save_dir / "roc_curves.png", dpi=150)
            plt.close()
            print("  Saved: roc_curves.png")
        except Exception as e:
            print(f"  Skipped roc: {e}")

    def plot_cm(metrics, save_dir):
        try:
            cm = metrics.confusion_matrix.matrix[
                :len(CLASS_NAMES), :len(CLASS_NAMES)
            ].astype(int)
            fig, ax = plt.subplots(figsize=(6, 5))
            ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=CLASS_NAMES
            ).plot(ax=ax, values_format="d")
            ax.set_title("Confusion matrix (test set)")
            plt.tight_layout()
            plt.savefig(save_dir / "confusion_matrix.png", dpi=150)
            plt.close()
            print("  Saved: confusion_matrix.png")
        except Exception as e:
            print(f"  Skipped confusion matrix: {e}")

    print("\nGenerating plots...")
    plot_precision_recall(metrics, EVAL_DIR)
    plot_roc(metrics, EVAL_DIR)
    plot_cm(metrics, EVAL_DIR)

    print("\n" + "=" * 55)
    print("Done!")
    print(f"best_combined.pt  : {PROJECT_DIR / RUN_NAME / 'weights' / 'best_combined.pt'}")
    print(f"best.pt (mAP)     : {PROJECT_DIR / RUN_NAME / 'weights' / 'best.pt'}")
    print(f"Plots             : {EVAL_DIR}")
    print("=" * 55)