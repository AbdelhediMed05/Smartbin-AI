# SmartBin — AI Model

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Ultralytics-8.4.23-FF4081?style=flat-square" />
  <img src="https://img.shields.io/badge/ONNX-exported-gray?style=flat-square" />
  <img src="https://img.shields.io/badge/classes-Plastic%20·%20Glass%20·%20Metal%20·%20Paper-22c55e?style=flat-square" />
</p>

Training pipeline for the YOLO waste-classification model powering the SmartBin system. Covers dataset preparation, augmentation, training, evaluation, and ONNX export.

---

## SmartBin Ecosystem

This repository is one of three that make up the SmartBin system:

| Repository | Role |
|-----------|------|
| **[Smartbin-AI](https://github.com/AbdelhediMed05/Smartbin-AI)** ← you are here | Model training pipeline — dataset prep, training, evaluation, ONNX export |
| **[smartbin-api](https://github.com/AbdelhediMed05/smartbin-api)** | FastAPI backend — loads the exported `.onnx` model and serves predictions |
| **[smartbin-app](https://github.com/AbdelhediMed05/smartbin-app)** | Vanilla JS PWA — lets users photograph waste and view classification results |

**Data flow:**
```
ESP32 camera / mobile photo
        │
        ▼
 smartbin-app  ──POST /predict──►  smartbin-api  ──ONNX inference──►  Smartbin-AI model
        │                                │
        └──── bounding boxes + class ◄───┘
```

The `best_combined.onnx` produced here is the model file shipped inside `smartbin-api`.

---

## Project Overview

SmartBin is an automated waste-sorting prototype built in Tunisia. The hardware flow:

1. User inserts waste → ESP32 camera captures an image
2. Image sent to the [SmartBin API](https://github.com/AbdelhediMed05/smartbin-api) → YOLO model classifies the material
3. Servo motor directs the item into the correct compartment (Plastic / Glass / Metal / Paper)
4. QR code generated → user scans with the [SmartBin App](https://github.com/AbdelhediMed05/smartbin-app) → points awarded

---

## Model

| Property | Value |
|----------|-------|
| Architecture | YOLO26m (Ultralytics 8.4.23) |
| Parameters | 21.7M |
| GFLOPs | 74.7 |
| Classes | Plastic (0), Glass (1), Metal (2), Paper (3) |
| Input size | 480 × 480 (exported), 640 × 640 (training) |
| Export format | ONNX, opset 17, simplified |
| Inference backend | ONNX Runtime (CPU) — no PyTorch dependency |
| Inference time | ~300 ms on CPU |

### Custom training metric

```
Combined = 0.7 × Precision + 0.3 × mAP50
```

Precision is weighted higher because a misclassification sends waste into the wrong bin compartment — a false positive is costlier than a missed detection in this system.

---

## Training Strategy

Training was done in two stages:

**Stage 1 — SmartBin v5 (TACO dataset)**
Train from scratch on the augmented TACO-based dataset to learn real-world, in-the-wild waste appearance.

**Stage 2 — SmartBin v10 (TrashNet fine-tune)**
Fine-tune the TACO-trained weights on the cleaner TrashNet dataset to improve per-class precision and mAP.

---

## Results

### SmartBin v5 — TACO Dataset

Trained for 21 epochs on the augmented TACO-based SmartBin dataset.

| Metric | Value |
|--------|-------|
| Precision | 0.515 |
| Recall | 0.322 |
| mAP@50 | 0.314 |
| mAP@50-95 | 0.252 |
| **Best Combined** | **0.455** |

> TACO is a challenging real-world street litter dataset — lower absolute numbers but stronger generalization to unseen environments.

### SmartBin v10 — TrashNet Fine-tune (Deployed Model)

Fine-tuned from v5 weights on TrashNet for 96 epochs.

| Metric | Value |
|--------|-------|
| Precision | 0.950 |
| Recall | 0.926 |
| mAP@50 | 0.965 |
| mAP@50-95 | 0.835 |
| **Best Combined** | **0.954** |

> Fine-tuning on TrashNet's cleaner, top-down images dramatically improved all metrics while retaining the generalization from TACO pre-training.

---

## Repository Structure

```
Smartbin-AI/
├── data/
│   ├── train.py                        # Training script with custom combined-score callback
│   ├── evaluation.py                   # Standalone evaluation on test split
│   ├── prepare_dataset.py              # TACO → YOLO format (class mapping + split)
│   ├── prepare_trashnet_datasets.py    # TrashNet → YOLO format
│   ├── augment_dataset.py              # Augmentation pipeline for TACO dataset
│   ├── augment_datasets_trashnet.py    # Augmentation pipeline for TrashNet dataset
│   ├── merge_datasets.py               # Merges TACO-augmented + TrashNet-augmented splits
│   └── exp_to_onnx.py                  # Exports best_combined.pt → best_combined.onnx
│
├── runs/
│   ├── smartbin_v5/                    # Stage 1 — TACO-trained run
│   │   ├── results.png                 # Training curves
│   │   ├── confusion_matrix.png
│   │   ├── confusion_matrix_normalized.png
│   │   ├── BoxF1_curve.png
│   │   ├── BoxPR_curve.png
│   │   ├── BoxP_curve.png
│   │   ├── BoxR_curve.png
│   │   ├── labels.jpg
│   │   └── eval_plots/                 # Test-set evaluation plots
│   │
│   └── smartbin_v10_trashnet/          # Stage 2 — TrashNet fine-tuned run (deployed)
│       ├── results.png
│       ├── confusion_matrix.png
│       ├── confusion_matrix_normalized.png
│       ├── BoxF1_curve.png
│       ├── BoxPR_curve.png
│       ├── BoxP_curve.png
│       ├── BoxR_curve.png
│       ├── labels.jpg
│       └── eval_plots/
│
└── README.md
```

> **Note:** Model weights (`.pt`, `.onnx`) and datasets are not included in this repository due to size.

---

## Setup

### Requirements

```bash
pip install ultralytics>=8.4.0 torch>=2.0 numpy>=1.26 matplotlib scikit-learn Pillow
# For deployment inference only:
pip install onnxruntime
```

### Dataset paths

All scripts use absolute paths pointing to a local `trash_ai/data/` directory. Update the `TACO_ROOT`, `DATASET_YAML`, and `PROJECT_DIR` variables at the top of each script to match your environment before running.

---

## Training Pipeline

### 1. Prepare datasets

```bash
# TACO dataset → YOLO format
python data/prepare_dataset.py

# TrashNet dataset → YOLO format
python data/prepare_trashnet_datasets.py
```

### 2. Augment datasets

```bash
python data/augment_dataset.py
python data/augment_datasets_trashnet.py
```

### 3. Merge datasets (Stage 2)

```bash
python data/merge_datasets.py
```

### 4. Train

```bash
python data/train.py
```

Key hyperparameters used for the final run:

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | MuSGD |
| Learning rate | 0.001 (cosine decay, lrf=0.01) |
| Batch size | 8 |
| Epochs | 100 (early stopping patience=15) |
| Warmup | 3 epochs |
| Mosaic | 0.3 |
| Flip LR | 0.3 |
| Erasing | 0.4 |
| Weight decay | 0.001 |
| Seed | 42 |

The training script registers an `on_fit_epoch_end` callback that saves `best_combined.pt` whenever `0.7 × Precision + 0.3 × mAP50` reaches a new maximum.

### 5. Evaluate

```bash
python data/evaluation.py
```

Runs `best_combined.pt` on the test split and generates precision/recall bar charts, approximated ROC curves, and a confusion matrix under `runs/<run_name>/eval_plots/`.

### 6. Export to ONNX

```bash
python data/exp_to_onnx.py
```

Exports `best_combined.pt` to `best_combined.onnx` at 480 × 480, opset 17, with graph simplification. This is the file deployed in [smartbin-api](https://github.com/AbdelhediMed05/smartbin-api).

---

## ONNX Deployment Contract

The [smartbin-api](https://github.com/AbdelhediMed05/smartbin-api) loads this model via ONNX Runtime. The expected interface:

| Property | Value |
|----------|-------|
| Input name | `images` |
| Input shape | `(1, 3, 480, 480)` float32 |
| Input range | `[0.0, 1.0]` (normalized) |
| Output shape | `(1, 8, 8400)` — 4 bbox coords + 4 class scores |
| Recommended conf threshold | `0.45` |
| Recommended IOU threshold | `0.45` |
| Preprocessing | Letterbox-resize → RGB → normalize → `(1, 3, H, W)` |

---

## Known Limitations

- **Glass vs transparent plastic** — the model occasionally confuses clear plastic bottles with glass; both datasets under-represent transparent materials
- **Domain shift** — TACO images are street litter (ground level); the deployed camera is top-down inside a bin, which differs from training distribution
- Best performance on common recyclables: plastic bottles, metal cans, glass bottles, cardboard/paper sheets

---

## 🇹🇳 Made in Tunisia
