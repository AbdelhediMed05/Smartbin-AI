# ♻️ Smart Bin — AI Waste Sorting Model

An automated waste classification system using **YOLO26m** (Ultralytics, January 2026) to sort waste into **4 categories**: Plastic, Glass, Metal, and Paper. Built as part of the **Smart Bin** prototype — an intelligent waste sorting bin developed in Tunisia.

---

## 🎯 Project Overview

The Smart Bin is an automated waste sorting prototype:

1. **User inserts waste** → ESP32 camera captures image
2. **Image sent to cloud API** → YOLO model classifies the material
3. **Servo motor directs item** into the correct compartment (Plastic / Glass / Metal / Paper)
4. **QR code generated** → user scans with mobile app → points awarded

This repository contains the **AI model training pipeline** — dataset preparation, augmentation, training scripts, and evaluation results.

---

## 🏗️ Architecture

| Component | Details |
|-----------|---------|
| **Model** | YOLO26m — 21.7M parameters, 74.7 GFLOPs |
| **Framework** | Ultralytics 8.4.23 (January 2026) |
| **Classes** | Plastic (0), Glass (1), Metal (2), Paper (3) |
| **Input Size** | 640×640 |
| **Optimizer** | MuSGD, cosine LR schedule |
| **Training Data** | TACO dataset + TrashNet dataset (augmented) |
| **Custom Metric** | Combined = 0.7 × Precision + 0.3 × mAP50 |

> **Why precision-weighted?** Wrong classification = waste goes into the wrong bin compartment. Precision errors are costlier than recall errors in this system.

---

## 📊 Results

### SmartBin v5 — TACO Dataset (Best Version)

Trained on the augmented TACO-based SmartBin dataset for 21 epochs.

| Metric | Value |
|--------|-------|
| **Precision** | 0.515 |
| **Recall** | 0.322 |
| **mAP@50** | 0.314 |
| **mAP@50-95** | 0.252 |
| **Best Combined** | 0.455 |

> TACO is a challenging real-world street litter dataset — lower absolute numbers but robust generalization.

### SmartBin v10 — TrashNet Dataset (Final Combined Model)

Fine-tuned from the TACO-trained model on the TrashNet dataset for 96 epochs with augmentation.

| Metric | Value |
|--------|-------|
| **Precision** | 0.950 |
| **Recall** | 0.926 |
| **mAP@50** | 0.965 |
| **mAP@50-95** | 0.835 |
| **Best Combined** | 0.954 |

> Fine-tuning on TrashNet's cleaner images dramatically improved performance while retaining TACO's generalization.

---

## 📁 Repository Structure

```
trash_ai/
├── data/
│   ├── train.py                    # Training script with custom combined-score callback
│   ├── evaluation.py               # Model evaluation & metrics
│   ├── prepare_dataset.py          # TACO dataset preparation (YOLO format)
│   ├── prepare_trashnet_datasets.py # TrashNet dataset preparation
│   ├── augment_dataset.py          # Data augmentation pipeline
│   ├── augment_datasets_trashnet.py # TrashNet-specific augmentation
│   ├── merge_datasets.py           # Dataset merging utility
│   ├── exp_to_onnx.py              # Export model to ONNX format
│
│
├── runs/
│   ├── smartbin_v5/                # Best TACO-trained run
│   │   ├── args.yaml               # Training hyperparameters
│   │   ├── results.csv             # Epoch-by-epoch metrics
│   │   ├── results.png             # Training curves
│   │   ├── confusion_matrix.png    # Confusion matrix
│   │   ├── confusion_matrix_normalized.png
│   │   ├── Box*_curve.png          # PR, F1, P, R curves
│   │   ├── labels.jpg              # Dataset label distribution
│   │   └── eval_plots/             # Test set evaluation plots
│   │
│   └── smartbin_v10_trashnet/      # Final TrashNet fine-tuned run
│       ├── args.yaml
│       ├── results.csv
│       ├── results.png
│       ├── confusion_matrix.png
│       ├── confusion_matrix_normalized.png
│       ├── Box*_curve.png
│       ├── labels.jpg
│       ├── eval_plots/             # TrashNet test evaluation
│       
│
└── README.md
```

> **Note:** Model weights (`.pt`, `.onnx`) and datasets are not included in this repository.

---

## 🔧 Training Pipeline

### 1. Dataset Preparation

```bash
# Prepare TACO dataset into YOLO format
python data/prepare_dataset.py

# Prepare TrashNet dataset
python data/prepare_trashnet_datasets.py
```

### 2. Data Augmentation

```bash
# Augment TACO dataset
python data/augment_dataset.py

# Augment TrashNet dataset
python data/augment_datasets_trashnet.py
```

### 3. Training

The training script uses a **custom combined-score callback** that saves `best_combined.pt` based on `0.7 × Precision + 0.3 × mAP50`:

```bash
python data/train.py
```

Key training hyperparameters:
- **Optimizer**: MuSGD (lr=0.001, weight_decay=0.001)
- **Batch size**: 8
- **Cosine LR** with warmup (3 epochs)
- **Augmentation**: mosaic=0.3, fliplr=0.3, erasing=0.4, randaugment
- **Early stopping**: patience=15

### 4. Export to ONNX

```python
from ultralytics import YOLO
model = YOLO("runs/smartbin_v5/weights/best_combined.pt")
model.export(format="onnx", imgsz=640, simplify=True, opset=17)
```

---

## 🚀 Deployment

The trained model is deployed as an **ONNX model** (~42MB) for CPU inference:

- **Inference backend**: `onnxruntime` (no PyTorch dependency)
- **Input**: (1, 3, 640, 640) float32, normalized [0, 1]
- **Output**: (1, 8, 8400) — 4 bbox values (cx, cy, w, h) + 4 class scores
- **Recommended confidence threshold**: 0.45
- **Recommended IOU threshold**: 0.60
- **Inference time**: ~300ms on CPU

---

## ⚠️ Known Limitations

- **Glass detection** is weaker — the model was trained on street litter images; transparent plastic bottles can be confused with glass
- **TACO dataset** contains mostly outdoor/street waste — top-down bin camera images may differ
- Best results on common recyclables: plastic bottles, metal cans, glass bottles, cardboard/paper

---

## 🛠️ Requirements

```
ultralytics>=8.4.0
torch>=2.0
numpy>=1.26
matplotlib
scikit-learn
Pillow
onnxruntime  # for deployment only
```

---

## 📜 License

This project is developed for research and educational purposes as part of the Smart Bin waste sorting prototype.

---

## 🇹🇳 Made in Tunisia
