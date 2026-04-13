# QuantumPhaseNet

**QuantumPhaseNet** is a ConvNeXt-Small-based deep learning model augmented with a novel **Quantum Phase Attention (QPA)** mechanism for Age-related Macular Degeneration (AMD) grading from high-resolution fundus images.

## Model Architecture

The model inserts a Quantum Phase Attention V2 (QPA) block after each of the four feature stages of ConvNeXt-Small. Each QPA block applies:
- **Channel attention** via learnable phase (θ) and amplitude (α) modulation using avg+max pooled features
- **Spatial attention** via a 7×7 depthwise convolutional phase offset
- **Dual-frequency interference**: `cos(θ) + sin(θ) + 0.5·(cos(2θ) + sin(2θ))`
- **LayerScale residual** with near-zero initialization (γ = 1e-4)

## Training Configuration

| Component             | Setting                                   |
|-----------------------|-------------------------------------------|
| Backbone              | ConvNeXt-Small (ImageNet-1K pretrained)   |
| Optimizer             | AdamW                                     |
| Learning rate         | 2e-4 (base), LLRD factor 0.65             |
| Scheduler             | Linear warmup (5 ep) + Cosine annealing   |
| Pre-processing        | CLAHE (clip=2.0, tile=8×8)                |
| Augmentation          | Flip, Rotate, ColorJitter, RandomErasing  |
| Label smoothing       | ε = 0.05                                  |
| Class weighting       | None (removed per ablation study)         |
| Epochs / Patience     | 60 / 12                                   |
| Batch size            | 32                                        |

## Dataset

**HYAMD** – High-Resolution Fundus Image Dataset for AMD Diagnosis  
3 classes: Control (0), Early AMD (1), Intermediate-Advanced AMD (2)  
Patient-level splitting via `StratifiedGroupKFold` to prevent data leakage.

## Scripts

| Script             | Description                                                    |
|--------------------|----------------------------------------------------------------|
| `train.py`         | Main training script – 5-fold CV with patient-level split      |
| `baseline.py`      | ConvNeXt-Small baseline – 5-fold CV, patient-level split       |
| `comparison.py`    | Single-split comparison: 14 backbones + QuantumPhaseNet on HYAMD |
| `ablation.py`      | Ablation study – measures contribution of each component       |
| `cross_dataset.py` | Cross-dataset generalization (HYAMD ↔ AMDNet23)                |
| `analysis.py`      | Parameter count, FLOPs, inference time, Grad-CAM, statistics   |

## Dataset Directory Structure

```
dataset_sinifli/
├── class_0_kontrol/
│   └── *.png
├── class_1_erken_amd/
│   └── *.png
└── class_2_orta_ileri_amd/
    └── *.png
```

For `baseline.py`, the raw HYAMD dataset with `labels.csv` is required at:
```
hyamd-high-resolution-fundus-image-dataset-for-age-related-macular-degeneration-amd-diagnosis-1.0.0/
├── Images/
└── labels/labels.csv
```

## Requirements

```bash
pip install torch torchvision scikit-learn scipy opencv-python
            openpyxl matplotlib seaborn pillow numpy pandas thop
```

## Usage

```bash
# Main model – 5-fold cross-validation
python train.py

# Baseline comparison
python baseline.py

# Single-split comparison of 14 architectures
python comparison.py

# Ablation study
python ablation.py

# Cross-dataset evaluation
python cross_dataset.py

# Model analysis (parameter count, FLOPs, Grad-CAM, statistics)
python analysis.py
```
