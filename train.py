"""
QuantumPhaseNet - 5-Fold Cross-Validation Training (Patient-Level Split)
========================================================================
Dataset  : HYAMD (High-resolution fundus images for AMD diagnosis)
Model    : QuantumPhaseNet (ConvNeXt-Small + Quantum Phase Attention)
Split    : StratifiedGroupKFold - all images from the same patient
           are assigned exclusively to either train or validation.
           Patient group is extracted from the filename:
             000917597_L_3.png  ->  group "000917597_L"  (patient + laterality)

Training configuration (ablation-optimised):
  - Layer-wise Learning Rate Decay (LLRD, factor=0.65)
  - Linear warmup (5 epochs) + cosine annealing
  - CLAHE pre-processing
  - Label smoothing (epsilon=0.05)
  - No class weighting (ablation finding: removing it improves F1)

Requirements:
  pip install torch torchvision scikit-learn opencv-python
              openpyxl matplotlib seaborn pillow numpy

Output: results/  (checkpoints, plots, Excel report)
"""

from __future__ import annotations
import math, time, warnings, traceback
from pathlib import Path
from copy import deepcopy

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import convnext_small, ConvNeXt_Small_Weights
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_auc_score,
)
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.drawing.image import Image as XLImage

warnings.filterwarnings("ignore")

try:
    import cv2; _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
SEED         = 42
K_FOLDS      = 5
IMG_SIZE     = 224
NUM_CLASSES  = 3
NUM_WORKERS  = 4

NUM_EPOCHS   = 60
PATIENCE     = 12
DROPOUT_P    = 0.35

LLRD_FACTOR  = 0.65
BASE_LR      = 2e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTH = 0.05
BATCH_SIZE   = 32
WARMUP_EP    = 5

CNX_S_DIMS   = [96, 192, 384, 768]

DATA_DIR  = Path(__file__).parent / "dataset_sinifli"
OUT_DIR   = Path(__file__).parent / "results"
CKPT_DIR  = OUT_DIR / "checkpoints"
PLOTS_DIR = OUT_DIR / "plots"
for d in [OUT_DIR, CKPT_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Control", "Early AMD", "Intermediate-Advanced AMD"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Patient-level grouping utilities
# ---------------------------------------------------------------------------
def extract_patient_id(filepath: str) -> str:
    """Extract patient + laterality group from filename.

    HYAMD filename format: {patient_id}_{eye}_{visit}.png
    Example: 000917597_L_3.png  ->  '000917597_L'
    """
    stem  = Path(filepath).stem
    parts = stem.split("_")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return parts[0]


def build_groups(dataset: ImageFolder) -> np.ndarray:
    return np.array([extract_patient_id(path) for path, _ in dataset.samples])


def verify_no_leakage(train_idx, val_idx, groups: np.ndarray) -> bool:
    train_patients = set(groups[train_idx])
    val_patients   = set(groups[val_idx])
    overlap        = train_patients & val_patients
    if overlap:
        print(f"  [WARNING] Patient leakage detected: {len(overlap)} shared patients")
        return False
    print(f"  [OK] Leakage check: train={len(train_patients)}, "
          f"val={len(val_patients)}, shared=0")
    return True


# ---------------------------------------------------------------------------
# CLAHE pre-processing
# ---------------------------------------------------------------------------
class CLAHETransform:
    def __init__(self, clip=2.0, tile=8):
        self.clip, self.tile = clip, tile

    def __call__(self, img):
        if not _HAS_CV2:
            return img
        arr = np.array(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(self.clip, (self.tile, self.tile))
        return Image.fromarray(
            cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2RGB)
        )


def get_transforms(is_train: bool):
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    if is_train:
        steps = [transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32))]
        if _HAS_CV2:
            steps.append(CLAHETransform())
        steps += [
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(15),
            transforms.ColorJitter(0.3, 0.3, 0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.1)),
        ]
    else:
        steps = [transforms.Resize((IMG_SIZE, IMG_SIZE))]
        if _HAS_CV2:
            steps.append(CLAHETransform())
        steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


class TransformSubset(Dataset):
    def __init__(self, base, indices, transform):
        self.base, self.indices, self.transform = base, indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        path, label = self.base.samples[self.indices[idx]]
        return self.transform(Image.open(path).convert("RGB")), label


def make_loaders(train_idx, val_idx, full_ds):
    tr_ds = TransformSubset(full_ds, train_idx, get_transforms(True))
    vl_ds = TransformSubset(full_ds, val_idx,   get_transforms(False))
    tr_ld = DataLoader(tr_ds, BATCH_SIZE, shuffle=True,
                       num_workers=NUM_WORKERS, pin_memory=True)
    vl_ld = DataLoader(vl_ds, BATCH_SIZE, shuffle=False,
                       num_workers=NUM_WORKERS, pin_memory=True)
    return tr_ld, vl_ld


# ---------------------------------------------------------------------------
# Quantum Phase Attention V2
# ---------------------------------------------------------------------------
class QuantumPhaseAttentionV2(nn.Module):
    """Quantum-inspired attention module combining channel and spatial attention
    via learnable phase and amplitude modulation.

    For each stage output x (B, C, H, W):
      1. Channel context: avg + max pooled features -> phase (theta) and amplitude (alpha)
      2. Spatial context: avg + max along channel dim -> spatial phase offset
      3. Combined: q = alpha ? x ? (cos(theta+sp) + sin(theta+sp) + harmonics) / norm
      4. Residual with learnable gamma: out = x + gamma ? q
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 16)
        self.phase_fc = nn.Sequential(
            nn.Linear(channels * 2, mid * 2), nn.GELU(),
            nn.Linear(mid * 2, channels),
        )
        self.amp_fc = nn.Sequential(
            nn.Linear(channels * 2, mid * 2), nn.GELU(),
            nn.Linear(mid * 2, channels), nn.Sigmoid(),
        )
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2, 16, 7, padding=3, bias=False), nn.GELU(),
            nn.Conv2d(16, 1, 1, bias=False),
        )
        nn.init.constant_(self.spatial_conv[0].weight, 0)
        nn.init.constant_(self.spatial_conv[2].weight, 0)
        self.gamma = nn.Parameter(torch.full((channels, 1, 1), 1e-4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        avg_c = x.flatten(2).mean(2)
        max_c = x.flatten(2).max(2).values
        ctx   = torch.cat([avg_c, max_c], 1)
        theta = self.phase_fc(ctx).view(B, C, 1, 1)
        amp   = self.amp_fc(ctx).view(B, C, 1, 1)
        avg_s = x.mean(1, keepdim=True)
        max_s = x.max(1, keepdim=True).values
        sp    = self.spatial_conv(torch.cat([avg_s, max_s], 1))
        theta_full = theta + sp
        f1 = torch.cos(theta_full) + torch.sin(theta_full)
        f2 = torch.cos(2 * theta_full) + torch.sin(2 * theta_full)
        q  = amp * x * (f1 + 0.5 * f2) / (1.5 * math.sqrt(2))
        return x + self.gamma * q


# ---------------------------------------------------------------------------
# QuantumPhaseNet model
# ---------------------------------------------------------------------------
class QuantumPhaseNet(nn.Module):
    """ConvNeXt-Small backbone augmented with Quantum Phase Attention (QPA)
    blocks inserted after each of the four feature stages."""

    def __init__(self):
        super().__init__()
        f = convnext_small(weights=ConvNeXt_Small_Weights.DEFAULT).features
        self.stem   = f[0]
        self.stage1 = f[1]; self.qa1 = QuantumPhaseAttentionV2(CNX_S_DIMS[0])
        self.down1  = f[2]
        self.stage2 = f[3]; self.qa2 = QuantumPhaseAttentionV2(CNX_S_DIMS[1])
        self.down2  = f[4]
        self.stage3 = f[5]; self.qa3 = QuantumPhaseAttentionV2(CNX_S_DIMS[2])
        self.down3  = f[6]
        self.stage4 = f[7]; self.qa4 = QuantumPhaseAttentionV2(CNX_S_DIMS[3])
        self.head   = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.LayerNorm(CNX_S_DIMS[3]),
            nn.Dropout(DROPOUT_P), nn.Linear(CNX_S_DIMS[3], NUM_CLASSES),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.qa1(self.stage1(x)); x = self.down1(x)
        x = self.qa2(self.stage2(x)); x = self.down2(x)
        x = self.qa3(self.stage3(x)); x = self.down3(x)
        x = self.qa4(self.stage4(x))
        return self.head(x)

    def llrd_param_groups(self) -> list[dict]:
        """Layer-wise Learning Rate Decay (LLRD) parameter groups.
        Earlier stages receive exponentially smaller learning rates."""
        def params(*modules):
            seen, out = set(), []
            for m in modules:
                for p in m.parameters():
                    if id(p) not in seen:
                        seen.add(id(p)); out.append(p)
            return out
        f = LLRD_FACTOR
        return [
            {"params": params(self.head, self.qa1, self.qa2, self.qa3, self.qa4),
             "lr": BASE_LR,        "name": "head+qpa"},
            {"params": params(self.stage4, self.down3),
             "lr": BASE_LR * f,    "name": "stage4"},
            {"params": params(self.stage3, self.down2),
             "lr": BASE_LR * f**2, "name": "stage3"},
            {"params": params(self.stage2, self.down1),
             "lr": BASE_LR * f**3, "name": "stage2"},
            {"params": params(self.stage1, self.stem),
             "lr": BASE_LR * f**4, "name": "stage1+stem"},
        ]


# ---------------------------------------------------------------------------
# Optimizer and scheduler
# ---------------------------------------------------------------------------
def make_optimizer(model: QuantumPhaseNet) -> optim.AdamW:
    groups = [g for g in model.llrd_param_groups() if len(g["params"]) > 0]
    return optim.AdamW(groups, weight_decay=WEIGHT_DECAY)


def make_scheduler(optimizer: optim.AdamW):
    """Linear warmup for WARMUP_EP epochs, then cosine annealing."""
    def lr_lambda(epoch):
        if epoch < WARMUP_EP:
            return (epoch + 1) / WARMUP_EP
        progress = (epoch - WARMUP_EP) / max(NUM_EPOCHS - WARMUP_EP, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    ls, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs   = imgs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            out  = model(imgs)
            loss = criterion(out, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        ls      += loss.item() * labels.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total   += labels.size(0)
    return ls / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    all_p, all_l, all_pr, ls = [], [], [], 0.0
    for imgs, labels in loader:
        imgs   = imgs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE)
        out    = model(imgs)
        probs  = torch.softmax(out, 1)
        ls    += criterion(out, labels).item() * labels.size(0)
        all_p.extend(probs.argmax(1).cpu().numpy())
        all_l.extend(labels.cpu().numpy())
        all_pr.extend(probs.cpu().numpy())

    y, p, pr = np.array(all_l), np.array(all_p), np.array(all_pr)
    n   = max(len(y), 1)
    acc = accuracy_score(y, p)
    mf1 = f1_score(y, p, average="macro",    zero_division=0)
    wf1 = f1_score(y, p, average="weighted", zero_division=0)
    mpr = precision_score(y, p, average="macro", zero_division=0)
    mrc = recall_score(y, p, average="macro",    zero_division=0)
    try:
        auc = roc_auc_score(y, pr, multi_class="ovr", average="macro")
    except Exception:
        auc = float("nan")
    per = classification_report(y, p, target_names=CLASS_NAMES,
                                labels=list(range(NUM_CLASSES)),
                                output_dict=True, zero_division=0)
    return {"loss": ls / n, "accuracy": acc, "macro_f1": mf1,
            "weighted_f1": wf1, "macro_p": mpr, "macro_r": mrc,
            "auc": auc, "per_class": per, "preds": p, "labels": y}


def run_fold(fold_idx: int, train_idx, val_idx, full_ds, groups):
    fold_num = fold_idx + 1

    verify_no_leakage(train_idx, val_idx, groups)

    tr_cls = np.bincount(np.array(full_ds.targets)[train_idx], minlength=NUM_CLASSES)
    vl_cls = np.bincount(np.array(full_ds.targets)[val_idx],   minlength=NUM_CLASSES)
    print(f"  Train: {len(train_idx)} images | class dist: {tr_cls.tolist()}")
    print(f"  Val  : {len(val_idx)}   images | class dist: {vl_cls.tolist()}")

    tr_ld, vl_ld = make_loaders(train_idx, val_idx, full_ds)
    model     = QuantumPhaseNet().to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    optimizer = make_optimizer(model)
    scheduler = make_scheduler(optimizer)
    scaler    = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    for pg in optimizer.param_groups:
        print(f"    {pg['name']:>14}: LR = {pg['lr']:.2e}")

    best_f1, best_w, patience_cnt = -1.0, None, 0
    hist = {k: [] for k in ("tr_loss", "tr_acc", "val_loss", "val_acc", "val_f1")}
    t0   = time.time()

    for ep in range(1, NUM_EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, tr_ld, optimizer, criterion, scaler)
        val_m           = evaluate(model, vl_ld, criterion)
        scheduler.step()

        hist["tr_loss"].append(tr_loss)
        hist["tr_acc"].append(tr_acc)
        hist["val_loss"].append(val_m["loss"])
        hist["val_acc"].append(val_m["accuracy"])
        hist["val_f1"].append(val_m["macro_f1"])

        flag = ""
        if val_m["macro_f1"] > best_f1:
            best_f1      = val_m["macro_f1"]
            best_w       = deepcopy(model.state_dict())
            patience_cnt = 0
            flag         = " *"
            torch.save(best_w, CKPT_DIR / f"best_fold{fold_num}.pt")
        else:
            patience_cnt += 1

        if ep <= 5 or ep % 5 == 0:
            cur_lr = optimizer.param_groups[0]["lr"]
            print(f"  Ep {ep:02d}/{NUM_EPOCHS} | "
                  f"loss={tr_loss:.4f} acc={tr_acc:.4f} | "
                  f"val_f1={val_m['macro_f1']:.4f}{flag}  [lr={cur_lr:.2e}]")

        if patience_cnt >= PATIENCE:
            print(f"  Early stop @ ep {ep}")
            break

    model.load_state_dict(best_w)
    elapsed = time.time() - t0
    final   = evaluate(model, vl_ld, criterion)
    print(f"  Fold {fold_num}: F1={final['macro_f1']:.4f}  "
          f"acc={final['accuracy']:.4f}  auc={final['auc']:.4f}  "
          f"({elapsed/60:.1f} min)")
    return {"fold": fold_num, "metrics": final, "history": hist, "elapsed": elapsed}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_cm(labels, preds, title, path):
    cm  = confusion_matrix(labels, preds)
    pct = cm.astype(float) / cm.sum(1, keepdims=True) * 100
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title, fontsize=11, fontweight="bold")
    for ax, data, fmt, t in zip(axes, [cm, pct], ["d", ".1f"], ["Count", "%"]):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", ax=ax,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    linewidths=0.5, linecolor="white",
                    annot_kws={"size": 9, "weight": "bold"})
        ax.set_title(t, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def plot_curves(hist, title, path):
    ep = range(1, len(hist["tr_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title, fontweight="bold")
    for ax, (tk, vk, lbl) in zip(axes, [
        ("tr_loss", "val_loss", "Loss"),
        ("tr_acc",  "val_acc",  "Accuracy"),
        (None,      "val_f1",   "Val Macro F1"),
    ]):
        if tk:
            ax.plot(ep, hist[tk], "b-o", ms=3, label="Train")
        ax.plot(ep, hist[vk], "r-o", ms=3, label="Val")
        ax.set_title(lbl, fontweight="bold"); ax.set_xlabel("Epoch")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def plot_fold_summary(fold_results, path):
    folds = [f"Fold {r['fold']}" for r in fold_results]
    f1s   = [r["metrics"]["macro_f1"] for r in fold_results]
    accs  = [r["metrics"]["accuracy"] for r in fold_results]
    aucs  = [r["metrics"]["auc"]      for r in fold_results]

    mean_f1 = np.mean(f1s); std_f1 = np.std(f1s)
    x = np.arange(len(folds)); w = 0.26

    fig, ax = plt.subplots(figsize=(11, 5))
    b1 = ax.bar(x - w,   f1s,  w, label="Macro F1",  color="#3F51B5", alpha=0.88)
    b2 = ax.bar(x,       accs, w, label="Accuracy",  color="#00897B", alpha=0.88)
    b3 = ax.bar(x + w,   aucs, w, label="ROC-AUC",   color="#F4511E", alpha=0.88)
    ax.axhline(mean_f1, color="#3F51B5", ls="--", lw=1.5,
               label=f"Mean F1 = {mean_f1:.4f} +/- {std_f1:.4f}")
    ax.set_xticks(x); ax.set_xticklabels(folds)
    ax.set_ylim(0.80, 1.02); ax.grid(True, axis="y", alpha=0.3)
    ax.set_title("QuantumPhaseNet - 5-Fold CV (Patient-Level Split)", fontweight="bold")
    ax.legend(fontsize=9)
    for bars in [b1, b2, b3]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                    f"{bar.get_height():.4f}", ha="center", fontsize=7.5,
                    fontweight="bold", rotation=45)
    plt.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)


def plot_aggregate_cm(fold_results, path):
    all_labels = np.concatenate([r["metrics"]["labels"] for r in fold_results])
    all_preds  = np.concatenate([r["metrics"]["preds"]  for r in fold_results])
    plot_cm(all_labels, all_preds,
            "Aggregate Confusion Matrix - QuantumPhaseNet (5-Fold Patient-Level)", path)


# ---------------------------------------------------------------------------
# Excel report
# ---------------------------------------------------------------------------
_T = Side(style="thin", color="CCCCCC")

def _c(ws, r, c, v, bold=False, fill=None, fmt=None):
    cell = ws.cell(row=r, column=c, value=v)
    cell.font      = Font(bold=bold, size=10)
    cell.alignment = Alignment(horizontal="center", vertical="center")
    cell.border    = Border(left=_T, right=_T, top=_T, bottom=_T)
    if fill: cell.fill = PatternFill("solid", fgColor=fill)
    if fmt:  cell.number_format = fmt
    return cell


def save_excel(fold_results, path):
    wb = openpyxl.Workbook()

    ws = wb.active; ws.title = "Fold_Summary"
    hdrs = ["Fold", "Accuracy", "Macro F1", "Weighted F1",
            "ROC-AUC", "Precision", "Recall", "Time(min)"]
    for c, h in enumerate(hdrs, 1):
        cell = _c(ws, 1, c, h, bold=True, fill="1A237E")
        cell.font = Font(bold=True, color="FFFFFF", size=10)

    metrics_arr = {k: [] for k in
                   ["accuracy", "macro_f1", "weighted_f1", "auc", "macro_p", "macro_r"]}

    for ri, r in enumerate(fold_results, 2):
        m  = r["metrics"]
        bg = "E3F2FD" if r["fold"] % 2 == 0 else "FFFFFF"
        vals = [f"Fold {r['fold']}", m["accuracy"], m["macro_f1"], m["weighted_f1"],
                m["auc"], m["macro_p"], m["macro_r"], round(r["elapsed"] / 60, 2)]
        for ci, v in enumerate(vals, 1):
            fmt = "0.0000" if isinstance(v, float) and ci != 8 else None
            _c(ws, ri, ci, v, fill=bg, fmt=fmt)
        for k, col in zip(metrics_arr, range(2, 8)):
            metrics_arr[k].append(vals[col - 1])

    mean_row = len(fold_results) + 2
    std_row  = mean_row + 1
    for ci, key in enumerate(
            ["accuracy", "macro_f1", "weighted_f1", "auc", "macro_p", "macro_r"], 2):
        vals = metrics_arr[key]
        _c(ws, mean_row, ci, np.mean(vals), bold=True, fill="FFF9C4", fmt="0.0000")
        _c(ws, std_row,  ci, np.std(vals),  bold=True, fill="FFF9C4", fmt="0.0000")
    _c(ws, mean_row, 1, "Mean",   bold=True, fill="FFF9C4")
    _c(ws, std_row,  1, "Std",    bold=True, fill="FFF9C4")

    for ci, w in enumerate([10, 12, 12, 14, 12, 12, 12, 10], 1):
        ws.column_dimensions[get_column_letter(ci)].width = w
    ws.freeze_panes = "B2"

    ws2 = wb.create_sheet("PerClass")
    hdrs2 = ["Fold", "Class", "Precision", "Recall", "F1", "Support"]
    for c, h in enumerate(hdrs2, 1):
        cell = _c(ws2, 1, c, h, bold=True, fill="1A237E")
        cell.font = Font(bold=True, color="FFFFFF", size=10)
    cc = ["E8F5E9", "FFF9C4", "FFEBEE"]
    ri2 = 2
    for r in fold_results:
        for ci2, cn in enumerate(CLASS_NAMES):
            per = r["metrics"]["per_class"].get(cn, {"precision": 0, "recall": 0, "f1-score": 0, "support": 0})
            bg  = cc[ci2]
            _c(ws2, ri2, 1, f"Fold {r['fold']}", fill=bg)
            _c(ws2, ri2, 2, cn,                  fill=bg)
            _c(ws2, ri2, 3, per["precision"],    fill=bg, fmt="0.0000")
            _c(ws2, ri2, 4, per["recall"],       fill=bg, fmt="0.0000")
            _c(ws2, ri2, 5, per["f1-score"],     fill=bg, fmt="0.0000")
            _c(ws2, ri2, 6, int(per["support"]), fill=bg)
            ri2 += 1
        ri2 += 1
    for ci, w in enumerate([10, 30, 12, 12, 12, 10], 1):
        ws2.column_dimensions[get_column_letter(ci)].width = w

    ws3 = wb.create_sheet("Chart")
    bar_path = PLOTS_DIR / "fold_summary.png"
    if bar_path.exists():
        ws3.add_image(XLImage(str(bar_path)), "A1")

    wb.save(path)
    print(f"  Excel saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(SEED); np.random.seed(SEED)

    print("=" * 65)
    print("  QuantumPhaseNet - 5-Fold CV | Patient-Level Split | HYAMD")
    print(f"  Device  : {DEVICE}")
    if torch.cuda.is_available():
        print(f"  GPU     : {torch.cuda.get_device_name(0)}")
    print(f"  Split   : StratifiedGroupKFold (group = patient + laterality)")
    print(f"  Epochs  : {NUM_EPOCHS}  |  Patience: {PATIENCE}")
    print(f"  LLRD    : {LLRD_FACTOR}  |  Base LR: {BASE_LR}")
    print("=" * 65)

    dummy_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor()
    ])
    full_ds = ImageFolder(str(DATA_DIR), dummy_tf)
    targets = np.array(full_ds.targets)

    groups          = build_groups(full_ds)
    unique_patients = np.unique(groups)
    print(f"\n[Data] {len(full_ds)} images  |  {len(unique_patients)} patient groups")
    print(f"       Classes: {full_ds.classes}")

    print(f"\n  Class distribution:")
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_mask = targets == cls_idx
        print(f"    {cls_name:<35}: {cls_mask.sum():>5} images  |  "
              f"{len(np.unique(groups[cls_mask])):>4} patients")

    sgkf  = StratifiedGroupKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    folds = list(sgkf.split(np.zeros(len(targets)), targets, groups=groups))

    fold_results = []
    t_total = time.time()

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        fold_num = fold_idx + 1
        print(f"\n{'=' * 65}")
        print(f"  FOLD {fold_num}/{K_FOLDS}")
        print(f"{'=' * 65}")
        try:
            res = run_fold(fold_idx, train_idx, val_idx, full_ds, groups)
            fold_results.append(res)
            plot_cm(res["metrics"]["labels"], res["metrics"]["preds"],
                    f"Confusion Matrix - Fold {fold_num} (Patient-Level)",
                    PLOTS_DIR / f"cm_fold{fold_num}.png")
            plot_curves(res["history"],
                        f"QuantumPhaseNet - Fold {fold_num}",
                        PLOTS_DIR / f"curves_fold{fold_num}.png")
        except Exception as e:
            print(f"  ERROR (Fold {fold_num}): {e}"); traceback.print_exc()

    if not fold_results:
        print("No folds completed."); return

    total_time = (time.time() - t_total) / 60

    plot_fold_summary(fold_results, PLOTS_DIR / "fold_summary.png")
    plot_aggregate_cm(fold_results, PLOTS_DIR / "cm_aggregate.png")
    save_excel(fold_results, OUT_DIR / "results.xlsx")

    f1s  = [r["metrics"]["macro_f1"] for r in fold_results]
    accs = [r["metrics"]["accuracy"] for r in fold_results]
    aucs = [r["metrics"]["auc"]      for r in fold_results]

    print("\n" + "=" * 65)
    print("  QuantumPhaseNet - Results Summary")
    print("=" * 65)
    print(f"  {'Fold':<8} {'Accuracy':>10} {'Macro F1':>10} {'AUC':>8} {'Time':>8}")
    print(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*8} {'-'*8}")
    for r in fold_results:
        m = r["metrics"]
        print(f"  Fold {r['fold']:<3}  {m['accuracy']:>10.4f}  "
              f"{m['macro_f1']:>10.4f}  {m['auc']:>8.4f}  "
              f"{r['elapsed']/60:>6.1f}m")
    print(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*8}")
    print(f"  {'Mean':<8}  {np.mean(accs):>10.4f}  {np.mean(f1s):>10.4f}  "
          f"{np.nanmean(aucs):>8.4f}")
    print(f"  {'Std':<8}  {np.std(accs):>10.4f}  {np.std(f1s):>10.4f}  "
          f"{np.nanstd(aucs):>8.4f}")
    print(f"\n  Total time : {total_time:.1f} min")
    print(f"  Output     : {OUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
