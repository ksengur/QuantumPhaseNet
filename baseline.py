"""
ConvNeXt-Small Baseline ??? 5-Fold CV | Patient-Level Split | HYAMD
==================================================================
Standard ConvNeXt-Small without any QuantumPhaseNet-specific enhancements:
  - No CLAHE pre-processing
  - No layer-wise LR decay (single LR group)
  - No linear warmup (CosineAnnealingWarmRestarts, per-batch step)
  - No Quantum Phase Attention blocks
  - No mixed-precision training

Hyperparameters follow the original multi-model comparison:
  LR=3e-4 | WD=1e-3 | LabelSmooth=0.1 | Dropout=0.4 | Patience=8
  WeightedRandomSampler + CrossEntropyLoss(weight=cls_w)
  CosineAnnealingWarmRestarts(T_0=10, T_mult=2, eta_min=1e-6)

Patient-level split via StratifiedGroupKFold (group = patient_id from CSV).

Requirements:
  pip install torch torchvision scikit-learn pandas openpyxl
              matplotlib seaborn pillow numpy
"""

import os, time, warnings, traceback, re
from pathlib import Path
from copy import deepcopy
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
from torchvision import models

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

SEED        = 42
NUM_CLASSES = 3
NUM_EPOCHS  = 40
BATCH_SIZE  = 32
LR          = 3e-4
WEIGHT_DECAY= 1e-3
LABEL_SMOOTH= 0.1
DROPOUT_P   = 0.4
PATIENCE    = 8
NUM_WORKERS = 4
K_FOLDS     = 5

CLASS_NAMES = ["Control", "Early AMD", "Intermediate-Advanced AMD"]

BASE_DIR    = Path(__file__).parent
DATASET_DIR = BASE_DIR / (
    "hyamd-high-resolution-fundus-image-dataset-for-age-related-"
    "macular-degeneration-amd-diagnosis-1.0.0"
)
IMG_DIR     = DATASET_DIR / "Images"
LABELS_CSV  = DATASET_DIR / "labels" / "labels.csv"
OUT_DIR     = BASE_DIR / "baseline_results"
CKPT_DIR    = OUT_DIR / "checkpoints"
PLOTS_DIR   = OUT_DIR / "plots"

for d in [OUT_DIR, CKPT_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_PAT_SIDE_MAX: dict = {}


def set_seed(seed: int = SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_pat_side_max(df: pd.DataFrame) -> dict:
    mapping: dict = {}
    for iid in df["image_id"]:
        m = re.match(r"^(\d+_[A-Z])_(\d+)$", iid)
        if m:
            base, num = m.group(1), int(m.group(2))
            if mapping.get(base, 0) < num:
                mapping[base] = num
    return mapping


def find_image(image_id: str) -> Optional[Path]:
    for suffix in [".png", "_.png"]:
        p = IMG_DIR / (image_id + suffix)
        if p.exists():
            return p
    m = re.match(r"^(\d+_[A-Z])_(\d+)$", image_id)
    if m:
        base, num = m.group(1), int(m.group(2))
        if _PAT_SIDE_MAX.get(base) == num:
            p = IMG_DIR / (base + ".png")
            if p.exists():
                return p
    return None


class HYAMDDataset(Dataset):
    def __init__(self, records: pd.DataFrame, transform=None):
        self.records   = records.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        row      = self.records.iloc[idx]
        img_path = find_image(row["image_id"])
        if img_path is None:
            img = Image.new("RGB", (224, 224), color=(128, 128, 128))
        else:
            img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["AMD"])


def get_transforms(is_train: bool):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    img_size = 224
    if is_train:
        return T.Compose([
            T.Resize((img_size + 48, img_size + 48)),
            T.RandomCrop(img_size),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05),
            T.RandomGrayscale(p=0.05),
            T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            T.ToTensor(),
            T.Normalize(mean, std),
            T.RandomErasing(p=0.2, scale=(0.02, 0.1)),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


def make_loaders(train_df: pd.DataFrame, val_df: pd.DataFrame):
    train_ds = HYAMDDataset(train_df, get_transforms(True))
    val_ds   = HYAMDDataset(val_df,   get_transforms(False))

    labels  = train_df["AMD"].values
    counts  = np.bincount(labels, minlength=NUM_CLASSES)
    weights = 1.0 / np.maximum(counts, 1)
    sample_w = torch.tensor([weights[l] for l in labels], dtype=torch.float)
    sampler  = WeightedRandomSampler(sample_w, len(sample_w), replacement=True)

    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                          num_workers=NUM_WORKERS, pin_memory=True)
    val_ld   = DataLoader(val_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)

    cls_w = torch.tensor(
        [counts.sum() / (NUM_CLASSES * max(c, 1)) for c in counts], dtype=torch.float
    ).to(DEVICE)

    return train_ld, val_ld, cls_w


def build_model() -> nn.Module:
    """Standard ConvNeXt-Small with a dropout layer in the classification head."""
    m = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)
    in_features = m.classifier[2].in_features
    m.classifier[2] = nn.Sequential(
        nn.Dropout(DROPOUT_P),
        nn.Linear(in_features, NUM_CLASSES)
    )
    return m


def train_one_epoch(model, loader, optimizer, criterion, scheduler, epoch: int):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    n_batches = len(loader)
    for batch_idx, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step(epoch + batch_idx / n_batches)
        total_loss += loss.item() * labels.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
        total      += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, all_preds, all_labels, all_probs = 0.0, [], [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        out   = model(imgs)
        loss  = criterion(out, labels)
        probs = torch.softmax(out, dim=1)
        total_loss += loss.item() * labels.size(0)
        all_preds.extend(out.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    y, p, pr = np.array(all_labels), np.array(all_preds), np.array(all_probs)
    n = max(len(y), 1)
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
    return {"loss": total_loss / n, "accuracy": acc, "macro_f1": mf1,
            "weighted_f1": wf1, "macro_p": mpr, "macro_r": mrc,
            "auc": auc, "per_class": per, "preds": p, "labels": y}


def verify_no_leakage(train_df: pd.DataFrame, val_df: pd.DataFrame):
    train_pats = set(train_df["patient_id"].unique())
    val_pats   = set(val_df["patient_id"].unique())
    overlap    = train_pats & val_pats
    if overlap:
        print(f"  [WARNING] {len(overlap)} shared patients detected!")
    else:
        print(f"  [OK] Leakage check: "
              f"train={len(train_pats)}, val={len(val_pats)}, shared=0")


def run_fold(fold_idx: int, train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    fold_num = fold_idx + 1

    verify_no_leakage(train_df, val_df)

    tr_cls = np.bincount(train_df["AMD"].values, minlength=NUM_CLASSES)
    vl_cls = np.bincount(val_df["AMD"].values,   minlength=NUM_CLASSES)
    print(f"  Train: {len(train_df)} images | classes: {tr_cls.tolist()} "
          f"| {train_df['patient_id'].nunique()} patients")
    print(f"  Val  : {len(val_df)}   images | classes: {vl_cls.tolist()} "
          f"| {val_df['patient_id'].nunique()} patients")

    train_ld, val_ld, cls_w = make_loaders(train_df, val_df)

    model     = build_model().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=LABEL_SMOOTH)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )

    best_f1, best_w, patience_cnt = -1.0, None, 0
    hist = {k: [] for k in ("tr_loss", "tr_acc", "val_loss", "val_acc", "val_f1")}
    t0   = time.time()

    for ep in range(1, NUM_EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_ld, optimizer, criterion, scheduler, epoch=ep - 1)
        val_m = evaluate(model, val_ld, criterion)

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
            flag         = " ???"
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
    final   = evaluate(model, val_ld, criterion)
    print(f"  Fold {fold_num}: F1={final['macro_f1']:.4f}  "
          f"acc={final['accuracy']:.4f}  auc={final['auc']:.4f}  "
          f"({elapsed/60:.1f} dk)")
    return {"fold": fold_num, "metrics": final, "history": hist, "elapsed": elapsed}


def plot_cm(labels, preds, title, path):
    cm  = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    pct = cm.astype(float) / np.maximum(cm.sum(1, keepdims=True), 1) * 100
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


def plot_fold_comparison(fold_results, path):
    folds = [f"Fold {r['fold']}" for r in fold_results]
    f1s   = [r["metrics"]["macro_f1"] for r in fold_results]
    accs  = [r["metrics"]["accuracy"] for r in fold_results]
    aucs  = [r["metrics"]["auc"]      for r in fold_results]

    mean_f1 = np.mean(f1s); std_f1 = np.std(f1s)
    x = np.arange(len(folds)); w = 0.26

    fig, ax = plt.subplots(figsize=(11, 5))
    b1 = ax.bar(x - w,   f1s,  w, label="Macro F1", color="#FF7043", alpha=0.88)
    b2 = ax.bar(x,       accs, w, label="Accuracy", color="#00897B", alpha=0.88)
    b3 = ax.bar(x + w,   aucs, w, label="ROC-AUC",  color="#8D6E63", alpha=0.88)
    ax.axhline(mean_f1, color="#FF7043", ls="--", lw=1.5,
               label=f"Mean F1 = {mean_f1:.4f} +/- {std_f1:.4f}")
    ax.set_xticks(x); ax.set_xticklabels(folds)
    ax.set_ylim(0.60, 1.02); ax.grid(True, axis="y", alpha=0.3)
    ax.set_title("ConvNeXt-Small Baseline  ???  5-Fold CV (Patient-Level Split)",
                 fontweight="bold")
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
            "Aggregate Confusion Matrix  ???  ConvNeXt-Small Baseline (Patient-Level)",
            path)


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
        cell = _c(ws, 1, c, h, bold=True, fill="B71C1C")
        cell.font = Font(bold=True, color="FFFFFF", size=10)

    metrics_arr = {k: [] for k in
                   ["accuracy", "macro_f1", "weighted_f1", "auc", "macro_p", "macro_r"]}

    for ri, r in enumerate(fold_results, 2):
        m  = r["metrics"]
        bg = "FBE9E7" if r["fold"] % 2 == 0 else "FFFFFF"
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
    _c(ws, mean_row, 1, "Mean", bold=True, fill="FFF9C4")
    _c(ws, std_row,  1, "Std",  bold=True, fill="FFF9C4")

    for ci, w in enumerate([10, 12, 12, 14, 12, 12, 12, 10], 1):
        ws.column_dimensions[get_column_letter(ci)].width = w
    ws.freeze_panes = "B2"

    ws2 = wb.create_sheet("PerClass")
    hdrs2 = ["Fold", "Class", "Precision", "Recall", "F1", "Support"]
    for c, h in enumerate(hdrs2, 1):
        cell = _c(ws2, 1, c, h, bold=True, fill="B71C1C")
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
    for ci, w in enumerate([10, 22, 12, 12, 12, 10], 1):
        ws2.column_dimensions[get_column_letter(ci)].width = w

    ws3 = wb.create_sheet("Chart")
    bar_path = PLOTS_DIR / "fold_summary.png"
    if bar_path.exists():
        ws3.add_image(XLImage(str(bar_path)), "A1")

    wb.save(path)
    print(f"  Excel -> {path}")


def main():
    set_seed()

    print("=" * 65)
    print("  ConvNeXt-Small Baseline ??? 5-Fold CV | Patient-Level Split")
    print(f"  Device    : {DEVICE}")
    if torch.cuda.is_available():
        print(f"  GPU       : {torch.cuda.get_device_name(0)}")
    print(f"  Split     : StratifiedGroupKFold (group = patient_id from CSV)")
    print(f"  Model     : ConvNeXt-Small (no CLAHE / LLRD / Warmup / QPA / AMP)")
    print(f"  LR        : {LR}  |  WD: {WEIGHT_DECAY}")
    print(f"  Scheduler : CosineAnnealingWarmRestarts(T_0=10, T_mult=2)")
    print(f"  Loss      : CrossEntropy + class_weight + LabelSmooth={LABEL_SMOOTH}")
    print(f"  Epochs    : {NUM_EPOCHS}  |  Patience: {PATIENCE}")
    print("=" * 65)

    df = pd.read_csv(LABELS_CSV)
    global _PAT_SIDE_MAX
    _PAT_SIDE_MAX = build_pat_side_max(df)

    print("\n[1] Verifying image files...")
    df["img_path"] = df["image_id"].apply(find_image)
    missing = df["img_path"].isna().sum()
    if missing > 0:
        print(f"  {missing} images not found, skipping.")
    df = df[df["img_path"].notna()].drop(columns=["img_path"]).reset_index(drop=True)
    print(f"  Available images: {len(df)}")

    print(f"\n[2] Dataset summary:")
    print(f"  Total images   : {len(df)}")
    print(f"  Total patients : {df['patient_id'].nunique()}")
    for cls_idx, cn in enumerate(CLASS_NAMES):
        mask = df["AMD"] == cls_idx
        print(f"  {cn:<26}: {mask.sum():>5} goruntu  |  "
              f"{df[mask]['patient_id'].nunique():>4} hasta")

    groups  = df["patient_id"].values
    targets = df["AMD"].values

    sgkf  = StratifiedGroupKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    folds = list(sgkf.split(np.zeros(len(df)), targets, groups=groups))

    fold_results = []
    t_total = time.time()

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        fold_num = fold_idx + 1
        print(f"\n{'=' * 65}")
        print(f"  FOLD {fold_num}/{K_FOLDS}")
        print(f"{'=' * 65}")
        train_df = df.iloc[train_idx]
        val_df   = df.iloc[val_idx]
        try:
            res = run_fold(fold_idx, train_df, val_df)
            fold_results.append(res)
            plot_cm(res["metrics"]["labels"], res["metrics"]["preds"],
                    f"Confusion Matrix ??? Fold {fold_num} (Patient-Level Baseline)",
                    PLOTS_DIR / f"cm_fold{fold_num}.png")
            plot_curves(res["history"],
                        f"ConvNeXt-Small Baseline ??? Fold {fold_num}",
                        PLOTS_DIR / f"curves_fold{fold_num}.png")
        except Exception as e:
            print(f"  ERROR (Fold {fold_num}): {e}"); traceback.print_exc()

    if not fold_results:
        print("No folds completed."); return

    total_time = (time.time() - t_total) / 60

    plot_fold_comparison(fold_results, PLOTS_DIR / "fold_summary.png")
    plot_aggregate_cm(fold_results,    PLOTS_DIR / "cm_aggregate.png")
    save_excel(fold_results, OUT_DIR / "baseline_results.xlsx")

    f1s  = [r["metrics"]["macro_f1"] for r in fold_results]
    accs = [r["metrics"]["accuracy"] for r in fold_results]
    aucs = [r["metrics"]["auc"]      for r in fold_results]

    print("\n" + "=" * 65)
    print("  ConvNeXt-Small Baseline ??? Results Summary")
    print("=" * 65)
    print(f"  {'Fold':<8} {'Accuracy':>10} {'Macro F1':>10} {'AUC':>8} {'Time':>8}")
    print(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*8} {'-'*8}")
    for r in fold_results:
        m = r["metrics"]
        print(f"  Fold {r['fold']:<3}  {m['accuracy']:>10.4f}  "
              f"{m['macro_f1']:>10.4f}  {m['auc']:>8.4f}  "
              f"{r['elapsed']/60:>6.1f}m")
    print(f"  {'???'*8} {'???'*10} {'???'*10} {'???'*8}")
    print(f"  {'Mean':<8}  {np.mean(accs):>10.4f}  {np.mean(f1s):>10.4f}  "
          f"{np.nanmean(aucs):>8.4f}")
    print(f"  {'Std':<8}  {np.std(accs):>10.4f}  {np.std(f1s):>10.4f}  "
          f"{np.nanstd(aucs):>8.4f}")
    print(f"\n  Total time : {total_time:.1f} min")
    print(f"  Output     : {OUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()

