# -*- coding: utf-8 -*-
"""
backbone_switch_multilabel5.py

Based on backbone_switch_multilabel4.py.
New in v5:
- --setting auto-fills --train_csv / --val_csv / --test_csv when not provided
- --out_dir defaults to ./work_dir/{Backbone}_{Setting label}_{MMDDYYYY}
- --lr defaults to backbone-specific value when not provided
  rad-dino: 5e-5 | vit: 2e-4 | densenet121: 1e-4 | resnet50: 1e-4
"""

import os
import ast
import json
import time
import argparse
import random
from datetime import datetime
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms as T
from torchvision import models

from sklearn.metrics import roc_auc_score
from tqdm import tqdm

# --- CORE SETTINGS ---
LABELS_6 = ["Mass", "Nodule", "Pneumonia", "Edema", "Fibrosis", "No Finding"]
DISEASE_5 = ["Mass", "Nodule", "Pneumonia", "Edema", "Fibrosis"]

SETTINGS = {
    "1": "Original",
    "2": "Tight mask",
    "3": "Loose mask",
    "4": "Inverse tight mask",
    "5": "Inverse loose mask",
}

# --- SETTING → DEFAULT CSV PATHS ---
_BASE = "/path/to/MEDSAM/data"
SETTING_CSV_DEFAULTS = {
    "1": {
        "train": f"{_BASE}/NIH/NewDataset2025/New_Training2025.csv",
        "val":   f"{_BASE}/NIH/NewDataset2025/New_Validation2025.csv",
        "test":  f"{_BASE}/NIH/NewDataset2025/New_Test2025.csv",
    },
    "2": {
        "train": f"{_BASE}/NIH_maskedimg_15/NewMaskedDataset2025/New_masked_Training2025.csv",
        "val":   f"{_BASE}/NIH_maskedimg_15/NewMaskedDataset2025/New_masked_Validation2025.csv",
        "test":  f"{_BASE}/NIH_maskedimg_15/NewMaskedDataset2025/New_masked_Test2025.csv",
    },
    "3": {
        "train": f"{_BASE}/NIH_maskedimg/NewMaskedDataset2025/New_masked_Training2025.csv",
        "val":   f"{_BASE}/NIH_maskedimg/NewMaskedDataset2025/New_masked_Validation2025.csv",
        "test":  f"{_BASE}/NIH_maskedimg/NewMaskedDataset2025/New_masked_Test2025.csv",
    },
    "4": {
        "train": f"{_BASE}/NIH_Inv_maskedimg_15/New_Inv_masked_15_Training2025.csv",
        "val":   f"{_BASE}/NIH_Inv_maskedimg_15/New_Inv_masked_15_Validation2025.csv",
        "test":  f"{_BASE}/NIH_Inv_maskedimg_15/New_Inv_masked_15_Test2025.csv",
    },
    "5": {
        "train": f"{_BASE}/NIH_Inv_maskedimg/New_Inv_masked_Training2025.csv",
        "val":   f"{_BASE}/NIH_Inv_maskedimg/New_Inv_masked_Validation2025.csv",
        "test":  f"{_BASE}/NIH_Inv_maskedimg/New_Inv_masked_Test2025.csv",
    },
}

# --- BACKBONE DISPLAY NAMES AND DEFAULT LRs ---
BACKBONE_DISPLAY = {
    "densenet121": "DenseNet121",
    "resnet50":    "ResNet50",
    "vit":         "ViT",
    "rad-dino":    "RadDINO",
}

BACKBONE_DEFAULT_LR = {
    "densenet121": 1e-4,
    "resnet50":    1e-4,
    "vit":         2e-4,
    "rad-dino":    5e-5,
}

BACKBONE_DEFAULT_BATCH = {
    "densenet121": 16,
    "resnet50":    16,
    "vit":         16,
    "rad-dino":    8,
}


def log(msg: str) -> None:
    print(f"[INFO] {msg}", flush=True)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --- RAD-DINO WRAPPER ---
class RadDinoClassifier(nn.Module):
    def __init__(self, num_labels=5):
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError:
            raise ImportError("Please install transformers and timm: pip install transformers timm")

        log("Loading Rad-DINO (ViT-B/16) from Microsoft/HuggingFace...")
        self.encoder = AutoModel.from_pretrained("microsoft/rad-dino", trust_remote_code=True)
        hidden_size = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(hidden_size, num_labels)
        )

    def forward(self, x):
        outputs = self.encoder(pixel_values=x)
        return self.head(outputs.pooler_output)


# --- METRIC UTILITIES ---
def parse_vector_6(vec_str: str) -> np.ndarray:
    v = np.array(ast.literal_eval(str(vec_str)), dtype=np.float32)
    if v.shape[0] != 6:
        raise ValueError(f"Label_Vector_6 length must be 6, got {v.shape[0]} from {vec_str}")
    return v


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def compute_pos_weight(y: np.ndarray) -> torch.Tensor:
    eps = 1e-6
    y = (y > 0.5).astype(np.float32)
    pos = y.sum(axis=0)
    neg = y.shape[0] - pos
    w = (neg + eps) / (pos + eps)
    return torch.tensor(w, dtype=torch.float32)


def safe_auc_per_class(y_true: np.ndarray, y_prob: np.ndarray) -> List[float]:
    aucs = []
    for c in range(y_true.shape[1]):
        if len(np.unique(y_true[:, c])) < 2:
            aucs.append(float("nan"))
        else:
            aucs.append(float(roc_auc_score(y_true[:, c], y_prob[:, c])))
    return aucs


def _binary_prf1(y_true_1d: np.ndarray, y_pred_1d: np.ndarray) -> Tuple[float, float, float]:
    yt = np.asarray(y_true_1d).astype(np.int32).ravel()
    yp = np.asarray(y_pred_1d).astype(np.int32).ravel()
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _binary_specificity(y_true_1d: np.ndarray, y_pred_1d: np.ndarray) -> float:
    yt = np.asarray(y_true_1d).astype(np.int32).ravel()
    yp = np.asarray(y_pred_1d).astype(np.int32).ravel()
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def pick_thresholds_max_f1(y_true: np.ndarray, y_prob: np.ndarray, steps: int = 101) -> List[float]:
    y_true = (np.asarray(y_true) > 0.5).astype(np.int32)
    y_prob = np.asarray(y_prob).astype(np.float32)
    thresholds = np.linspace(0.0, 1.0, steps)
    best = []
    for c in range(y_true.shape[1]):
        yt, yp = y_true[:, c], y_prob[:, c]
        best_f1, best_t = -1.0, 0.5
        for t in thresholds:
            pred = (yp >= t).astype(np.int32)
            _, _, f1 = _binary_prf1(yt, pred)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        best.append(best_t)
    return best


def apply_thresholds(y_prob: np.ndarray, thresholds: List[float]) -> np.ndarray:
    th = np.array(thresholds, dtype=np.float32).reshape(1, -1)
    return (y_prob >= th).astype(np.int32)


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, List[float]]:
    y_true = (np.asarray(y_true) > 0.5).astype(np.int32)
    y_pred = (np.asarray(y_pred) > 0.5).astype(np.int32)
    P, R, F1, SPEC = [], [], [], []
    for c in range(y_true.shape[1]):
        p, r, f1 = _binary_prf1(y_true[:, c], y_pred[:, c])
        s = _binary_specificity(y_true[:, c], y_pred[:, c])
        P.append(float(p))
        R.append(float(r))
        F1.append(float(f1))
        SPEC.append(float(s))
    return {"precision": P, "recall": R, "f1": F1, "specificity": SPEC}


def micro_macro_prf(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = (np.asarray(y_true) > 0.5).astype(np.int32)
    y_pred = (np.asarray(y_pred) > 0.5).astype(np.int32)
    per = per_class_metrics(y_true, y_pred)
    macro_precision = float(np.mean(per["precision"]))
    macro_recall = float(np.mean(per["recall"]))
    macro_f1 = float(np.mean(per["f1"]))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    micro_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    micro_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    micro_f1 = (2 * micro_precision * micro_recall / (micro_precision + micro_recall)) if (micro_precision + micro_recall) > 0 else 0.0
    return {
        "micro_precision": micro_precision, "micro_recall": micro_recall, "micro_f1": micro_f1,
        "macro_precision": macro_precision, "macro_recall": macro_recall, "macro_f1": macro_f1,
    }


def derived_no_finding_metrics_option1(y_no_true: np.ndarray, y_prob_5: np.ndarray, y_pred_5: np.ndarray) -> Dict[str, float]:
    y_no_true = (np.asarray(y_no_true) > 0.5).astype(np.int32).ravel()
    pred_no = (np.sum(y_pred_5, axis=1) == 0).astype(np.int32)
    score_no = (1.0 - np.max(y_prob_5, axis=1)).astype(np.float32)
    auc_no = float("nan") if len(np.unique(y_no_true)) < 2 else float(roc_auc_score(y_no_true, score_no))
    p, r, f1 = _binary_prf1(y_no_true, pred_no)
    spec = _binary_specificity(y_no_true, pred_no)
    return {"auc": auc_no, "precision": p, "recall": r, "f1": f1, "specificity": spec}


# --- DATASET ---
class XRayDatasetFromCSV(Dataset):
    def __init__(self, csv_path: str, transform=None):
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path).copy()

        required = ["Image_Path", "Label_Vector_6"]
        for c in required:
            if c not in self.df.columns:
                raise ValueError(f"Missing column '{c}' in {csv_path}. Found: {list(self.df.columns)}")

        bad_mask = ~self.df["Image_Path"].astype(str).apply(os.path.exists)
        if int(bad_mask.sum()) > 0:
            examples = self.df.loc[bad_mask, "Image_Path"].head(10).tolist()
            raise FileNotFoundError(
                f"{int(bad_mask.sum())} Image_Path entries do not exist in {csv_path}. Examples: {examples}"
            )

        self.transform = transform
        self.vectors6 = self.df["Label_Vector_6"].astype(str).apply(parse_vector_6).values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        img_path = str(self.df.iloc[idx]["Image_Path"])
        img = Image.open(img_path).convert("RGB")
        v6 = self.vectors6[idx]
        y5, y_no = v6[:5].astype(np.float32), np.float32(v6[5])
        if self.transform:
            img = self.transform(img)
        return img, torch.from_numpy(y5), torch.tensor(y_no, dtype=torch.float32), img_path


# --- MODEL BUILDER ---
def build_model(backbone: str, num_labels: int = 5) -> nn.Module:
    b = backbone.lower().strip()
    if b == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        model.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.classifier.in_features, num_labels))
        return model
    elif b == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, num_labels))
        return model
    elif b == "vit":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        model.heads.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.heads.head.in_features, num_labels))
        return model
    elif b == "rad-dino":
        return RadDinoClassifier(num_labels)
    raise ValueError(f"Unsupported backbone: {backbone}")


# --- TRAIN & EVAL ENGINE ---
def train_one_epoch(model, loader, optimizer, criterion, device, epoch, print_every=50):
    model.train()
    total, n = 0.0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Train]", leave=False, ncols=110)
    for step, (x, y, _, _) in enumerate(pbar, start=1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
        if step == 1 or step % print_every == 0:
            pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{(total/max(n,1)):.4f}", lr=f"{optimizer.param_groups[0]['lr']:.1e}")
    return total / max(n, 1)


@torch.no_grad()
def eval_logits(model, loader, device, split_name="Val"):
    model.eval()
    all_logits, all_y, all_no, all_paths = [], [], [], []
    for x, y, y_no, paths in tqdm(loader, desc=f"[{split_name}]", leave=False, ncols=110):
        logits = model(x.to(device)).detach().cpu().numpy()
        all_logits.append(logits)
        all_y.append(y.numpy())
        all_no.append(y_no.numpy())
        all_paths.extend(list(paths))
    y_prob = sigmoid_np(np.vstack(all_logits))
    return (np.vstack(all_y) > 0.5).astype(np.int32), y_prob, (np.concatenate(all_no) > 0.5).astype(np.int32), all_paths


def save_test_preds_csv(out_dir, backbone, tag, paths, y_true_5, y_prob_5, y_true_no):
    fname = f"test_preds_{backbone}.csv" if not tag else f"test_preds_{backbone}_{tag}.csv"
    df = pd.DataFrame({"Image_Path": paths})
    for i, name in enumerate(DISEASE_5):
        df[f"y_true_{name.lower()}"] = y_true_5[:, i]
        df[f"y_score_{name.lower()}"] = y_prob_5[:, i]
    df["y_true_no_finding"] = y_true_no
    df["y_score_no_finding"] = 1.0 - np.max(y_prob_5, axis=1)
    df.to_csv(os.path.join(out_dir, fname), index=False)
    return fname


# --- REPORT ---
def format_command_line(args) -> str:
    """Reconstruct the Python command used to launch this run from parsed args."""
    script = os.path.basename(__file__)
    parts = [f"python {script}"]
    parts.append(f"  --backbone {args.backbone}")
    parts.append(f"  --setting {args.setting}")
    parts.append(f"  --train_csv {args.train_csv}")
    parts.append(f"  --val_csv {args.val_csv}")
    parts.append(f"  --test_csv {args.test_csv}")
    parts.append(f"  --out_dir {args.out_dir}")
    parts.append(f"  --epochs {args.epochs}")
    parts.append(f"  --batch_size {args.batch_size}")
    parts.append(f"  --lr {args.lr}")
    parts.append(f"  --seed {args.seed}")
    parts.append(f"  --num_workers {args.num_workers}")
    parts.append(f"  --patience {args.patience}")
    if args.timeout != 60:
        parts.append(f"  --timeout {args.timeout}")
    if args.resume:
        parts.append(f"  --resume {args.resume}")
    if args.save_last:
        parts.append(f"  --save_last")
    if args.persistent_workers:
        parts.append(f"  --persistent_workers")
    return " \\\n".join(parts)


def write_report(out_dir, backbone, setting_label, best_epoch, best_val_f1,
                 test_auc, test_per, test_agg, test_no, thresholds, total_seconds,
                 stopped_epoch=None, patience=None, args=None):
    W = 66
    sep = "=" * W

    def fmt_auc(v):
        return "NA  " if (v != v) else f"{v:.4f}"

    elapsed_h = int(total_seconds // 3600)
    elapsed_m = int((total_seconds % 3600) // 60)
    elapsed_s = int(total_seconds % 60)
    elapsed_str = f"{elapsed_h}h {elapsed_m:02d}m {elapsed_s:02d}s"

    macro_auc_vals = [v for v in test_auc if v == v]
    macro_auc = float(sum(macro_auc_vals) / len(macro_auc_vals)) if macro_auc_vals else float("nan")

    if stopped_epoch is not None:
        early_stop_str = f"Epoch {stopped_epoch} (patience={patience})"
    else:
        early_stop_str = "No (completed all epochs)"

    lines = [
        sep,
        f"  FINAL REPORT",
        f"  Backbone : {backbone}",
        f"  Setting  : {setting_label}",
        f"  Date     : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        sep,
        "",
        "  Run Info:",
        f"    Best epoch      : {best_epoch}  (val macro F1 = {best_val_f1:.4f})",
        f"    Best checkpoint : {os.path.join(out_dir, 'best_checkpoint.pth')}",
        f"    Early stopping  : {early_stop_str}",
        f"    Total runtime   : {elapsed_str}",
        "",
    ]

    if args is not None:
        cmd_str = format_command_line(args)
        lines += ["  Command:"]
        for cmd_line in cmd_str.splitlines():
            lines.append(f"    {cmd_line}")
        lines.append("")

    lines += [
        "  Per-Class Results (Test Set):",
        f"  {'Class':<16} {'AUC':>6}  {'Precision':>9}  {'Recall':>7}  {'F1':>7}  {'Threshold':>9}",
        "  " + "-" * (W - 2),
    ]

    for i, name in enumerate(DISEASE_5):
        lines.append(
            f"  {name:<16} {fmt_auc(test_auc[i]):>6}  "
            f"{test_per['precision'][i]:>9.4f}  "
            f"{test_per['recall'][i]:>7.4f}  "
            f"{test_per['f1'][i]:>7.4f}  "
            f"{thresholds[i]:>9.2f}"
        )

    auc_no_str = fmt_auc(test_no["auc"])
    lines += [
        f"  {'No Finding':<16} {auc_no_str:>6}  "
        f"{test_no['precision']:>9.4f}  "
        f"{test_no['recall']:>7.4f}  "
        f"{test_no['f1']:>7.4f}  "
        f"{'(derived)':>9}",
        "",
        "  Aggregate:",
        f"    Macro AUC : {macro_auc:.4f}",
        f"    Macro F1  : {test_agg['macro_f1']:.4f}",
        f"    Macro P   : {test_agg['macro_precision']:.4f}",
        f"    Macro R   : {test_agg['macro_recall']:.4f}",
        f"    Micro F1  : {test_agg['micro_f1']:.4f}",
        f"    Micro P   : {test_agg['micro_precision']:.4f}",
        f"    Micro R   : {test_agg['micro_recall']:.4f}",
        "",
        sep,
    ]

    report_str = "\n".join(lines)

    for line in lines:
        log(line)

    safe_setting = setting_label.replace(" ", "_")
    report_path = os.path.join(out_dir, f"report_{backbone}_{safe_setting}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_str + "\n")
    log(f"Report saved to: {report_path}")


# --- MAIN ---
def main():
    parser = argparse.ArgumentParser(
        description="Multi-label chest X-ray classifier with streamlined defaults per setting."
    )
    parser.add_argument("--backbone", type=str, default="densenet121",
                        choices=["densenet121", "resnet50", "vit", "rad-dino"])
    parser.add_argument("--setting", type=str, required=True, choices=["1", "2", "3", "4", "5"],
                        help="1=Original  2=Tight mask  3=Loose mask  4=Inverse tight mask  5=Inverse loose mask")

    # CSV paths: optional — auto-filled from --setting if not provided
    parser.add_argument("--train_csv", type=str, default=None,
                        help="Override training CSV (default: auto from --setting)")
    parser.add_argument("--val_csv",   type=str, default=None,
                        help="Override validation CSV (default: auto from --setting)")
    parser.add_argument("--test_csv",  type=str, default=None,
                        help="Override test CSV (default: auto from --setting)")

    # out_dir: optional — defaults to ./work_dir/{Backbone}_{Setting label}_{MMDDYYYY}
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Output directory (default: ./work_dir/{Backbone}_{Setting}_{MMDDYYYY})")

    # lr: optional — defaults to backbone-specific value
    parser.add_argument("--lr", type=float, default=None,
                        help="Learning rate (default: backbone-specific — rad-dino:5e-5, vit:2e-4, others:1e-4)")

    parser.add_argument("--epochs",     type=int,   default=30)
    parser.add_argument("--batch_size", type=int,   default=None,
                        help="Batch size (default: backbone-specific — densenet121/resnet50:64, vit/rad-dino:32)")
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--num_workers",type=int,   default=8)
    parser.add_argument("--run_date",   type=str,   default=None,
                        help="Date tag for out_dir (MMDDYYYY). Defaults to today. "
                             "Set once per batch so all combos share the same date.")
    parser.add_argument("--no_persistent_workers", action="store_false", dest="persistent_workers",
                        help="Disable persistent workers (default: enabled)")
    parser.set_defaults(persistent_workers=True)
    parser.add_argument("--timeout",    type=int,   default=60)
    parser.add_argument("--resume",     type=str,   default=None)
    parser.add_argument("--save_last",  action="store_true")
    parser.add_argument("--patience",   type=int,   default=5,
                        help="Early stopping patience. 0 = disabled.")
    args = parser.parse_args()

    # --- Fill in defaults that depend on --setting / --backbone ---
    csv_defaults = SETTING_CSV_DEFAULTS[args.setting]
    if args.train_csv is None:
        args.train_csv = csv_defaults["train"]
    if args.val_csv is None:
        args.val_csv = csv_defaults["val"]
    if args.test_csv is None:
        args.test_csv = csv_defaults["test"]

    if args.lr is None:
        args.lr = BACKBONE_DEFAULT_LR[args.backbone]

    if args.batch_size is None:
        args.batch_size = BACKBONE_DEFAULT_BATCH[args.backbone]

    args.setting_label = SETTINGS[args.setting]
    backbone_display = BACKBONE_DISPLAY[args.backbone]

    if args.out_dir is None:
        date_str = args.run_date if args.run_date else datetime.now().strftime("%m%d%Y")
        setting_slug = args.setting_label.replace(" ", "_")
        args.out_dir = f"./work_dir/{backbone_display}_{setting_slug}_{date_str}/seed{args.seed}"

    # --- Start ---
    run_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Starting V5 | Backbone: {args.backbone} | Device: {device}")
    log(f"Setting   : {args.setting} — {args.setting_label}")
    log(f"Train CSV : {args.train_csv}")
    log(f"Val CSV   : {args.val_csv}")
    log(f"Test CSV  : {args.test_csv}")
    log(f"Out dir   : {args.out_dir}")
    log(f"LR={args.lr:.1e}  Epochs={args.epochs}  Batch={args.batch_size}  Patience={args.patience}")

    # Padding for transformer backbones (after spatial aug to avoid border artifacts)
    resize_tf = [T.Resize((512, 512))]
    pad_tf = [T.Pad(padding=3, fill=0)] if args.backbone in ["vit", "rad-dino"] else []

    train_tf = T.Compose(
        resize_tf +
        [T.RandomHorizontalFlip(0.5), T.RandomRotation(7), T.ColorJitter(0.1, 0.1)] +
        pad_tf +
        [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )
    eval_tf = T.Compose(
        resize_tf + pad_tf +
        [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )

    log("Loading datasets...")
    train_ds = XRayDatasetFromCSV(args.train_csv, train_tf)
    val_ds   = XRayDatasetFromCSV(args.val_csv,   eval_tf)
    test_ds  = XRayDatasetFromCSV(args.test_csv,  eval_tf)
    log(f"Dataset sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.persistent_workers and args.num_workers > 0),
        timeout=args.timeout,
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    log("Sanity check: fetching 1 batch from train_loader...")
    x0, y0, no0, p0 = next(iter(train_loader))
    log(f"First batch OK: x={tuple(x0.shape)} y={tuple(y0.shape)} no={tuple(no0.shape)} paths={len(p0)}")

    log("Building model...")
    model = build_model(args.backbone, 5).to(device)

    log("Computing pos_weight from training labels...")
    y_train_all = np.stack([v[:5] for v in train_ds.vectors6])
    pos_weight = compute_pos_weight(y_train_all).to(device)
    log(f"pos_weight for {DISEASE_5}: {pos_weight.cpu().numpy().round(3).tolist()}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    start_epoch, best_val_macro_f1, best_thrs, history = 0, -1.0, [0.5] * 5, []
    epochs_no_improve, stopped_epoch = 0, None

    if args.resume and os.path.exists(args.resume):
        log(f"Resuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optim_state" in ckpt:
            optimizer.load_state_dict(ckpt["optim_state"])
        if "sched_state" in ckpt:
            scheduler.load_state_dict(ckpt["sched_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_macro_f1 = float(ckpt.get("best_val_macro_f1", -1.0))
        best_thrs = ckpt.get("best_thresholds", best_thrs)
        log(f"Resumed at epoch {start_epoch}. Best val macro F1 so far: {best_val_macro_f1:.4f}")

    log("Entering training loop...")
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        log(f"Epoch {epoch:03d}/{args.epochs-1:03d} started.")

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        log(f"Epoch {epoch:03d} train loss={train_loss:.4f}")

        yv_true, yv_prob, yv_no_true, _ = eval_logits(model, val_loader, device, split_name="Val")
        val_auc = safe_auc_per_class(yv_true, yv_prob)

        thrs = pick_thresholds_max_f1(yv_true, yv_prob)
        log(f"Chosen thresholds: {[round(t, 2) for t in thrs]}")

        yv_pred = apply_thresholds(yv_prob, thrs)
        per = per_class_metrics(yv_true, yv_pred)
        agg = micro_macro_prf(yv_true, yv_pred)
        val_no = derived_no_finding_metrics_option1(yv_no_true, yv_prob, yv_pred)

        scheduler.step(train_loss)
        lr_now = float(optimizer.param_groups[0]["lr"])

        record = {
            "epoch": int(epoch),
            "backbone": args.backbone,
            "setting": args.setting_label,
            "train_loss": float(train_loss),
            "val_auc_per_class": [float(x) if x == x else None for x in val_auc],
            "val_precision_per_class": per["precision"],
            "val_recall_per_class": per["recall"],
            "val_f1_per_class": per["f1"],
            "val_specificity_per_class": per["specificity"],
            "val_micro_precision": agg["micro_precision"],
            "val_micro_recall": agg["micro_recall"],
            "val_micro_f1": agg["micro_f1"],
            "val_macro_precision": agg["macro_precision"],
            "val_macro_recall": agg["macro_recall"],
            "val_macro_f1": agg["macro_f1"],
            "val_thresholds": thrs,
            "val_no_finding_opt1": val_no,
            "lr": lr_now,
        }
        history.append(record)

        log(f"Epoch {epoch:03d} | macroF1={agg['macro_f1']:.4f} microF1={agg['micro_f1']:.4f} LR={lr_now:.2e}")
        log("Validation per-class (P/R/F1/Spec/AUC/thr):")
        for i, name in enumerate(DISEASE_5):
            auc_i = record["val_auc_per_class"][i]
            auc_str = "NA" if auc_i is None else f"{auc_i:.4f}"
            log(f"  {name:10s} P={per['precision'][i]:.4f} R={per['recall'][i]:.4f} "
                f"F1={per['f1'][i]:.4f} Spec={per['specificity'][i]:.4f} AUC={auc_str} thr={thrs[i]:.2f}")

        auc_no_str = "NA" if (val_no["auc"] != val_no["auc"]) else f"{val_no['auc']:.4f}"
        log(f"  No Finding | AUC={auc_no_str} | P={val_no['precision']:.4f} R={val_no['recall']:.4f} "
            f"F1={val_no['f1']:.4f} Spec={val_no['specificity']:.4f}")

        with open(os.path.join(args.out_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        ckpt_data = {
            "epoch": int(epoch),
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "sched_state": scheduler.state_dict(),
            "best_val_macro_f1": float(best_val_macro_f1),
            "best_thresholds": best_thrs,
            "classes_5": DISEASE_5,
            "backbone": args.backbone,
            "setting": args.setting_label,
            "seed": int(args.seed),
            "args": vars(args),
        }

        if args.save_last:
            torch.save(ckpt_data, os.path.join(args.out_dir, "last_checkpoint.pth"))

        if agg["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = agg["macro_f1"]
            best_thrs = thrs
            epochs_no_improve = 0
            ckpt_data["best_val_macro_f1"] = float(best_val_macro_f1)
            ckpt_data["best_thresholds"] = best_thrs
            torch.save(ckpt_data, os.path.join(args.out_dir, "best_checkpoint.pth"))
            log(f"Saved NEW best checkpoint (macroF1={best_val_macro_f1:.4f})")
        else:
            epochs_no_improve += 1
            log(f"No improvement for {epochs_no_improve}/{args.patience} epochs.")

        log(f"Epoch {epoch:03d} done in {time.time() - t0:.1f}s.")

        if args.patience > 0 and epochs_no_improve >= args.patience:
            stopped_epoch = epoch
            log(f"Early stopping triggered at epoch {epoch} (no improvement for {args.patience} epochs).")
            break

    log("Training complete. Loading best checkpoint and evaluating on TEST set...")
    best_path = os.path.join(args.out_dir, "best_checkpoint.pth")
    if not os.path.exists(best_path):
        raise FileNotFoundError(f"Best checkpoint not found: {best_path}")

    ckpt = torch.load(best_path, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    thresholds = ckpt["best_thresholds"]
    log(f"Using best thresholds: {[round(t, 2) for t in thresholds]}")

    yt_true, yt_prob, yt_no_true, yt_paths = eval_logits(model, test_loader, device, split_name="Test")
    yt_pred = apply_thresholds(yt_prob, thresholds)

    pred_csv = save_test_preds_csv(args.out_dir, args.backbone, args.setting_label.replace(" ", "_"),
                                   yt_paths, yt_true, yt_prob, yt_no_true)
    log(f"Saved TEST predictions for ROC/PR curves to: {pred_csv}")

    test_auc = safe_auc_per_class(yt_true, yt_prob)
    test_per = per_class_metrics(yt_true, yt_pred)
    test_agg = micro_macro_prf(yt_true, yt_pred)
    test_no  = derived_no_finding_metrics_option1(yt_no_true, yt_prob, yt_pred)

    best_epoch = max(history, key=lambda x: x["val_macro_f1"])["epoch"] if history else 0

    write_report(
        out_dir=args.out_dir,
        backbone=args.backbone,
        setting_label=args.setting_label,
        best_epoch=best_epoch,
        best_val_f1=best_val_macro_f1,
        test_auc=test_auc,
        test_per=test_per,
        test_agg=test_agg,
        test_no=test_no,
        thresholds=thresholds,
        total_seconds=time.time() - run_start,
        stopped_epoch=stopped_epoch,
        patience=args.patience,
        args=args,
    )


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
