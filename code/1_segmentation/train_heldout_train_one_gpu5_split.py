# -*- coding: utf-8 -*-
"""
Created on Sun Dec 21 13:24:24 2025

@author: (removed) Final Segmentation Fine-Tuning Code
"""

# -*- coding: utf-8 -*-
"""
MedSAM fine-tuning with 70/15/15 train/val/test split (BMP images)
- Recursively collects image-mask pairs from subfolders (Covid/Non_Covid/Non_Covid_pneumonia)
- Pairs images and masks by ID:
    Image: CXR_Images_<id>.bmp
    Mask : CXR_Mask_<id>.bmp
- Trains ONLY on train split, validates on val split, reports test split each epoch
- Reports Dice loss, BCE loss, and Average=(Dice+BCE)/2 for train/val/test per epoch
- Early stopping by validation AVG loss
- Saves best model (by val AVG) and uses it for final test evaluation

Defaults:
  data_root      = D:\MedSAM\data\Mask Training\Data Chest X-Ray RSUA (Validated)
  sam_checkpoint = D:\MedSAM\work_dir\SAM\sam_vit_b_01ec64.pth
  task_name      = MedSAM-Training
  work_dir       = ./work_dir
"""

import os
import glob
import random
import argparse
import shutil
from datetime import datetime
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage import transform
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

import monai
from segment_anything import sam_model_registry

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.load.*weights_only.*")


# -------------------------
# Reproducibility
# -------------------------
def seed_everything(seed: int = 2025):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -------------------------
# Dataset: recursively collect pairs
# -------------------------
class BMPDatasetRecursive(Dataset):
    """
    Expected structure under data_root:
      data_root/Covid/images/*.bmp
      data_root/Covid/masks/*.bmp
      data_root/Non_Covid/images/*.bmp
      data_root/Non_Covid/masks/*.bmp
      data_root/Non_Covid_pneumonia/images/*.bmp
      data_root/Non_Covid_pneumonia/masks/*.bmp

    Pairing rule:
      Image: CXR_Images_<id>.bmp
      Mask : CXR_Mask_<id>.bmp
    """

    def __init__(self, data_root: str, bbox_shift: int = 20, verbose: bool = True):
        self.data_root = data_root
        self.bbox_shift = bbox_shift
        self.verbose = verbose

        if not os.path.isdir(self.data_root):
            raise FileNotFoundError(f"data_root not found: {self.data_root}")

        self.img_mask_pairs = self._collect_pairs()

        if len(self.img_mask_pairs) == 0:
            raise RuntimeError(
                "No image-mask pairs found. Please verify folder structure and naming.\n"
                f"data_root = {self.data_root}"
            )

        if self.verbose:
            print(f"Total image-mask pairs found: {len(self.img_mask_pairs)}")

    @staticmethod
    def _extract_trailing_id(stem: str) -> str:
        # e.g., 'CXR_Images_123' -> '123'
        parts = stem.split("_")
        return parts[-1] if len(parts) >= 2 else ""

    def _collect_pairs(self) -> List[Tuple[str, str]]:
        pairs: List[Tuple[str, str]] = []

        # Find all "images" folders recursively, then map each to sibling "masks"
        image_folders = sorted(glob.glob(os.path.join(self.data_root, "**", "images"), recursive=True))

        if self.verbose:
            print("Image folders found:")
            for f in image_folders:
                print(" ", f)

        for img_dir in image_folders:
            parent_dir = os.path.dirname(img_dir)
            mask_dir = os.path.join(parent_dir, "masks")
            if not os.path.isdir(mask_dir):
                if self.verbose:
                    print(f"WARNING: masks folder not found for images folder: {img_dir}")
                continue

            img_files = sorted(glob.glob(os.path.join(img_dir, "*.bmp")))
            if len(img_files) == 0:
                continue

            # Build a fast lookup for masks in this mask_dir
            mask_files = sorted(glob.glob(os.path.join(mask_dir, "*.bmp")))
            mask_set = set(os.path.basename(p) for p in mask_files)

            for img_path in img_files:
                img_base = os.path.basename(img_path)
                stem, _ = os.path.splitext(img_base)  # e.g., CXR_Images_1
                img_id = self._extract_trailing_id(stem)

                expected_mask = f"CXR_Mask_{img_id}.bmp"
                if expected_mask in mask_set:
                    mask_path = os.path.join(mask_dir, expected_mask)
                    pairs.append((img_path, mask_path))
                else:
                    raise FileNotFoundError(
                        "No matching mask found for image:\n"
                        f"  image: {img_path}\n"
                        f"  expected mask: {os.path.join(mask_dir, expected_mask)}\n"
                        f"  mask_dir: {mask_dir}"
                    )

        return pairs

    def __len__(self):
        return len(self.img_mask_pairs)

    def __getitem__(self, index: int):
        img_path, mask_path = self.img_mask_pairs[index]

        img = np.array(Image.open(img_path))   # grayscale (H,W) expected
        mask = np.array(Image.open(mask_path)) # (H,W)

        # Resize to 1024x1024 to match SAM expected scale
        img = transform.resize(img, (1024, 1024), preserve_range=True).astype(np.float32)
        mask = transform.resize(mask, (1024, 1024), preserve_range=True, order=0).astype(np.uint8)

        # Make 3-channel image
        img = np.stack([img] * 3, axis=-1)  # (1024,1024,3)
        img = img / 255.0
        img = np.transpose(img, (2, 0, 1))  # (3,1024,1024)

        # Binary mask
        mask = (mask > 0).astype(np.uint8)

        # Bounding box from mask
        y_idx, x_idx = np.where(mask > 0)
        H, W = mask.shape
        if len(y_idx) == 0 or len(x_idx) == 0:
            x_min, y_min, x_max, y_max = 0, 0, W, H
        else:
            x_min, x_max = int(np.min(x_idx)), int(np.max(x_idx))
            y_min, y_max = int(np.min(y_idx)), int(np.max(y_idx))

        # Random bbox perturbation
        x_min = max(0, x_min - random.randint(0, self.bbox_shift))
        x_max = min(W, x_max + random.randint(0, self.bbox_shift))
        y_min = max(0, y_min - random.randint(0, self.bbox_shift))
        y_max = min(H, y_max + random.randint(0, self.bbox_shift))

        bbox = np.array([x_min, y_min, x_max, y_max], dtype=np.float32)

        img_t = torch.tensor(img, dtype=torch.float32)
        mask_t = torch.tensor(mask[None, :, :], dtype=torch.long)  # (1,H,W)
        bbox_t = torch.tensor(bbox, dtype=torch.float32)

        return img_t, mask_t, bbox_t, os.path.basename(img_path)


# -------------------------
# Model wrapper: MedSAM
# -------------------------
class MedSAM(nn.Module):
    def __init__(self, image_encoder, mask_decoder, prompt_encoder):
        super().__init__()
        self.image_encoder = image_encoder
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder

        # freeze prompt encoder
        for p in self.prompt_encoder.parameters():
            p.requires_grad = False

    def forward(self, image, box_np):
        """
        image: (B,3,1024,1024)
        box_np: numpy array (B,4) or (B,1,4)
        """
        image_embedding = self.image_encoder(image)  # (B,256,64,64)

        with torch.no_grad():
            box_t = torch.as_tensor(box_np, dtype=torch.float32, device=image.device)
            if len(box_t.shape) == 2:
                box_t = box_t[:, None, :]  # (B,1,4)

            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=box_t,
                masks=None,
            )

        low_res_masks, _ = self.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )

        # upsample to original image size
        masks = F.interpolate(
            low_res_masks,
            size=(image.shape[2], image.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        return masks


# -------------------------
# Loss helpers
# -------------------------
@torch.no_grad()
def eval_loop(model, loader, device, dice_loss_fn, bce_loss_fn, desc: str):
    model.eval()
    dice_sum = 0.0
    bce_sum = 0.0
    n_batches = 0

    for image, gt2d, boxes, _ in tqdm(loader, desc=desc, leave=False):
        image = image.to(device, non_blocking=True)
        gt2d = gt2d.to(device, non_blocking=True)
        boxes_np = boxes.detach().cpu().numpy()

        pred = model(image, boxes_np)

        dice = dice_loss_fn(pred, gt2d)
        bce = bce_loss_fn(pred, gt2d.float())

        dice_sum += float(dice.item())
        bce_sum += float(bce.item())
        n_batches += 1

    dice_avg = dice_sum / max(n_batches, 1)
    bce_avg = bce_sum / max(n_batches, 1)
    avg = 0.5 * (dice_avg + bce_avg)
    return dice_avg, bce_avg, avg


def train_one_epoch(model, loader, device, optimizer, dice_loss_fn, bce_loss_fn, use_amp=False, scaler=None):
    model.train()
    dice_sum = 0.0
    bce_sum = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for image, gt2d, boxes, _ in pbar:
        image = image.to(device, non_blocking=True)
        gt2d = gt2d.to(device, non_blocking=True)
        boxes_np = boxes.detach().cpu().numpy()

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            if scaler is None:
                raise RuntimeError("use_amp=True but scaler is None")

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                pred = model(image, boxes_np)
                dice = dice_loss_fn(pred, gt2d)
                bce = bce_loss_fn(pred, gt2d.float())
                avg = 0.5 * (dice + bce)

            scaler.scale(avg).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(image, boxes_np)
            dice = dice_loss_fn(pred, gt2d)
            bce = bce_loss_fn(pred, gt2d.float())
            avg = 0.5 * (dice + bce)

            avg.backward()
            optimizer.step()

        dice_sum += float(dice.item())
        bce_sum += float(bce.item())
        n_batches += 1

        # live batch display (optional)
        dice_now = dice_sum / max(n_batches, 1)
        bce_now = bce_sum / max(n_batches, 1)
        avg_now = 0.5 * (dice_now + bce_now)
        pbar.set_postfix({"avg": f"{avg_now:.4f}", "dice": f"{dice_now:.4f}", "bce": f"{bce_now:.4f}"})

    dice_avg = dice_sum / max(n_batches, 1)
    bce_avg = bce_sum / max(n_batches, 1)
    avg_loss = 0.5 * (dice_avg + bce_avg)
    return dice_avg, bce_avg, avg_loss


# -------------------------
# Split helper
# -------------------------
def split_indices(n: int, train_ratio: float, val_ratio: float, seed: int):
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1.0:
        raise ValueError("Need train_ratio>0, val_ratio>0, and train_ratio+val_ratio<1.0")

    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)

    n_train = int(round(train_ratio * n))
    n_val = int(round(val_ratio * n))
    # ensure no overflow from rounding
    n_train = min(n_train, n)
    n_val = min(n_val, n - n_train)
    n_test = n - n_train - n_val

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    assert len(train_idx) + len(val_idx) + len(test_idx) == n
    assert len(test_idx) == n_test
    return train_idx, val_idx, test_idx


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str,
                        default=r"D:\MedSAM\data\Mask Training\Data Chest X-Ray RSUA (Validated)")
    parser.add_argument("--sam_checkpoint", type=str,
                        default=r"D:\MedSAM\work_dir\SAM\sam_vit_b_01ec64.pth")
    parser.add_argument("--model_type", type=str, default="vit_b")
    parser.add_argument("--task_name", type=str, default="MedSAM-Training")
    parser.add_argument("--work_dir", type=str, default="./work_dir")

    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--bbox_shift", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--use_amp", action="store_true", default=False)

    # Split ratios
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)

    # Early stopping
    parser.add_argument("--early_stop_patience", type=int, default=10,
                        help="Stop if val AVG does not improve for this many epochs")
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0,
                        help="Minimum improvement in val AVG to be considered 'better'")

    parser.add_argument("--save_plot", action="store_true", default=True)
    args = parser.parse_args()

    seed_everything(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"SAM checkpoint: {args.sam_checkpoint}")
    print(f"Dataset root: {args.data_root}")

    # Output folder: ./work_dir/MedSAM-Training/<run_id>/
    run_id = datetime.now().strftime("%Y%m%d-%H%M")
    run_dir = os.path.join(args.work_dir, args.task_name, run_id)
    os.makedirs(run_dir, exist_ok=True)

    # Save a copy of this script into run dir
    try:
        shutil.copyfile(__file__, os.path.join(run_dir, f"{run_id}_{os.path.basename(__file__)}"))
    except Exception:
        pass

    # Dataset
    dataset = BMPDatasetRecursive(args.data_root, bbox_shift=args.bbox_shift, verbose=True)
    n_total = len(dataset)

    train_idx, val_idx, test_idx = split_indices(
        n=n_total,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed
    )

    print(f"Total samples: {n_total}")
    print(f"Train samples (70%): {len(train_idx)}")
    print(f"Val   samples (15%): {len(val_idx)}")
    print(f"Test  samples (15%): {len(test_idx)}")

    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)
    test_set = Subset(dataset, test_idx)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Build SAM -> MedSAM
    sam_model = sam_model_registry[args.model_type](checkpoint=args.sam_checkpoint)
    model = MedSAM(
        image_encoder=sam_model.image_encoder,
        mask_decoder=sam_model.mask_decoder,
        prompt_encoder=sam_model.prompt_encoder,
    ).to(device)

    print("Total parameters:", sum(p.numel() for p in model.parameters()))
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    # Train only image encoder + mask decoder
    train_params = list(model.image_encoder.parameters()) + list(model.mask_decoder.parameters())
    optimizer = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=args.weight_decay)

    dice_loss_fn = monai.losses.DiceLoss(sigmoid=True, squared_pred=True, reduction="mean")
    bce_loss_fn = nn.BCEWithLogitsLoss(reduction="mean")

    scaler = torch.cuda.amp.GradScaler() if (args.use_amp and device.type == "cuda") else None

    history = {
        "train_dice": [], "train_bce": [], "train_avg": [],
        "val_dice": [], "val_bce": [], "val_avg": [],
        "test_dice": [], "test_bce": [], "test_avg": [],
    }

    best_val_avg = float("inf")
    best_path = os.path.join(run_dir, "medsam_model_best.pth")
    latest_path = os.path.join(run_dir, "medsam_model_latest.pth")

    # Early stopping state
    patience = args.early_stop_patience
    min_delta = args.early_stop_min_delta
    epochs_no_improve = 0
    best_epoch = -1

    for epoch in range(args.num_epochs):
        train_dice, train_bce, train_avg = train_one_epoch(
            model, train_loader, device, optimizer,
            dice_loss_fn, bce_loss_fn,
            use_amp=args.use_amp, scaler=scaler
        )

        val_dice, val_bce, val_avg = eval_loop(
            model, val_loader, device, dice_loss_fn, bce_loss_fn, desc="Val"
        )

        test_dice, test_bce, test_avg = eval_loop(
            model, test_loader, device, dice_loss_fn, bce_loss_fn, desc="Test"
        )

        history["train_dice"].append(train_dice)
        history["train_bce"].append(train_bce)
        history["train_avg"].append(train_avg)

        history["val_dice"].append(val_dice)
        history["val_bce"].append(val_bce)
        history["val_avg"].append(val_avg)

        history["test_dice"].append(test_dice)
        history["test_bce"].append(test_bce)
        history["test_avg"].append(test_avg)

        print(
            f"Epoch {epoch:03d} | "
            f"TRAIN Dice: {train_dice:.6f}  BCE: {train_bce:.6f}  AVG: {train_avg:.6f} | "
            f"VAL   Dice: {val_dice:.6f}  BCE: {val_bce:.6f}  AVG: {val_avg:.6f} | "
            f"TEST  Dice: {test_dice:.6f}  BCE: {test_bce:.6f}  AVG: {test_avg:.6f}"
        )

        # Save latest
        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch},
            latest_path
        )

        # Save best by VAL avg loss
        if val_avg < (best_val_avg - min_delta):
            best_val_avg = val_avg
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch},
                best_path
            )
            improved = True
        else:
            epochs_no_improve += 1
            improved = False

        if patience > 0 and epochs_no_improve >= patience:
            print(
                f"\nEarly stopping triggered at epoch {epoch:03d}. "
                f"Best VAL AVG={best_val_avg:.6f} at epoch {best_epoch:03d}."
            )
            break

        # Plot losses
        if args.save_plot:
            plt.figure()
            plt.plot(history["train_avg"], label="train_avg")
            plt.plot(history["val_avg"], label="val_avg")
            plt.plot(history["test_avg"], label="test_avg")
            plt.xlabel("Epoch")
            plt.ylabel("Average Loss (Dice+BCE)/2")
            plt.title("MedSAM Train/Val/Test Average Loss")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(run_dir, "loss_curve_avg.png"), dpi=200)
            plt.close()

    # -------------------------
    # Final testing using BEST model saved by validation
    # -------------------------
    print("\nLoading BEST model (by validation AVG) for final test evaluation:")
    print(best_path)

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])

    final_train_dice, final_train_bce, final_train_avg = eval_loop(
        model, train_loader, device, dice_loss_fn, bce_loss_fn, desc="Final-Train"
    )
    final_val_dice, final_val_bce, final_val_avg = eval_loop(
        model, val_loader, device, dice_loss_fn, bce_loss_fn, desc="Final-Val"
    )
    final_test_dice, final_test_bce, final_test_avg = eval_loop(
        model, test_loader, device, dice_loss_fn, bce_loss_fn, desc="Final-Test"
    )

    print("\nFINAL (using best saved model):")
    print(f"TRAIN Dice: {final_train_dice:.6f}  BCE: {final_train_bce:.6f}  AVG: {final_train_avg:.6f}")
    print(f"VAL   Dice: {final_val_dice:.6f}  BCE: {final_val_bce:.6f}  AVG: {final_val_avg:.6f}")
    print(f"TEST  Dice: {final_test_dice:.6f}  BCE: {final_test_bce:.6f}  AVG: {final_test_avg:.6f}")

    print(f"\nRun outputs saved to: {run_dir}")


if __name__ == "__main__":
    main()
