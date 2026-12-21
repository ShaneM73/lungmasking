#!/usr/bin/env python
"""Segmentation accuracy reported in Section 4.1 of the manuscript.

Two fine-tuned SAM ViT-B models (weights in the GitHub release of this repository):
  heldout_split_model   fine-tuned on 204 of the 292 RSUA image-mask pairs (70/15/15 split,
                        data/rsua_split/); evaluated on the 44 held-out RSUA test images
  mask_model_all292     fine-tuned on all 292 pairs; this model generated the NIH lung masks;
                        evaluated on the 138 Montgomery County radiographs (external test)
Two box prompts:
  reference_box         bounding box of the reference mask
  fixed_box             the fixed box [100, 50, 950, 800] (1024 x 1024 frame) used for every NIH image

Preprocessing is the same as in code/2_masks/MedSAM_createmask3.py: resize to 1024 x 1024,
three channels, min-max scaling to [0, 1]; the probability map is thresholded at 0.5.
RSUA metrics are computed at the native 256 x 256 resolution; Montgomery images and reference
masks (union of the left and right lung masks) are resized to 1024 x 1024 first.

Requirements: the MedSAM code (https://github.com/bowang-lab/MedSAM) for `segment_anything`,
the RSUA dataset (Wahyuningrum et al., Data in Brief 2023) and the Montgomery County set (NLM).

Example:
  python eval_segmentation.py --medsam_repo /path/to/MedSAM \
      --rsua_root "/path/to/Data Chest X-Ray RSUA (Validated)" \
      --montgomery_root /path/to/MontgomerySet \
      --heldout_ckpt segmentation_heldout_split_model.pth \
      --mask_ckpt segmentation_mask_model_all292.pth
Outputs (in --out_dir): rsua_test_per_image.csv, montgomery_per_image.csv, segmentation_summary.txt
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from skimage import transform

REPO = Path(__file__).resolve().parents[2]
FIXED_BOX_1024 = np.array([100, 50, 950, 800], dtype=np.float32)
RSUA_DUPLICATES = {"CXR_Images_195.bmp", "CXR_Images_270.bmp"}   # identical copy in train/val


def load_model(ckpt, device):
    from segment_anything import sam_model_registry
    # the release files are plain state dicts, so the registry can read them directly
    model = sam_model_registry["vit_b"](checkpoint=str(ckpt))
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def predict(model, gray, box_1024, device):
    H, W = gray.shape
    img3 = np.repeat(gray[:, :, None], 3, axis=-1).astype(np.float64)
    img = transform.resize(img3, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True)
    img = (img - img.min()) / max(img.max() - img.min(), 1e-8)
    t = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)[None].to(device)
    emb = model.image_encoder(t)
    box = torch.as_tensor(box_1024, dtype=torch.float32, device=device).view(1, 1, 4)
    sparse, dense = model.prompt_encoder(points=None, boxes=box, masks=None)
    low, _ = model.mask_decoder(image_embeddings=emb, image_pe=model.prompt_encoder.get_dense_pe(),
                                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                multimask_output=False)
    prob = torch.sigmoid(F.interpolate(low, size=(H, W), mode="bilinear", align_corners=False))
    return (prob[0, 0].cpu().numpy() > 0.5).astype(np.uint8)


def reference_box_1024(mask):
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32) / np.array([W, H, W, H]) * 1024


def dice_iou(pred, ref):
    p, g = pred.astype(bool), ref.astype(bool)
    inter = (p & g).sum()
    return 2 * inter / (p.sum() + g.sum()), inter / (p | g).sum()


def evaluate(model, name, cases, device):
    rows = []
    for image, gray, ref in cases:
        for prompt, box in (("reference_box", reference_box_1024(ref)), ("fixed_box", FIXED_BOX_1024)):
            d, j = dice_iou(predict(model, gray, box, device), ref)
            rows.append({"method": f"{name}_{prompt}", "image": image, "dice": d, "iou": j})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medsam_repo", required=True)
    ap.add_argument("--rsua_root", required=True)
    ap.add_argument("--montgomery_root", required=True)
    ap.add_argument("--heldout_ckpt", required=True)
    ap.add_argument("--mask_ckpt", required=True)
    ap.add_argument("--out_dir", default=str(REPO / "results"))
    a = ap.parse_args()
    sys.path.insert(0, a.medsam_repo)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out_dir, exist_ok=True)

    test = pd.read_csv(REPO / "data/rsua_split/rsua_test.csv")
    rsua = [(os.path.basename(r.image),
             np.array(Image.open(Path(a.rsua_root) / r.image).convert("L")),
             (np.array(Image.open(Path(a.rsua_root) / r.mask).convert("L")) > 127).astype(np.uint8))
            for r in test.itertuples()]
    mont_root = Path(a.montgomery_root)
    mont = []
    for p in sorted((mont_root / "CXR_png").glob("*.png")):
        g = np.array(Image.open(p).convert("L").resize((1024, 1024), Image.BILINEAR))
        L = np.array(Image.open(mont_root / "ManualMask/leftMask" / p.name).convert("L").resize((1024, 1024), Image.NEAREST)) > 0
        R = np.array(Image.open(mont_root / "ManualMask/rightMask" / p.name).convert("L").resize((1024, 1024), Image.NEAREST)) > 0
        mont.append((p.name, g, (L | R).astype(np.uint8)))
    print(f"RSUA test images: {len(rsua)}; Montgomery images: {len(mont)}", flush=True)

    r_rows, m_rows = [], []
    for name, ckpt in (("heldout_split_model", a.heldout_ckpt), ("mask_model_all292", a.mask_ckpt)):
        model = load_model(ckpt, dev)
        r_rows += evaluate(model, name, rsua, dev)
        m_rows += evaluate(model, name, mont, dev)
        del model
        torch.cuda.empty_cache()
    R = pd.DataFrame(r_rows)
    R["dup_in_trainval"] = R.image.isin(RSUA_DUPLICATES)
    M = pd.DataFrame(m_rows)
    y1 = int(FIXED_BOX_1024[3])
    below = {image: ref[y1:].sum() / ref.sum() for image, _, ref in mont}
    M["ref_frac_below_box"] = M.image.map(below)
    R.to_csv(Path(a.out_dir) / "rsua_test_per_image.csv", index=False)
    M.to_csv(Path(a.out_dir) / "montgomery_per_image.csv", index=False)

    def table(df, title):
        out = [title, f"{'method':38}{'Dice':>18}{'IoU':>18}{'n':>5}"]
        for m, d in df.groupby("method", sort=False):
            out.append(f"{m:38}{d.dice.mean():>10.3f} ± {d.dice.std():.3f}{d.iou.mean():>10.3f} ± {d.iou.std():.3f}{len(d):>5}")
        return out
    out = table(R, "RSUA held-out test set (mean ± SD over images). mask_model_all292 was trained on these images.")
    out += [""] + table(R[~R.dup_in_trainval], "RSUA test set without the 2 images duplicated in train/val")
    out += [""] + table(M, "Montgomery County set, external test, 1024 x 1024")
    fx = M[M.method == "mask_model_all292_fixed_box"]
    out.append(f"\nmask_model_all292, fixed box: {(fx.dice < 0.90).sum()} of {len(fx)} images with Dice < 0.90; "
               f"more than 5% of the reference lung area below the box in {(fx.ref_frac_below_box > 0.05).sum()} images")
    txt = "\n".join(out)
    (Path(a.out_dir) / "segmentation_summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
