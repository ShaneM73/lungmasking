#!/usr/bin/env python
"""Rebuild the four masked image sets of the curated subset from the NIH images and the shared masks.

  M15   image * tight mask        IM15  image * (1 - tight mask)
  M50   image * loose mask        IM50  image * (1 - loose mask)

Inputs
  --nih_root   folder of the NIH ChestX-ray14 download, containing images_001 ... images_012
               (each with an images/ subfolder)
  --mask_root  folder with the unpacked lung_masks_curated_subset.zip (M15/ and M50/)
Output
  --out_root/{M15,M50,IM15,IM50}/<Image Index>   8-bit greyscale PNG, 1024 x 1024

Images are converted to greyscale by the channel mean (a few NIH files are RGBA), and pixels
outside the retained region are set to zero, as in the scripts used for the manuscript
(CreateMaskedImg.py, MedSAM_create_maskedimg3.py, MedSAM_create_maskedimg4.py).

Example:  python apply_masks.py --nih_root /data/NIH --mask_root /data/lung_masks --out_root /data/NIH_masked
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[2]


def to_gray(a):
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    return a.astype(np.uint8)


def one(job):
    index, folder, nih_root, mask_root, out_root = job
    img = to_gray(np.array(Image.open(Path(nih_root) / folder / "images" / index)))
    stem = index[:-4]
    for name in ("M15", "M50"):
        m = np.array(Image.open(Path(mask_root) / name / f"{stem}_mask.png").convert("L")) > 127
        Image.fromarray(np.where(m, img, 0).astype(np.uint8)).save(Path(out_root) / name / index)
        Image.fromarray(np.where(m, 0, img).astype(np.uint8)).save(Path(out_root) / ("I" + name) / index)
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nih_root", required=True)
    ap.add_argument("--mask_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="process only the first N images (for a quick test)")
    a = ap.parse_args()
    df = pd.read_csv(REPO / "data/curated_subset.csv")
    if a.limit:
        df = df.head(a.limit)
    for name in ("M15", "M50", "IM15", "IM50"):
        os.makedirs(Path(a.out_root) / name, exist_ok=True)
    jobs = [(r["Image Index"], r["NIH folder"], a.nih_root, a.mask_root, a.out_root) for _, r in df.iterrows()]
    with ProcessPoolExecutor(a.workers) as ex:
        for k, _ in enumerate(ex.map(one, jobs, chunksize=16), 1):
            if k % 1000 == 0:
                print(k, "/", len(jobs), flush=True)
    print("done:", len(jobs), "images x 4 sets ->", a.out_root)


if __name__ == "__main__":
    main()
