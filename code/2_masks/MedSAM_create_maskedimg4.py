# -*- coding: utf-8 -*-
"""
Parallelized Script for Inverse Masking with Tight Masks (15%)
Based on MedSAM_create_maskedimg3.py.

Changes from v3:
- Paths updated to Linux server paths
- Mask source changed to NIH_mask_15 (tight masks)
- Output folder changed to NIH_Inv_maskedimg_15
- Workers set to 32 (optimized for 128-core Xeon Gold 6338 server,
  balancing CPU and disk I/O throughput)
- Only processes images listed in training/validation/test CSVs (~10,488 images)
  instead of all 111,120 NIH images

Input:
  Source images : ~/MEDSAM/data/NIH/images_{001-012}/images/{stem}.png
  Masks         : ~/MEDSAM/data/NIH_mask_15/images-{001-012}_mask/{stem}_mask.png
  CSVs          : ~/MEDSAM/data/NIH_Inv_maskedimg/New_Inv_masked_{Train/Val/Test}2025.csv

Output:
  ~/MEDSAM/data/NIH_Inv_maskedimg_15/images-{001-012}_Inv_maskedimg_15/{stem}_Inv_maskedimg.png
"""

import csv
import numpy as np
from pathlib import Path
from skimage import io
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import re

# Important: Keep these as 1 to avoid conflicts between
# Python's multiprocessing and internal library threading
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

warnings.filterwarnings("ignore", category=FutureWarning)

# Optimized for 128-core Xeon Gold 6338: 32 workers balances CPU and disk I/O
OPTIMAL_WORKERS = 32


def load_image_list(csv_paths):
    """
    Read CSVs and return a list of (image_stem, subfolder_num) tuples.
    Uses 'Image Index' for the filename and extracts subfolder from 'Image_Path'.
    Example Image_Path: ...images-006_Inv_maskedimg\00012376_008_Inv_maskedimg.png
    """
    entries = []
    seen = set()
    pattern = re.compile(r'images-(\d{3})_', re.IGNORECASE)

    for csv_path in csv_paths:
        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_index = row['Image Index'].strip()   # e.g. 00012376_008.png
                img_path  = row['Image_Path'].strip()    # e.g. ...images-006_Inv_maskedimg\...

                match = pattern.search(img_path)
                if not match:
                    print(f"  WARNING: Could not extract subfolder from: {img_path}")
                    continue

                subfolder_num = match.group(1)           # e.g. "006"
                stem = Path(img_index).stem              # e.g. "00012376_008"
                key = (stem, subfolder_num)

                if key not in seen:
                    seen.add(key)
                    entries.append(key)

    return entries


def apply_mask_to_image(image, mask):
    """Apply inverse binary mask to image - keep only non-lung regions"""
    mask_binary = mask > 127
    inv_mask_binary = ~mask_binary  # Invert: True for background

    if len(image.shape) > 2:
        if image.shape[2] == 4:  # Handle RGBA
            image = image[..., :3]
        if len(image.shape) > 2:
            image = np.mean(image, axis=2)  # Convert to grayscale

    return (image * inv_mask_binary).astype(np.uint8)


def process_single_image(img_path, mask_path, target_path):
    """Helper function to process one image for the worker pool"""
    try:
        if target_path.exists():
            return "skipped"

        if not img_path.exists():
            return "source_missing"

        if not mask_path.exists():
            return "mask_missing"

        original = io.imread(str(img_path))
        mask = io.imread(str(mask_path))

        inv_masked_image = apply_mask_to_image(original, mask)
        io.imsave(str(target_path), inv_masked_image, check_contrast=False)
        return "success"
    except Exception as e:
        return f"error: {str(e)}"


def process_images_parallel(entries, source_dir, mask_dir, target_dir, max_workers=OPTIMAL_WORKERS):
    """Process all images from the CSV list using multiple CPU cores"""
    total_files = len(entries)
    print(f"Total images to process: {total_files}")
    print(f"Workers: {max_workers}")

    processed_count = 0
    skipped_count = 0
    missing_source = 0
    missing_mask = 0
    error_count = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for stem, subfolder_num in entries:
            source_path = source_dir / f"images_{subfolder_num}" / "images" / f"{stem}.png"
            mask_path   = mask_dir   / f"images-{subfolder_num}_mask"        / f"{stem}_mask.png"
            target_subdir = target_dir / f"images-{subfolder_num}_Inv_maskedimg_15"
            target_subdir.mkdir(parents=True, exist_ok=True)
            target_path = target_subdir / f"{stem}_Inv_maskedimg.png"

            future = executor.submit(process_single_image, source_path, mask_path, target_path)
            futures[future] = stem

        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if result == "success":
                processed_count += 1
            elif result == "skipped":
                skipped_count += 1
            elif result == "source_missing":
                missing_source += 1
            elif result == "mask_missing":
                missing_mask += 1
            else:
                error_count += 1

            if i % 500 == 0 or i == total_files:
                print(f"  Progress: {i}/{total_files} | "
                      f"done={processed_count} skipped={skipped_count} "
                      f"missing_source={missing_source} missing_mask={missing_mask} "
                      f"errors={error_count}")

    return processed_count


def main():
    base_dir   = Path.home() / "MEDSAM" / "data"
    source_dir = base_dir / "NIH"
    mask_dir   = base_dir / "NIH_mask_15"
    target_dir = base_dir / "NIH_Inv_maskedimg_15"

    csv_dir = base_dir / "NIH_Inv_maskedimg"
    csv_paths = [
        csv_dir / "New_Inv_masked_Training2025.csv",
        csv_dir / "New_Inv_masked_Validation2025.csv",
        csv_dir / "New_Inv_masked_Test2025.csv",
    ]

    print(f"Source : {source_dir}")
    print(f"Masks  : {mask_dir}")
    print(f"Output : {target_dir}")
    print()

    print("Loading image list from CSVs...")
    for p in csv_paths:
        print(f"  {p.name}: {'found' if p.exists() else 'NOT FOUND'}")
    print()

    entries = load_image_list(csv_paths)
    print(f"Unique images loaded: {len(entries)}\n")

    total_processed = process_images_parallel(entries, source_dir, mask_dir, target_dir)

    print(f"\nFinished. Total inverse-masked images created: {total_processed}")


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
