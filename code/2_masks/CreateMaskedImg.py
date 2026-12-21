# -*- coding: utf-8 -*-
"""
Created on Tue Dec 23 13:17:37 2025

@author: (removed)
"""

from pathlib import Path
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

MASK_ROOT = Path(r"D:\MedSAM\data\NIH_mask")
IMG_ROOT  = Path(r"D:\MedSAM\data\NIH")
OUT_ROOT  = Path(r"D:\MedSAM\data\NIH_maskedimg")

# Save format: keep same filename as source image (recommended)
# PNG compression: 0 fastest (bigger files), 9 smallest (slower)
PNG_COMPRESSION = 1

# If True, output will be 3-channel if input is 3-channel; otherwise grayscale stays grayscale
PRESERVE_CHANNELS = True


def parse_group_from_mask_folder(folder_name: str):
    """
    "images-001_mask" -> 1
    """
    m = re.match(r"images-(\d+)_mask$", folder_name)
    if not m:
        return None
    return int(m.group(1))


def mask_to_src_and_out(mask_path: Path):
    """
    mask: ...\\NIH_mask\images-001_mask\00011723_028_mask.png
    src : ...\\NIH\images_001\images\00011723_028.png
    out : ...\\NIH_maskedimg\images-001_maskedimg\00011723_028.png
    """
    group = parse_group_from_mask_folder(mask_path.parent.name)
    if group is None:
        return None, None, None

    stem = mask_path.stem
    if not stem.endswith("_mask"):
        return None, None, None

    img_stem = stem[:-5]  # remove "_mask"
    src_img = IMG_ROOT / f"images_{group:03d}" / "images" / f"{img_stem}.png"
    out_dir = OUT_ROOT / f"images-{group:03d}_maskedimg"
    out_img = out_dir / f"{img_stem}_maskedimg.png"

    return src_img, out_img, group


def apply_mask_to_image(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    img: HxW or HxWx3
    mask: HxW uint8 (0/255 or 0/1)
    Output: same shape as img, masked outside to 0.
    """
    m = mask > 0
    if img.ndim == 2:
        out = np.zeros_like(img)
        out[m] = img[m]
        return out

    # color image
    out = np.zeros_like(img)
    out[m, :] = img[m, :]
    return out


def worker(mask_path_str: str):
    mask_path = Path(mask_path_str)
    src_img, out_img, _ = mask_to_src_and_out(mask_path)

    if src_img is None:
        return ("bad_mask_name", str(mask_path))

    if out_img.exists():
        return ("skipped", None)

    if not src_img.exists():
        return ("missing_src", str(src_img))

    if not mask_path.exists():
        return ("missing_mask", str(mask_path))

    # Read mask
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return ("failed_mask_read", str(mask_path))

    # Read source image (preserve channels)
    if PRESERVE_CHANNELS:
        img = cv2.imread(str(src_img), cv2.IMREAD_UNCHANGED)
    else:
        img = cv2.imread(str(src_img), cv2.IMREAD_GRAYSCALE)

    if img is None:
        return ("failed_img_read", str(src_img))

    # Sanity: ensure same size
    if img.shape[0] != mask.shape[0] or img.shape[1] != mask.shape[1]:
        return ("size_mismatch", f"{src_img} vs {mask_path}  img={img.shape} mask={mask.shape}")

    masked = apply_mask_to_image(img, mask)

    out_img.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_img), masked, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])
    if not ok:
        return ("failed_write", str(out_img))

    return ("created", None)


def fmt_seconds(s: float) -> str:
    s = max(0, int(s))
    h = s // 3600
    m = (s % 3600) // 60
    sec = s % 60
    if h:
        return f"{h}h{m:02d}m{sec:02d}s"
    if m:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"


def main():
    # Collect all mask pngs under NIH_mask/images-XXX_mask/
    mask_files = []
    for sub in MASK_ROOT.iterdir():
        if sub.is_dir() and re.match(r"images-\d+_mask$", sub.name):
            mask_files.extend(sub.glob("*.png"))

    total = len(mask_files)
    print(f"Found {total} mask PNGs under: {MASK_ROOT}")

    # Quick sanity check on first 3
    print("\nSanity check (first 3):")
    for p in mask_files[:3]:
        src, out, grp = mask_to_src_and_out(p)
        print("MASK:", p)
        print("SRC :", src, "| exists:", (src.exists() if src else None))
        print("OUT :", out)
        print()

    if total == 0:
        print("No masks found. Check folder names like images-001_mask.")
        return

    workers = max(1, (os.cpu_count() or 4) - 1)
    print(f"Using {workers} workers")

    created = skipped = missing_src = missing_mask = bad = failed = mismatch = 0
    t0 = time.time()
    last_print = t0

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(worker, str(p)) for p in mask_files]

        done = 0
        for fut in as_completed(futures):
            done += 1
            status, info = fut.result()

            if status == "created":
                created += 1
            elif status == "skipped":
                skipped += 1
            elif status == "missing_src":
                missing_src += 1
            elif status == "missing_mask":
                missing_mask += 1
            elif status == "bad_mask_name":
                bad += 1
            elif status == "size_mismatch":
                mismatch += 1
            else:
                failed += 1

            now = time.time()
            if done % 200 == 0 or done == total or (now - last_print) > 2:
                elapsed = now - t0
                rate = done / elapsed if elapsed > 0 else 0.0
                eta = (total - done) / rate if rate > 0 else 0.0
                pct = 100.0 * done / total if total else 100.0
                print(
                    f"[{done}/{total} | {pct:6.2f}%] rate={rate:7.2f}/s ETA={fmt_seconds(eta)} "
                    f"new={created} skipped={skipped} missing_src={missing_src} mismatch={mismatch} bad={bad} failed={failed}"
                )
                last_print = now

    print("\nDone.")
    print(f"Created: {created}")
    print(f"Skipped: {skipped}")
    print(f"Missing source images: {missing_src}")
    print(f"Size mismatches: {mismatch}")
    print(f"Bad mask names/folders: {bad}")
    print(f"Other failures: {failed}")
    print(f"Output root: {OUT_ROOT}")


if __name__ == "__main__":
    main()
