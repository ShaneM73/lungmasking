# -*- coding: utf-8 -*-
"""
Created on Tue Dec 23 11:48:34 2025

@author: (removed)
"""

from pathlib import Path
import re
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import numpy as np
import cv2
from skimage import morphology

CSV_PATH  = Path(r"D:\MedSAM\data\NIH\NewDataset2025\New_Dataset_2025.csv")
IN_ROOT   = Path(r"D:\MedSAM\data\NIH_mask_15")
OUT_ROOT  = Path(r"D:\MedSAM\data\NIH_mask")

IMAGE_PATH_COLIDX = 3
RADIUS = 40
PNG_COMPRESSION = 0  # fastest

def csv_image_to_in_out(csv_img_path: str):
    p = Path(str(csv_img_path))
    stem = p.stem

    images_part = None
    for part in p.parts:
        if part.startswith("images_") and not part.endswith("_mask"):
            images_part = part
            break
    if images_part is None:
        return None, None

    m = re.match(r"images_(\d+)", images_part)
    if not m:
        return None, None

    num = int(m.group(1))
    mask_folder = f"images-{num:03d}_mask"
    mask_name = f"{stem}_mask.png"

    in_mask = IN_ROOT / mask_folder / mask_name
    out_mask = OUT_ROOT / mask_folder / mask_name
    return str(in_mask), str(out_mask)

def worker(job):
    in_mask, out_mask = job

    outp = Path(out_mask)
    if outp.exists():
        return ("skipped", None)

    inp = Path(in_mask)
    if not inp.exists():
        return ("missing_in", str(inp))

    outp.parent.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(in_mask, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return ("failed_read", in_mask)

    mask = img > 0
    selem = morphology.disk(RADIUS)   # created inside each process
    dil = morphology.dilation(mask, selem)
    out_img = (dil.astype(np.uint8) * 255)

    ok = cv2.imwrite(out_mask, out_img, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])
    if not ok:
        return ("failed_write", out_mask)

    return ("created", None)

def fmt_seconds(s: float) -> str:
    s = max(0, int(s))
    m = s // 60
    sec = s % 60
    if m:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"

def main():
    df = pd.read_csv(CSV_PATH)
    img_paths = df.iloc[:, IMAGE_PATH_COLIDX].astype(str).tolist()

    jobs = []
    bad_path = 0
    for s in img_paths:
        in_out = csv_image_to_in_out(s)
        if in_out[0] is None:
            bad_path += 1
        else:
            jobs.append(in_out)

    total = len(jobs)
    print(f"CSV rows: {len(img_paths)} | jobs: {total} | bad_path: {bad_path}")

    # progress counters
    created = skipped = missing_in = failed = 0
    t0 = time.time()

    workers = max(1, (os.cpu_count() or 4) - 1)
    print(f"Using {workers} workers")

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(worker, j) for j in jobs]

        done = 0
        last_print = time.time()
        for fut in as_completed(futures):
            done += 1
            status, info = fut.result()
            if status == "created":
                created += 1
            elif status == "skipped":
                skipped += 1
            elif status == "missing_in":
                missing_in += 1
            else:
                failed += 1

            now = time.time()
            if done % 200 == 0 or done == total or (now - last_print) > 2:
                elapsed = now - t0
                rate = done / elapsed if elapsed > 0 else 0.0
                eta = (total - done) / rate if rate > 0 else 0.0
                pct = 100.0 * done / total if total else 100.0
                print(f"[{done}/{total} | {pct:6.2f}%] rate={rate:7.2f}/s ETA={fmt_seconds(eta)} "
                      f"new={created} skipped={skipped} missing_in={missing_in} failed={failed}")
                last_print = now

    print("\nDone.")
    print(f"Created: {created}")
    print(f"Skipped: {skipped}")
    print(f"Missing input masks: {missing_in}")
    print(f"Bad CSV paths: {bad_path}")
    print(f"Failed: {failed}")

if __name__ == "__main__":
    main()
