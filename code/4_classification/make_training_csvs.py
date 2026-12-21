#!/usr/bin/env python
"""Write the train / validation / test CSV files that backbone_switch_multilabel5.py reads,
for the five input conditions, from data/splits/ and your local image folders.

  setting 1  Original   <nih_root>/<NIH folder>/images/<Image Index>
  setting 2  M-15       <masked_root>/M15/<Image Index>
  setting 3  M-50       <masked_root>/M50/<Image Index>
  setting 4  IM-15      <masked_root>/IM15/<Image Index>
  setting 5  IM-50      <masked_root>/IM50/<Image Index>
(the masked folders are produced by code/2_masks/apply_masks.py)

Output: <out_dir>/setting{1..5}/{train,val,test}.csv with the columns
        Image Index, Finding Labels, Label_Vector_6, Image_Path
Label_Vector_6 is [Mass, Nodule, Pneumonia, Edema, Fibrosis, No Finding].

Example:  python make_training_csvs.py --nih_root /data/NIH --masked_root /data/NIH_masked --out_dir /data/splits
"""
import argparse
import os
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
LABELS = ["Mass", "Nodule", "Pneumonia", "Edema", "Fibrosis", "No Finding"]
SETS = {"1": None, "2": "M15", "3": "M50", "4": "IM15", "5": "IM50"}

ap = argparse.ArgumentParser()
ap.add_argument("--nih_root", required=True)
ap.add_argument("--masked_root", required=True)
ap.add_argument("--out_dir", required=True)
a = ap.parse_args()
for split in ("train", "val", "test"):
    df = pd.read_csv(REPO / "data/splits" / f"{split}.csv")
    vec = df[LABELS].apply(lambda r: "[" + ",".join(str(int(v)) for v in r) + "]", axis=1)
    for s, sub in SETS.items():
        if sub is None:
            paths = [str(Path(a.nih_root) / f / "images" / i) for i, f in zip(df["Image Index"], df["NIH folder"])]
        else:
            paths = [str(Path(a.masked_root) / sub / i) for i in df["Image Index"]]
        out = pd.DataFrame({"Image Index": df["Image Index"], "Finding Labels": df["NIH Finding Labels"],
                            "Label_Vector_6": vec, "Image_Path": paths})
        d = Path(a.out_dir) / f"setting{s}"
        os.makedirs(d, exist_ok=True)
        out.to_csv(d / f"{split}.csv", index=False)
        print(f"setting{s}/{split}.csv: {len(out)} images")
