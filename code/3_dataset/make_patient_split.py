#!/usr/bin/env python
"""
make_patient_split.py  (v6, 2026-12-02)

Re-split the curated NIH ChestX-ray14 subset (10,486 images, built by
build_new_dataset_2025c.py) at the PATIENT level, so that no patient has images
in more than one of train / val / test.

The v5 split was by Image Index: 647 of 1,334 test patients (49%) also had
images in the training set.

Method
------
* Patient ID = the part of Image Index before "_" (e.g. 00012376_008.png -> 00012376).
* Same image set and same labels as v5 (read from the five v5 CSV sets).
* 70/15/15 by image count, assigned by whole patients.
* Label balance: N_TRIALS random patient orders; for each, fill train to 70% of
  images, then val to 85%, rest test. Keep the order whose per-split label
  prevalence (6 labels) and split sizes deviate least from the overall values.
* One split, written for all five image settings (same Image Index in every
  setting), with paths normalised to the current home directory.

Outputs: splits/setting{1..5}/{train,val,test}.csv, splits/patient_assignment.csv,
         splits/split_summary.txt
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261202
N_TRIALS = 5000
RATIOS = (0.70, 0.15, 0.15)

HERE = Path(__file__).resolve().parent
DATA = Path("/path/to/MEDSAM/data")
OUT = HERE / "splits"
LABELS_6 = ["Mass", "Nodule", "Pneumonia", "Edema", "Fibrosis", "No Finding"]

V5_CSVS = {
    "1": "NIH/NewDataset2025/New_{}2025.csv",
    "2": "NIH_maskedimg_15/NewMaskedDataset2025/New_masked_{}2025.csv",
    "3": "NIH_maskedimg/NewMaskedDataset2025/New_masked_{}2025.csv",
    "4": "NIH_Inv_maskedimg_15/New_Inv_masked_15_{}2025.csv",
    "5": "NIH_Inv_maskedimg/New_Inv_masked_{}2025.csv",
}
SETTING_NAMES = {"1": "Original", "2": "Tight mask", "3": "Loose mask",
                 "4": "Inverse tight mask", "5": "Inverse loose mask"}


def fix_path(p: str) -> str:
    # v5 CSVs were written when the home dir resolved as /home/OLD_HOME
    return p.replace("/home/OLD_HOME/", "/home/NEW_HOME/")


def load_setting(s: str) -> pd.DataFrame:
    parts = [pd.read_csv(DATA / V5_CSVS[s].format(x)).assign(v5_split=x.lower())
             for x in ("Training", "Validation", "Test")]
    df = pd.concat(parts, ignore_index=True)
    df["Image_Path"] = df["Image_Path"].map(fix_path)
    return df.set_index("Image Index")


def main():
    settings = {s: load_setting(s) for s in V5_CSVS}
    ref = settings["1"]
    for s, df in settings.items():
        assert set(df.index) == set(ref.index), f"setting {s}: image set differs"
        assert (df.loc[ref.index, "Label_Vector_6"] == ref["Label_Vector_6"]).all(), f"setting {s}: labels differ"
        missing = [p for p in df["Image_Path"] if not os.path.exists(p)]
        assert not missing, f"setting {s}: {len(missing)} missing files, e.g. {missing[:2]}"

    Y = np.array([json.loads(v) for v in ref["Label_Vector_6"]], dtype=np.int64)
    pid = ref.index.str.split("_").str[0].to_numpy()
    patients, inv = np.unique(pid, return_inverse=True)
    P = len(patients)
    n_img = np.bincount(inv, minlength=P)
    lab = np.zeros((P, 6), dtype=np.int64)
    np.add.at(lab, inv, Y)

    N = len(ref)
    overall = Y.mean(0)
    cut = np.cumsum(RATIOS)[:2] * N
    rng = np.random.default_rng(SEED)
    best = (np.inf, None)
    for _ in range(N_TRIALS):
        order = rng.permutation(P)
        cum = np.cumsum(n_img[order])
        assign = np.empty(P, dtype=np.int64)
        assign[order] = np.searchsorted(cut, cum - n_img[order] / 2, side="right")  # 0/1/2
        sizes = np.bincount(assign, weights=n_img, minlength=3)
        prev = np.stack([lab[assign == k].sum(0) / sizes[k] for k in range(3)])
        score = np.abs(prev - overall).sum() + np.abs(sizes / N - RATIOS).sum()
        if score < best[0]:
            best = (score, assign.copy())
    assign = best[1]
    names = np.array(["train", "val", "test"])
    split_of_img = names[assign[inv]]

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Patient_ID": patients, "split": names[assign], "n_images": n_img}) \
        .to_csv(OUT / "patient_assignment.csv", index=False)

    cols = ["Finding Labels", "Label_Vector_6", "Image_Path"]
    for s, df in settings.items():
        d = OUT / f"setting{s}"
        d.mkdir(exist_ok=True)
        df = df.loc[ref.index]
        for k in names:
            df.loc[split_of_img == k, cols].reset_index().to_csv(d / f"{k}.csv", index=False)

    # ---- summary + checks ----
    lines = [f"Patient-level split  seed={SEED}  trials={N_TRIALS}  score={best[0]:.4f}",
             f"Images {N}, patients {P}", ""]
    lines.append(f"{'split':6} {'patients':>8} {'images':>7} {'frac':>6}  " + "  ".join(f"{l[:9]:>9}" for l in LABELS_6))
    lines.append(f"{'all':6} {P:>8} {N:>7} {1:>6.3f}  " + "  ".join(f"{v:>9.3f}" for v in overall))
    for k in names:
        m = split_of_img == k
        lines.append(f"{k:6} {np.sum(names[assign] == k):>8} {m.sum():>7} {m.mean():>6.3f}  "
                     + "  ".join(f"{v:>9.3f}" for v in Y[m].mean(0)))
        lines.append(f"{'':6} {'':>8} {'':>7} {'count':>6}  " + "  ".join(f"{v:>9d}" for v in Y[m].sum(0)))
    sets = {k: set(pid[split_of_img == k]) for k in names}
    lines.append("")
    lines.append("Patient overlap: train&val=%d train&test=%d val&test=%d" % (
        len(sets["train"] & sets["val"]), len(sets["train"] & sets["test"]), len(sets["val"] & sets["test"])))
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    v5 = ref["v5_split"].to_numpy()
    lines.append("Images whose split changed vs v5: %d (%.1f%%)" % ((v5 != split_of_img).sum(), 100 * (v5 != split_of_img).mean()))
    for s in settings:
        lines.append(f"setting{s} ({SETTING_NAMES[s]}): CSVs written, all image files exist")
    txt = "\n".join(lines)
    (OUT / "split_summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
