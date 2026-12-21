# -*- coding: utf-8 -*-
"""
build_new_dataset_2025.py (dual output: original + masked)

What it does
1) Read NIH Data_Entry_2017.csv
2) Select samples for 6 conditions:
   - 2000 strict "No Finding"
   - up to 2000 for each disease (Mass, Nodule, Pneumonia, Edema, Fibrosis),
     eligible if its NIH label string contains that disease token.
   - Merge disease selections, remove duplicates, then add No Finding.
3) Create Label_Vector_6 in fixed order:
   [Mass, Nodule, Pneumonia, Edema, Fibrosis, No Finding]
4) Split once into 70/15/15 by Image Index (train/val/test)
5) Write TWO dataset sets:
   A) Under IMAGE_ROOT -> OUT_DIR:
      - New_Dataset_2025.csv
      - New_Training2025.csv
      - New_Validation2025.csv
      - New_Test2025.csv
   B) Under IMAGE_ROOT2 -> OUT_DIR2 (masked filenames use suffix "_maskedimg"):
      - New_masked_Dataset_2025.csv
      - New_masked_Training2025.csv
      - New_masked_Validation2025.csv
      - New_masked_Test2025.csv
   Each set resolves Image_Path using the corresponding root.

Also saves a heatmap image in each output folder:
- New_Cooccurrence_Heatmap_2025.png
- New_masked_Cooccurrence_Heatmap_2025.png
Diagonal is forced to 0.

Run:
  conda activate medsam
  python build_new_dataset_2025.py
"""

import os
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


# -----------------------------
# User settings
# -----------------------------
INPUT_CSV = r"D:\MedSAM\data\NIH\Data_Entry_2017.csv"

IMAGE_ROOT = r"D:\MedSAM\data\NIH"
OUT_DIR = r"D:\MedSAM\data\NIH\NewDataset2025"

IMAGE_ROOT2 = r"D:\MedSAM\data\NIH_maskedimg"
OUT_DIR2 = r"D:\MedSAM\data\NIH_maskedimg\NewMaskedDataset2025"

# masked filename pattern:
# original: 00000001_000.png
# masked:   00000001_000_maskedimg.png
MASKED_SUFFIX = "_maskedimg"

SEED = 42
N_PER_CLASS = 2000
IMAGE_EXTS = (".png", ".jpg", ".jpeg")

LABELS_6 = ["Mass", "Nodule", "Pneumonia", "Edema", "Fibrosis", "No Finding"]
DISEASE_5 = ["Mass", "Nodule", "Pneumonia", "Edema", "Fibrosis"]


# -----------------------------
# Helper functions
# -----------------------------
def seed_everything(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)


def parse_label_set(label_str: str) -> set:
    if pd.isna(label_str):
        return set()
    return set(str(label_str).split("|"))


def has_label(label_str: str, target: str) -> bool:
    if pd.isna(label_str):
        return False
    return target in str(label_str).split("|")


def make_vector_6(label_str: str) -> list:
    """
    [Mass, Nodule, Pneumonia, Edema, Fibrosis, No Finding]
    No Finding = 1 only when labels are exactly {"No Finding"}.
    """
    s = parse_label_set(label_str)

    vec = [0] * 6
    for i, d in enumerate(DISEASE_5):
        vec[i] = 1 if d in s else 0

    vec[5] = 1 if (len(s) == 1 and "No Finding" in s) else 0
    return vec


def to_masked_filename(original_fname: str, suffix: str = "_maskedimg") -> str:
    """
    Convert NIH original filename to masked filename.
    Example:
      00000001_000.png -> 00000001_000_maskedimg.png
    """
    original_fname = str(original_fname)
    base, ext = os.path.splitext(original_fname)
    return f"{base}{suffix}{ext}"


def build_path_index(data_dir: str, exts=(".png", ".jpg", ".jpeg")) -> dict:
    """
    Map basename -> full path by scanning data_dir once.
    If duplicates exist, later occurrences overwrite earlier ones.
    """
    path_index = {}
    duplicates = set()

    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(exts):
                if f in path_index:
                    duplicates.add(f)
                path_index[f] = os.path.join(root, f)

    if duplicates:
        print(
            f"Warning: found {len(duplicates)} duplicate filenames under {data_dir}. "
            "Later occurrences overwrite earlier ones. Consider narrowing the root."
        )
    return path_index


def vectors_to_np(vec_series: pd.Series) -> np.ndarray:
    return np.stack(vec_series.apply(lambda s: np.array(ast.literal_eval(str(s)), dtype=int)).values, axis=0)


def cooccurrence_matrix(vectors: np.ndarray) -> np.ndarray:
    mat = vectors.T @ vectors
    np.fill_diagonal(mat, 0)
    return mat


def plot_heatmap_template(mat: np.ndarray, labels: list, save_path: str, title: str):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(mat, cmap="coolwarm", interpolation="nearest")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=12)
    ax.set_yticklabels(labels, fontsize=12)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=12, color="black")

    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=12)

    ax.set_aspect("equal")
    ax.set_title(title, fontsize=14, pad=10)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def add_image_paths(df_in: pd.DataFrame, image_root: str, filename_mapper=None) -> pd.DataFrame:
    """
    Adds Image_Path by resolving Image Index under image_root.

    If filename_mapper is provided, it transforms:
      Image Index -> lookup filename in image_root
    Example mapper for masked:
      00000001_000.png -> 00000001_000_maskedimg.png
    """
    print(f"\nBuilding image path index for: {image_root}")
    path_index = build_path_index(image_root, exts=IMAGE_EXTS)
    print(f"Indexed {len(path_index)} image files under: {image_root}")

    df_out = df_in.copy()

    if filename_mapper is None:
        df_out["__lookup_name__"] = df_out["Image Index"].astype(str)
    else:
        df_out["__lookup_name__"] = df_out["Image Index"].astype(str).apply(filename_mapper)

    def resolve_path(lookup_name: str) -> str:
        return path_index.get(str(lookup_name), "")

    df_out["Image_Path"] = df_out["__lookup_name__"].apply(resolve_path)

    missing = int((df_out["Image_Path"] == "").sum())
    if missing > 0:
        examples = df_out.loc[df_out["Image_Path"] == "", ["Image Index", "__lookup_name__"]].head(15).values.tolist()
        raise FileNotFoundError(
            f"{missing} selected images were not found under {image_root}.\n"
            f"Examples [Image Index, lookup name]: {examples}"
        )

    df_out = df_out.drop(columns=["__lookup_name__"])
    return df_out


def save_dataset_set(
    combined_base: pd.DataFrame,
    train_ids: set,
    val_ids: set,
    test_ids: set,
    image_root: str,
    out_dir: str,
    prefix: str,
    heatmap_title: str,
    filename_mapper=None
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    # Resolve paths for this root
    combined = add_image_paths(combined_base, image_root=image_root, filename_mapper=filename_mapper)

    # Split by Image Index membership (guarantees same split across both roots)
    train_df = combined[combined["Image Index"].isin(train_ids)].copy()
    val_df = combined[combined["Image Index"].isin(val_ids)].copy()
    test_df = combined[combined["Image Index"].isin(test_ids)].copy()

    # Sanity check
    if len(train_df) + len(val_df) + len(test_df) != len(combined):
        raise RuntimeError("Split mismatch: train+val+test != combined (check IDs).")

    # Save full dataset
    out_full = os.path.join(out_dir, f"{prefix}Dataset_2025.csv")
    combined[["Image Index", "Finding Labels", "Label_Vector_6", "Image_Path"]].to_csv(out_full, index=False)

    out_train = os.path.join(out_dir, f"{prefix}Training2025.csv")
    out_val = os.path.join(out_dir, f"{prefix}Validation2025.csv")
    out_test = os.path.join(out_dir, f"{prefix}Test2025.csv")

    train_df[["Image Index", "Finding Labels", "Label_Vector_6", "Image_Path"]].to_csv(out_train, index=False)
    val_df[["Image Index", "Finding Labels", "Label_Vector_6", "Image_Path"]].to_csv(out_val, index=False)
    test_df[["Image Index", "Finding Labels", "Label_Vector_6", "Image_Path"]].to_csv(out_test, index=False)

    # Heatmap saved into this out_dir
    vectors = vectors_to_np(combined["Label_Vector_6"])
    co_mat = cooccurrence_matrix(vectors)
    heatmap_path = os.path.join(out_dir, f"{prefix}Cooccurrence_Heatmap_2025.png")
    plot_heatmap_template(co_mat, LABELS_6, heatmap_path, title=heatmap_title)

    print(f"\nSaved dataset set to: {out_dir}")
    print(f"  {out_full}")
    print(f"  {out_train}")
    print(f"  {out_val}")
    print(f"  {out_test}")
    print(f"  {heatmap_path}")


# -----------------------------
# Main
# -----------------------------
def main():
    seed_everything(SEED)

    # 1) Load NIH CSV
    df = pd.read_csv(INPUT_CSV)
    if "Image Index" not in df.columns or "Finding Labels" not in df.columns:
        raise ValueError(
            "Expected columns 'Image Index' and 'Finding Labels'. "
            f"Found: {list(df.columns)}"
        )
    df = df[["Image Index", "Finding Labels"]].copy()

    # 2) Sample strict No Finding
    nofinding_df = df[df["Finding Labels"].astype(str).eq("No Finding")]
    if len(nofinding_df) < N_PER_CLASS:
        raise ValueError(f"Not enough 'No Finding' images: found {len(nofinding_df)}, need {N_PER_CLASS}")
    nofinding_sample = nofinding_df.sample(n=N_PER_CLASS, random_state=SEED).copy()

    # 3) Disease sampling (auto-cap to availability)
    availability = {d: int(df["Finding Labels"].apply(lambda s: has_label(s, d)).sum()) for d in DISEASE_5}
    print("\n=== Availability in NIH master CSV (token match) ===")
    for d in DISEASE_5:
        print(f"{d}: {availability[d]}")

    disease_samples = []
    for disease in DISEASE_5:
        eligible = df[df["Finding Labels"].apply(lambda s: has_label(s, disease))]
        n_take = min(N_PER_CLASS, len(eligible))
        if n_take == 0:
            raise ValueError(f"No images found for {disease}")
        if n_take < N_PER_CLASS:
            print(f"Warning: {disease} has only {n_take} images available, using all of them.")

        samp = eligible.sample(n=n_take, random_state=SEED).copy()
        samp["__selected_for__"] = disease
        disease_samples.append(samp)

    disease_all = pd.concat(disease_samples, ignore_index=True)

    # 4) Remove duplicates across disease selections
    disease_unique = disease_all.drop_duplicates(subset=["Image Index"]).drop(columns=["__selected_for__"])

    # 5) Combine disease + No Finding and deduplicate
    combined = pd.concat([disease_unique, nofinding_sample], ignore_index=True)
    combined = combined.drop_duplicates(subset=["Image Index"]).reset_index(drop=True)

    # 6) Add Label_Vector_6 (string)
    combined["Label_Vector_6"] = combined["Finding Labels"].apply(make_vector_6)
    combined["Label_Vector_6"] = combined["Label_Vector_6"].apply(lambda v: "[" + ",".join(map(str, v)) + "]")

    # 7) Shared statistics
    vectors = vectors_to_np(combined["Label_Vector_6"])
    total_images = len(combined)
    per_label_counts = vectors.sum(axis=0)

    print("\n=== New Dataset 2025 Statistics (shared selection) ===")
    print(f"Total unique images: {total_images}")
    print("Counts (multi-label, based on NIH label strings):")
    for i, name in enumerate(LABELS_6):
        print(f"  {name}: {int(per_label_counts[i])}")

    # 8) Split ONCE by Image Index
    combined_ids = combined["Image Index"].astype(str).values
    train_ids_arr, temp_ids_arr = train_test_split(combined_ids, test_size=0.30, random_state=SEED, shuffle=True)
    val_ids_arr, test_ids_arr = train_test_split(temp_ids_arr, test_size=0.50, random_state=SEED, shuffle=True)

    train_ids = set(train_ids_arr.tolist())
    val_ids = set(val_ids_arr.tolist())
    test_ids = set(test_ids_arr.tolist())

    print("\n=== Split sizes (shared) ===")
    print(f"Train: {len(train_ids)} ({len(train_ids)/total_images:.1%})")
    print(f"Val:   {len(val_ids)} ({len(val_ids)/total_images:.1%})")
    print(f"Test:  {len(test_ids)} ({len(test_ids)/total_images:.1%})")

    # 9) Save two dataset sets

    # A) Original images
    save_dataset_set(
        combined_base=combined,
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        image_root=IMAGE_ROOT,
        out_dir=OUT_DIR,
        prefix="New_",
        heatmap_title="Co-occurrence Heatmap (2025 Dataset, Original)",
        filename_mapper=None
    )

    # B) Masked images (convert filename before lookup)
    save_dataset_set(
        combined_base=combined,
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        image_root=IMAGE_ROOT2,
        out_dir=OUT_DIR2,
        prefix="New_masked_",
        heatmap_title="Co-occurrence Heatmap (2025 Dataset, Masked)",
        filename_mapper=lambda f: to_masked_filename(f, suffix=MASKED_SUFFIX)
    )


if __name__ == "__main__":
    main()
