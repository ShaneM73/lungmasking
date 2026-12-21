# Evaluating the Effect of Lung Masking on Multi-Label Chest X-ray Classification

Data index files, lung masks, model outputs and code for the manuscript of the same title
(submitted to *Journal of Imaging*, MDPI, December 2026).

The study asks whether restricting a chest X-ray (CXR) classifier to the lungs helps. A promptable
segmentation model (SAM ViT-B fine-tuned with the MedSAM code on 292 public image–mask pairs)
produced lung masks for a curated subset of NIH ChestX-ray14 (10,486 images, 5,840 patients).
DenseNet121 and ResNet50 classifiers for five abnormalities (Mass, Nodule, Pneumonia, Edema,
Fibrosis) were trained on five input conditions, each with five random seeds, on one patient-level
split:

| Condition | Input |
|---|---|
| Original | unmodified image |
| M-15 (tight mask) | image inside the tight lung mask |
| M-50 (loose mask) | image inside the loose lung mask |
| IM-15 (inverse tight) | image outside the tight lung mask |
| IM-50 (inverse loose) | image outside the loose lung mask |

## What is shared

| Item | Where | Size |
|---|---|---|
| List of the 10,486 curated images with labels, patient ID and split | `data/curated_subset.csv` | 0.7 MB |
| Patient-level train / validation / test split (7,341 / 1,572 / 1,573 images) | `data/splits/` | 0.8 MB |
| Split of the 292 segmentation pairs (204 / 44 / 44) | `data/rsua_split/` | small |
| Per-image test predictions, reports and training histories of all 50 classification runs | `predictions/classification/` | 11 MB |
| Per-image segmentation accuracy (Dice, IoU) | `predictions/segmentation/` | small |
| Tables and statistics as reported in the manuscript | `results/reference/` | small |
| Code | `code/` | small |
| Tight and loose lung masks of the 10,486 images | [release v1.0](../../releases/tag/v1.0): `lung_masks_curated_subset.zip` | 81 MB |
| Weights of the two fine-tuned segmentation models | [release v1.0](../../releases/tag/v1.0): two `.pth` files | 375 MB each |

**The chest X-ray images themselves are not redistributed here.** They are public and can be
downloaded from their original sources:

- NIH ChestX-ray14 (Wang et al., CVPR 2017): <https://nihcc.app.box.com/v/ChestXray-NIHCC>
- RSUA lung segmentation dataset, 292 image–mask pairs (Wahyuningrum et al., *Data in Brief* 2023,
  <https://doi.org/10.1016/j.dib.2023.109640>)
- Montgomery County chest X-ray set (Jaeger et al., *Quant. Imaging Med. Surg.* 2014), U.S. National
  Library of Medicine
- Original SAM ViT-B checkpoint `sam_vit_b_01ec64.pth` (Kirillov et al., ICCV 2023) and the MedSAM
  code (Ma et al., *Nat. Commun.* 2024): <https://github.com/bowang-lab/MedSAM>

With the NIH download, the mask archive and the split files, all five input conditions can be
rebuilt exactly (see "Rebuilding the image sets" below).

## Data files

`data/curated_subset.csv` — one row per image.

| Column | Meaning |
|---|---|
| `Image Index` | NIH file name, e.g. `00011723_028.png` |
| `Patient ID` | NIH patient identifier (the part of the file name before `_`) |
| `NIH Finding Labels` | original NIH label string (may contain labels outside the five targets) |
| `Mass` … `Fibrosis` | 1 if the NIH label string contains that abnormality |
| `No Finding` | 1 if the NIH label string is exactly "No Finding" |
| `NIH folder` | folder of the NIH download that holds the file (`images_001` … `images_012`) |
| `View Position` | PA or AP, from the NIH metadata |
| `split` | `train`, `val` or `test` |

`data/splits/train.csv`, `val.csv`, `test.csv` hold the same columns for each set;
`patient_assignment.csv` lists the set of each of the 5,840 patients and `split_summary.txt` gives
set sizes and label prevalence. Patients, not images, were assigned to the sets: no patient has
images in more than one set. The split was produced by `code/3_dataset/make_patient_split.py`.

`data/rsua_split/` lists the image–mask pairs used for fine-tuning, validation and testing of the
segmentation model with a held-out test set (paths relative to the dataset folder).
`rsua_duplicates.csv` lists pixel-identical images found in the dataset; two of the 44 test images
have a copy in the training or validation set.

## Predictions

`predictions/classification/{Backbone}_{Setting}/seed{42..46}/`

- `test_preds.csv`: for each of the 1,573 test images, the reference label (`y_true_*`) and the
  predicted probability (`y_score_*`) of the five abnormalities, plus the derived No Finding score
  (1 − the largest abnormality probability).
- `report.txt`: command, best epoch, validation-set thresholds and test metrics of the run.
- `history.json`: loss and metrics per epoch.

Setting names: `Original`, `Tight_mask` (M-15), `Loose_mask` (M-50), `Inverse_tight_mask` (IM-15),
`Inverse_loose_mask` (IM-50).

`predictions/segmentation/` — Dice and IoU per image for the two segmentation models
(`heldout_split_model`, fine-tuned on 204 pairs; `mask_model_all292`, fine-tuned on all 292 pairs
and used to generate the NIH masks) and two box prompts (`reference_box`, derived from the reference
mask; `fixed_box`, the box used for every NIH image). Note that `mask_model_all292` was trained on
the RSUA test images, so only its Montgomery results are an independent test.

## Reproducing the tables and figures

Requires only this repository (Python 3.10, `numpy`, `pandas`, `scipy`, `matplotlib`):

```bash
python code/5_analysis/tables_and_statistics.py   # Tables 2-5, patient-level bootstrap (about 10 min)
python code/5_analysis/figures_4_and_7.py         # Figures 4 and 7
```

Outputs are written to `results/`; the authors' outputs are in `results/reference/` for comparison
(`a1_tables.txt`, `a1_stats.txt`). The bootstrap uses a fixed random seed, so the numbers should
match exactly.

## Rebuilding the image sets and repeating the experiments

```bash
pip install -r requirements.txt

# 1. masked images from the NIH download and the mask archive (release v1.0)
python code/2_masks/apply_masks.py --nih_root /data/NIH --mask_root /data/lung_masks --out_root /data/NIH_masked

# 2. CSV files for the classifier, five input conditions
python code/4_classification/make_training_csvs.py --nih_root /data/NIH --masked_root /data/NIH_masked --out_dir /data/splits

# 3. the 50 classification runs
bash code/4_classification/run_classification.sh /data/splits /data/runs

# 4. segmentation accuracy on the RSUA test set and the Montgomery set (weights from release v1.0)
python code/1_segmentation/eval_segmentation.py --medsam_repo /path/to/MedSAM \
    --rsua_root "/path/to/Data Chest X-Ray RSUA (Validated)" --montgomery_root /path/to/MontgomerySet \
    --heldout_ckpt segmentation_heldout_split_model.pth --mask_ckpt segmentation_mask_model_all292.pth
```

Classifier training is not bit-for-bit deterministic on GPU; repeated runs agree with the shared
predictions within the seed-to-seed variation reported in the manuscript.

## Code

| Folder | Content |
|---|---|
| `code/1_segmentation/` | Fine-tuning of SAM ViT-B on the lung masks (`train_all292_…`: all 292 pairs, the model that made the NIH masks; `train_heldout_…`: 70/15/15 split) and `eval_segmentation.py` |
| `code/2_masks/` | Mask generation for the NIH images with the fixed box prompt and erosion/dilation (`MedSAM_createmask3.py`), loose masks (`dilate_mask_40_v3.py`), masked and inverse-masked images, and `apply_masks.py` |
| `code/3_dataset/` | Selection of the curated subset (`build_new_dataset_2025c.py`) and the patient-level split (`make_patient_split.py`) |
| `code/4_classification/` | Classifier training and evaluation (`backbone_switch_multilabel5.py`), CSV helper and run script |
| `code/5_analysis/` | Tables, statistics, cohort description and figures |

Scripts written for this repository (`eval_segmentation.py`, `apply_masks.py`,
`make_training_csvs.py`, `run_classification.sh`, `tables_and_statistics.py`,
`figures_4_and_7.py`) take paths as arguments or use the repository layout. The remaining scripts
are the ones run for the study, kept unchanged apart from the removal of personal directory names;
their input and output folders are set near the top of each file (for example `D:\MedSAM\data\...`
or `/path/to/MEDSAM/...`) and must be edited before use. `build_new_dataset_2025c.py` also wrote
an earlier image-level split, which is not used in the manuscript; the split used is the
patient-level one in `data/splits/`.

## Segmentation weights

Both files in release v1.0 are plain PyTorch state dicts of the SAM ViT-B architecture and load
with the MedSAM or SAM code (`sam_model_registry["vit_b"](checkpoint=...)`). They were fine-tuned
from the original SAM ViT-B checkpoint, not from the released MedSAM weights.

- `segmentation_mask_model_all292.pth` — fine-tuned on all 292 RSUA pairs; generated the NIH masks.
- `segmentation_heldout_split_model.pth` — fine-tuned on 204 pairs; used to report accuracy on the
  44 held-out test images.

The masks were produced with one fixed box prompt, `[100, 50, 950, 800]` in the 1024 × 1024 frame,
and should be regarded as approximate lung regions rather than exact lung boundaries (see the
manuscript, Section 4.1).

## Licence and attribution

- Code: MIT License (`LICENSE`).
- Data files, predictions, lung masks and model weights created in this study: Creative Commons
  Attribution 4.0 International (`LICENSE-DATA.md`).
- The image lists and labels are derived from NIH ChestX-ray14. Users of the NIH images must follow
  the terms of the NIH Clinical Center, including citation of Wang et al. (CVPR 2017). The segmentation
  weights are derived from the Segment Anything Model (Apache License 2.0).

## Citation

The manuscript is under review. Until it is published, please cite this repository:

> Evaluating the Effect of Lung Masking on Multi-Label Chest X-ray Classification: data and code.
> https://github.com/ShaneM73/lungmasking (2026).
