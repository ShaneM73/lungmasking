#!/usr/bin/env bash
# The 50 classification runs of the manuscript: 2 backbones x 5 input conditions x 5 seeds.
# Same arguments as the authors' runs (learning rate 1e-4 is the script default for both backbones);
# the full command of each run is recorded in predictions/classification/*/seed*/report.txt.
# Usage: bash run_classification.sh /data/splits /data/runs
#   /data/splits is the output folder of make_training_csvs.py
set -euo pipefail
SPLITS=${1:?folder with setting1..5/{train,val,test}.csv}
RUNS=${2:?output folder}
HERE="$(cd "$(dirname "$0")" && pwd)"
NAMES=(Original Tight_mask Loose_mask Inverse_tight_mask Inverse_loose_mask)
for backbone in densenet121 resnet50; do
  [ "$backbone" = densenet121 ] && tag=DenseNet121 || tag=ResNet50
  for setting in 1 2 3 4 5; do
    for seed in 42 43 44 45 46; do
      out="$RUNS/${tag}_${NAMES[$((setting-1))]}/seed$seed"
      ls "$out"/report_*.txt >/dev/null 2>&1 && continue     # finished runs are skipped
      python "$HERE/backbone_switch_multilabel5.py" \
        --backbone "$backbone" --setting "$setting" \
        --train_csv "$SPLITS/setting$setting/train.csv" \
        --val_csv "$SPLITS/setting$setting/val.csv" \
        --test_csv "$SPLITS/setting$setting/test.csv" \
        --out_dir "$out" \
        --seed "$seed" --epochs 30 --patience 5 --batch_size 16 --num_workers 8
    done
  done
done
