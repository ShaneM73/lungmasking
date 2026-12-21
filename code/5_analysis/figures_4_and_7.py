"""Figures 4 and 7 of the manuscript.
Figure 4: co-occurrence of the five abnormality labels in the curated subset (data/curated_subset.csv).
Figure 7: co-occurrence of the five predicted abnormalities on the test set, ResNet50 with the
          loose mask (M-50), mean over the five seeds; thresholds are those chosen on the
          validation set and listed in each run's report.txt.
Writes results/Figure4.png and results/Figure7.png (add --dpi 600 for print resolution).
Run:  python code/5_analysis/figures_4_and_7.py"""
import os, re, argparse, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('--dpi', type=int, default=300); args = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results'); os.makedirs(OUT, exist_ok=True)
names = ['Mass', 'Nodule', 'Pneumonia', 'Edema', 'Fibrosis']
A = pd.read_csv(f'{ROOT}/data/curated_subset.csv')[names].values
co4 = (A.T @ A).astype(float); np.fill_diagonal(co4, 0)
cos = []
for seed in range(42, 47):
    d = f'{ROOT}/predictions/classification/ResNet50_Loose_mask/seed{seed}'
    rep = open(d + '/report.txt').read()
    thr = np.array([float(re.search(rf'{n}\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+([\d.]+)', rep).group(1)) for n in names])
    df = pd.read_csv(d + '/test_preds.csv')
    P = (df[[f'y_score_{n.lower()}' for n in names]].values >= thr).astype(int); cos.append(P.T @ P)
co7 = np.mean(cos, 0); np.fill_diagonal(co7, 0)
plt.rcParams['font.family'] = 'serif'; plt.rcParams['font.serif'] = ['Times New Roman', 'Liberation Serif', 'DejaVu Serif']; plt.rcParams['font.size'] = 16
for co, name in ((co4, 'Figure4'), (co7, 'Figure7')):
    plt.figure(figsize=(2181 / 300, 1835 / 300)); ax = plt.gca(); im = ax.imshow(co, cmap='coolwarm', aspect='equal')
    ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(names, rotation=45, ha='right', fontsize=16); ax.set_yticklabels(names, fontsize=16)
    for i in range(5):
        for j in range(5): ax.text(j, i, f'{co[i, j]:.0f}', ha='center', va='center', fontsize=16)
    cb = plt.colorbar(im, ax=ax); cb.ax.tick_params(labelsize=16); plt.tight_layout()
    plt.savefig(f'{OUT}/{name}.png', dpi=args.dpi); plt.close()
    print(name); print(pd.DataFrame(np.round(co, 1), names, names).to_string())
