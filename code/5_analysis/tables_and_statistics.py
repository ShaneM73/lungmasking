"""Tables 2-5 and the patient-level bootstrap statistics of the manuscript.
Reads predictions/classification/{Backbone}_{Setting}/seed{N}/{test_preds.csv,report.txt}.
Writes results/a1_tables.txt, results/a1_stats.txt, results/a1_per_run.csv
(reference copies of these outputs are in results/reference/).
Run from anywhere:  python code/5_analysis/tables_and_statistics.py   (about 10 minutes)"""
import re, glob, os, json
import numpy as np, pandas as pd
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V6 = os.path.join(ROOT, 'predictions', 'classification')
OUT = os.path.join(ROOT, 'results'); os.makedirs(OUT, exist_ok=True)
BB = [('DenseNet121', 'densenet121'), ('ResNet50', 'resnet50')]
SET = [('Original', 'Original'), ('Tight_mask', 'M-15'), ('Loose_mask', 'M-50'),
       ('Inverse_tight_mask', 'IM-15'), ('Inverse_loose_mask', 'IM-50')]
SEEDS = [42, 43, 44, 45, 46]
CLS = ['mass', 'nodule', 'pneumonia', 'edema', 'fibrosis']
B = 5000

def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def parse_report(p):
    t = open(p).read()
    g = lambda k: float(re.search(k + r'\s*:\s*([\d.]+)', t).group(1))
    h, m, s = map(int, re.search(r'Total runtime\s*:\s*(\d+)h (\d+)m (\d+)s', t).groups())
    be = int(re.search(r'Best epoch\s*:\s*(\d+)', t).group(1))
    return dict(macro_f1=g('Macro F1 '), macro_p=g('Macro P  '), macro_r=g('Macro R  '),
                minutes=h * 60 + m + s / 60, best_epoch=be)

rows, preds = [], {}
for bdir, bname in BB:
    for sdir, slab in SET:
        for seed in SEEDS:
            d = f'{V6}/{bdir}_{sdir}/seed{seed}'
            df = pd.read_csv(d + '/test_preds.csv')
            df['pid'] = df['Image Index'].str.split('_').str[0]
            df['img'] = df['Image Index'].str[:12]
            df = df.sort_values('img').reset_index(drop=True)
            preds[(bname, slab, seed)] = df
            r = dict(backbone=bname, setting=slab, seed=seed)
            for c in CLS:
                r[c] = auc(df['y_true_' + c].values, df['y_score_' + c].values)
            r['macro_auc'] = np.mean([r[c] for c in CLS])
            r['no_finding'] = auc(df.y_true_no_finding.values, df.y_score_no_finding.values)
            r.update(parse_report(d + '/report.txt'))
            rows.append(r)
R = pd.DataFrame(rows); R.to_csv(OUT + '/a1_per_run.csv', index=False)

# sanity: same images, same order, same labels in every run
ref = preds[('densenet121', 'Original', 42)]
for k, df in preds.items():
    assert (df.img.values == ref.img.values).all(), k
    for c in CLS: assert (df['y_true_' + c].values == ref['y_true_' + c].values).all(), k

ms = lambda x, sc=100, d=1: f'{x.mean()*sc:.{d}f}±{x.std(ddof=1)*sc:.{d}f}'
L = []
L.append(f'Test set: {len(ref)} images, {ref.pid.nunique()} patients. SD = sample SD over 5 seeds (42-46).\n')
L.append('TABLE 2. Macro AUROC (%), No Finding AUROC (%), minutes to early stopping (descriptive; shared GPUs), best epoch')
for b in ['densenet121', 'resnet50']:
    for _, s in SET:
        g = R[(R.backbone == b) & (R.setting == s)]
        L.append(f'{b:12s} {s:9s} {ms(g.macro_auc):>10s} {ms(g.no_finding):>10s}   {ms(g.minutes,1,1):>10s}  ep {g.best_epoch.mean():.1f}')
L.append('\nTABLE 3. Per-class AUROC (%)  Mass Nodule Pneumonia Edema Fibrosis NoFinding')
for b in ['densenet121', 'resnet50']:
    for _, s in SET:
        g = R[(R.backbone == b) & (R.setting == s)]
        L.append(f'{b:12s} {s:9s} ' + ' '.join(f'{ms(g[c]):>9s}' for c in CLS + ['no_finding']))
L.append('\nTABLE 4. Macro F1, precision, recall (thresholds from validation set)')
for b in ['densenet121', 'resnet50']:
    for _, s in SET:
        g = R[(R.backbone == b) & (R.setting == s)]
        L.append(f'{b:12s} {s:9s} ' + ' '.join(f'{ms(g[c],1,3):>12s}' for c in ['macro_f1', 'macro_p', 'macro_r']))
open(OUT + '/a1_tables.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

# ---------- patient-level paired bootstrap ----------
rng = np.random.default_rng(20261219)
pids = ref.pid.values; up = np.unique(pids)
idx_by = {p: np.where(pids == p)[0] for p in up}
Y = {c: ref['y_true_' + c].values for c in CLS}; Y['nf'] = ref.y_true_no_finding.values
S = {k: {**{c: df['y_score_' + c].values for c in CLS}, 'nf': df.y_score_no_finding.values} for k, df in preds.items()}
keys = [(b, s) for b in ['densenet121', 'resnet50'] for _, s in SET]
boot = {k: np.zeros((B, 7)) for k in keys}   # 5 classes, macro, nf ; seed-averaged
for i in range(B):
    samp = rng.choice(up, len(up), replace=True)
    ix = np.concatenate([idx_by[p] for p in samp])
    for k in keys:
        a = np.zeros((5, 6))
        for j, seed in enumerate(SEEDS):
            sc = S[(k[0], k[1], seed)]
            a[j, :5] = [auc(Y[c][ix], sc[c][ix]) for c in CLS]
            a[j, 5] = auc(Y['nf'][ix], sc['nf'][ix])
        m = a.mean(0)
        boot[k][i] = list(m[:5]) + [m[:5].mean(), m[5]]

def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj

T = []
T.append(f'Patient-level bootstrap, B={B}, resampling the {len(up)} test patients (all images of a patient kept together).')
T.append('AUROC of each seed computed in each resample, then averaged over the 5 seeds. CI = percentile 2.5-97.5.')
T.append('p = two-sided bootstrap p-value for the paired difference; Holm over the 8 macro-AUROC comparisons (4 per backbone).\n')
T.append('Seed-averaged macro AUROC (%) with 95% CI')
pt = {}
for k in keys:
    g = R[(R.backbone == k[0]) & (R.setting == k[1])]
    lo, hi = np.percentile(boot[k][:, 5], [2.5, 97.5]) * 100
    pt[k] = g.macro_auc.mean() * 100
    T.append(f'{k[0]:12s} {k[1]:9s} {pt[k]:.1f} ({lo:.1f}-{hi:.1f})')
T.append('\nPaired difference vs Original, macro AUROC (percentage points)')
res = []
for b in ['densenet121', 'resnet50']:
    for _, s in SET[1:]:
        d = (boot[(b, s)][:, 5] - boot[(b, 'Original')][:, 5]) * 100
        obs = pt[(b, s)] - pt[(b, 'Original')]
        p = min(1, 2 * min(((d <= 0).sum() + 1) / (B + 1), ((d >= 0).sum() + 1) / (B + 1)))
        go = R[(R.backbone == b) & (R.setting == 'Original')].sort_values('seed').macro_auc.values
        gs = R[(R.backbone == b) & (R.setting == s)].sort_values('seed').macro_auc.values
        res.append([b, s, obs, *np.percentile(d, [2.5, 97.5]), p, int((gs < go).sum())])
adj = holm([r[5] for r in res])
for r, a in zip(res, adj):
    T.append(f'{r[0]:12s} {r[1]:6s} - Original: {r[2]:+.2f} (95% CI {r[3]:+.2f} to {r[4]:+.2f}); p={r[5]:.4f}; Holm p={a:.4f}; seeds lower than original (same seed): {r[6]}/5')
T.append('\nExploratory (no multiplicity correction): per-class and No Finding differences vs Original (pp), 95% CI')
names = CLS + ['macro', 'no_finding']
for b in ['densenet121', 'resnet50']:
    for _, s in SET[1:]:
        d = (boot[(b, s)] - boot[(b, 'Original')]) * 100
        T.append(f'{b:12s} {s:6s} ' + '  '.join(f'{n}:{d[:, i].mean():+.1f}[{np.percentile(d[:, i], 2.5):+.1f},{np.percentile(d[:, i], 97.5):+.1f}]' for i, n in enumerate(names) if n != 'macro'))
T.append('\nM-50 vs M-15 and IM-50 vs IM-15 (macro, pp; exploratory)')
for b in ['densenet121', 'resnet50']:
    for x, y in [('M-50', 'M-15'), ('IM-50', 'IM-15')]:
        d = (boot[(b, x)][:, 5] - boot[(b, y)][:, 5]) * 100
        T.append(f'{b:12s} {x} - {y}: {pt[(b, x)] - pt[(b, y)]:+.2f} ({np.percentile(d, 2.5):+.2f} to {np.percentile(d, 97.5):+.2f})')
open(OUT + '/a1_stats.txt', 'w').write('\n'.join(T) + '\n'); print('\n'.join(T))
