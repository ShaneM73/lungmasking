"""R2 a2: describe the curated cohort vs the full NIH ChestX-ray14 release, and quantify
patient overlap in the image-level split used in the submitted manuscript. Read-only inputs."""
import os, ast, numpy as np, pandas as pd
H = os.path.expanduser('~/MEDSAM')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'a2_cohort.txt')
full = pd.read_csv(f'{H}/data/NIH/Data_Entry_2017.csv')
cur = pd.read_csv(f'{H}/data/NIH/NewDataset2025/New_Dataset_2025.csv')
L = []; P = lambda *a: L.append(' '.join(str(x) for x in a))
cur = cur.merge(full[['Image Index', 'Patient ID', 'Patient Age', 'Patient Gender', 'View Position']], on='Image Index', how='left', suffixes=('', '_f'))
D5 = ['Mass', 'Nodule', 'Pneumonia', 'Edema', 'Fibrosis']
def desc(d, name):
    P(f'--- {name}: {len(d)} images, {d["Patient ID"].nunique()} patients')
    ipp = d.groupby('Patient ID').size()
    P(f'  images/patient: median {ipp.median():.0f}, mean {ipp.mean():.2f}, max {ipp.max()}, patients with >1 image {100*(ipp>1).mean():.1f}%')
    age = d['Patient Age'][d['Patient Age'] <= 100]
    P(f'  age median {age.median():.0f} (IQR {age.quantile(.25):.0f}-{age.quantile(.75):.0f}); male {100*(d["Patient Gender"]=="M").mean():.1f}%; AP {100*(d["View Position"]=="AP").mean():.1f}%')
    lab = d['Finding Labels'].str.split('|')
    for x in D5 + ['No Finding']:
        n = lab.map(lambda s: x in s).sum(); P(f'  {x:11s} {n:6d} ({100*n/len(d):.1f}%)')
desc(full, 'Full NIH ChestX-ray14'); desc(cur, 'Curated subset')
lab = cur['Finding Labels'].str.split('|')
n5 = lab.map(lambda s: sum(x in s for x in D5))
P('\nCurated subset, number of the five target labels per image:'); P(n5.value_counts().sort_index().to_string())
ab = cur[n5 > 0]; other = ab['Finding Labels'].str.split('|').map(lambda s: any(x not in D5 for x in s))
P(f'Abnormal images (>=1 target label): {len(ab)}; of these with >=1 additional non-target NIH label: {other.sum()} ({100*other.mean():.1f}%)')
P(f'No Finding images (label string exactly "No Finding"): {(cur["Finding Labels"]=="No Finding").sum()}')
P(f'Images with neither a target label nor No Finding: {((n5==0)&(cur["Finding Labels"]!="No Finding")).sum()}')
# availability in full NIH
P('\nAvailable in full NIH vs selected:')
fl = full['Finding Labels'].str.split('|')
for x in D5: P(f'  {x:10s} available {fl.map(lambda s: x in s).sum():6d}   in subset {lab.map(lambda s: x in s).sum()}')
# old image-level split overlap
pid = lambda f: set(pd.read_csv(f'{H}/data/NIH/NewDataset2025/{f}')['Image Index'].str.split('_').str[0])
tr, va, te = pid('New_Training2025.csv'), pid('New_Validation2025.csv'), pid('New_Test2025.csv')
P(f'\nSubmitted image-level split: patients train {len(tr)}, val {len(va)}, test {len(te)}')
P(f'  test patients also in train: {len(te&tr)} ({100*len(te&tr)/len(te):.1f}%); also in train or val: {len(te&(tr|va))} ({100*len(te&(tr|va))/len(te):.1f}%)')
n = {f: len(pd.read_csv(f"{H}/data/NIH/NewDataset2025/{f}")) for f in ['New_Training2025.csv','New_Validation2025.csv','New_Test2025.csv']}; P(' ', n)
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
