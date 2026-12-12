#!/usr/bin/env python
"""Image synthetique type T1 (MPRAGE) a partir d'un label full, pour tester SIAM sur un sujet d'entrainement.

torchio : Resample (nearest) a la resolution voulue, RemapLabels label -> classe tissueSynth (CSV),
intensites moyennes fixes par classe, leger flou + bruit.

Lancer (dans ~/synthgen) :
  env -u PYTHONPATH .venv/bin/python video/make_synth_t1.py \
     --label test_data_synth/data/labels_full_r025/Svas_03_label_full_r025.nii.gz \
     --csv labelAllen_v1/vascular/RL_All_label_remap.csv --res 0.5 \
     --out test_data_synth/siam_Svas_03/Svas_03_synthT1_r05.nii.gz
"""
import argparse, os
import numpy as np
import pandas as pd
import torch
import torchio as tio

T1 = {  # intensite moyenne (0-1) par classe tissueSynth_Name
    'background': 0.0, 'CSF': 0.15, 'hypophysis': 0.6, 'cerebellar_deep_nuclei': 0.55, 'Dura': 0.3,
    'vascular': 0.25, 'Muscles': 0.38, 'Fat': 0.92, 'skin_epidermis': 0.55, 'WM': 0.78, 'Eye_ball': 0.12,
    'head_gland': 0.5, 'GM': 0.47, 'Vent_choro': 0.3, 'Cereb': 0.5, 'Thal': 0.63, 'Striatum': 0.55,
    'Pal': 0.68, 'RUs': 0.58, 'Skull': 0.08, 'Skull_diploe': 0.55, 'Skull_mucose': 0.45,
}

ap = argparse.ArgumentParser()
ap.add_argument('--label', required=True)
ap.add_argument('--csv', required=True)
ap.add_argument('--res', type=float, default=0.5)
ap.add_argument('--noise', type=float, default=0.02)
ap.add_argument('--blur', type=float, default=0.5, help='sigma (mm)')
ap.add_argument('--out', required=True)
a = ap.parse_args()

d = pd.read_csv(a.csv)
names = sorted(d.tissueSynth_Name.unique(), key=lambda n: d.loc[d.tissueSynth_Name == n, 'tissueSynth'].iloc[0])
subj = tio.Subject(label=tio.LabelMap(a.label))
subj = tio.Resample(a.res)(subj)
mapping = {int(l): int(t) for l, t in zip(d.label, d.tissueSynth)}
subj = tio.RemapLabels(mapping)(subj)
lab = subj.label.data[0].long()
lut = torch.zeros(int(d.tissueSynth.max()) + 1)
for n in names:
    t = int(d.loc[d.tissueSynth_Name == n, 'tissueSynth'].iloc[0])
    lut[t] = T1.get(n, 0.5)
img = lut[lab][None].float()
im = tio.ScalarImage(tensor=img, affine=subj.label.affine)
s2 = tio.Subject(t1=im)
if a.blur > 0:
    s2 = tio.Blur(std=a.blur)(s2)
x = s2.t1.data
x = x + a.noise * torch.randn_like(x) * (x > 0.01)
s2.t1.set_data((x.clamp(0, 1) * 1000).float())
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
s2.t1.save(a.out)
print('saved', a.out, tuple(s2.t1.shape))
