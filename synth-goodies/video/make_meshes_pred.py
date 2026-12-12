#!/usr/bin/env python
"""Meshes des sous-regions d'une prediction SIAM de region (ex. GM_allen, GM_AssN), pour doc_planche.py.

Les valeurs de la prediction sont les numeros du dataset.json du modele de region ; on maille les labels
L_* (hemisphere gauche) avec le meme lissage que make_meshes.py. Le fichier layer_head.npz (centre de la
scene) est copie depuis un dossier de meshes du meme sujet (meme espace monde).

Lancer (dans ~/synthgen) :
  env -u PYTHONPATH .venv/bin/python video/make_meshes_pred.py --pred <pred_GM_allen.nii.gz> \
     --dataset-json ~/siam_params/siam_model_v04/regions/Dataset7824_reg_GM_allen_P4/*/dataset.json \
     --tissue GM --ref-meshes test_data_synth/video/meshes_Svas_03_r05 --out test_data_synth/video/meshes_pred_GM_allen
"""
import argparse, colorsys, json, os, shutil, sys
import numpy as np
import torch
import torchio as tio
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_meshes as mm

ap = argparse.ArgumentParser()
ap.add_argument('--pred', required=True)
ap.add_argument('--dataset-json', required=True)
ap.add_argument('--tissue', default='GM')
ap.add_argument('--ref-meshes', required=True)
ap.add_argument('--side', default='L_')
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
shutil.copy(os.path.join(a.ref_meshes, 'layer_head.npz'), a.out)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
labels = json.load(open(a.dataset_json))['labels']
im = tio.LabelMap(a.pred)
lab = im.data[0].numpy().astype(np.int32)
affine = im.affine
mm.VOX = float(np.abs(affine[:3, :3]).sum(0).mean())
objs = ndimage.find_objects(lab)
index = {'_meta': dict(pred=os.path.abspath(a.pred), dataset_json=os.path.abspath(a.dataset_json))}
names = [(k, int(v)) for k, v in labels.items() if k.startswith(a.side)]
for i, (nm, v) in enumerate(names):
    if v - 1 >= len(objs) or objs[v - 1] is None:
        print('absent', nm); continue
    bb = objs[v - 1]
    color = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.65, 0.95)
    verts, faces = mm.smooth_mesh(lab[bb] == v, [s.start for s in bb], affine, 1, 1.0, dev)
    if verts is not None and len(faces) > 50:
        mm.save(a.out, f'sub_{a.tissue}_{nm}', verts, faces, index, kind='sub', tissue=a.tissue, region=nm,
                color=color, n_vox=int((lab[bb] == v).sum()), label_num=v)
with open(os.path.join(a.out, 'index.json'), 'w') as fh:
    json.dump(index, fh, indent=1)
print('done', len(index) - 1, 'meshes')
