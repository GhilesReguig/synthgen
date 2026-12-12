#!/usr/bin/env python
"""Label NIfTI (full labels, 0.25 mm) -> surface meshes for the Blender videos.

1. torchio RemapLabels : full label -> "layer code" (couche x cote R/L), couches
   definies a partir des colonnes du CSV (targetReg_Name = tissus du modele m4,
   Name pour dura / vaisseaux / ventricules).
2. Pour chaque couche : mesh complet + mesh moitie R + mesh moitie L.
3. Pour chaque tissu m4 (sauf CSF) : un mesh par sous-region de la moitie gauche
   (labels L_*), pour les videos "explosion".

Lissage : moyenne 2x2x2 (option) + gaussienne (GPU torch) puis marching cubes
(skimage) au niveau 0.5. Sorties : <out>/<nom>.npz (verts en mm monde, faces)
+ <out>/index.json (couleurs, groupes, centres de masse).

Lancer (dans ~/synthgen) :
  env -u PYTHONPATH .venv/bin/python video/make_meshes.py \
     --label test_data_synth/data/labels_full_r025/Svas_03_label_full_r025.nii.gz \
     --csv labelAllen_v1/vascular/RL_All_label_remap.csv \
     --out test_data_synth/video/meshes_Svas_03
"""
import argparse, json, os, time, colorsys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchio as tio
from scipy import ndimage
from skimage.measure import marching_cubes

# --- couches, de l'exterieur vers l'interieur -------------------------------
# key: (selection, couleur RGB, pool, sigma(voxels apres pool))
def layer_rules(d):
    n, reg = d['Name'], d['targetReg_Name']
    has = lambda s: n.str.contains(s, case=False)
    return {
        'head':          (reg.eq('Head') & ~has('vascular_head'), (0.85, 0.66, 0.55), 2, 1.0),
        'vessels_head':  (has('vascular_head'),                  (0.75, 0.05, 0.05), 1, 0.6),
        'skull':         (reg.eq('Skull') & ~has('air'),          (0.93, 0.90, 0.80), 2, 0.8),
        'dura':          (n.isin(['R_Dura', 'L_Dura']),           (0.55, 0.65, 0.95), 2, 0.8),
        'vessels_brain': (has('vascular_brain'),                 (0.80, 0.08, 0.08), 1, 0.6),
        'gm':            (reg.eq('GM'),                           (0.80, 0.55, 0.55), 2, 0.7),
        'wm':            (reg.eq('WM'),                           (0.95, 0.95, 0.92), 2, 0.7),
        'cereb':         (reg.eq('Cereb'),                        (0.85, 0.65, 0.35), 2, 0.7),
        'thal':          (reg.eq('Thal'),                         (0.30, 0.70, 0.40), 1, 1.0),
        'deep_nuclei':   (reg.eq('deep_nuclei'),                  (0.35, 0.55, 0.90), 1, 1.0),
        'ventricles':    (reg.eq('CSF') & (has('ventric') | has('aqueduct') | has('choroid')),
                                                                 (0.40, 0.85, 0.95), 1, 1.0),
    }

VOX = 0.25
SUB_TISSUES = ['Head', 'Skull', 'GM', 'WM', 'Cereb', 'Thal', 'deep_nuclei']  # m4 sauf CSF


def smooth_mesh(mask, offset_vox, affine, pool, sigma, dev):
    """mask: bool crop (numpy). offset_vox: index (0.25 mm) of crop corner."""
    pool = max(1, int(round(pool * 0.25 / VOX)))  # pool defini pour 0.25 mm
    pad = 3 * pool
    m = np.pad(mask, pad).astype(np.float32)
    t = torch.from_numpy(m).to(dev)[None, None]
    if pool > 1:
        t = F.avg_pool3d(t, pool, ceil_mode=True)
    if sigma > 0:
        r = int(np.ceil(3 * sigma))
        x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
        k = torch.exp(-x ** 2 / (2 * sigma ** 2)); k /= k.sum()
        for dim in range(3):
            shape = [1, 1, 1, 1, 1]; shape[2 + dim] = -1
            padd = [0, 0, 0, 0, 0, 0]; padd[2 * (2 - dim)] = r; padd[2 * (2 - dim) + 1] = r
            t = F.conv3d(F.pad(t, padd, mode='replicate'), k.view(shape))
    v = t[0, 0].cpu().numpy()
    del t
    if v.max() < 0.5:
        return None, None
    verts, faces, _, _ = marching_cubes(v, 0.5, allow_degenerate=False)
    # pooled voxel center -> 0.25 mm index
    verts = verts * pool + (pool - 1) / 2.0 - pad + np.asarray(offset_vox)
    world = verts @ affine[:3, :3].T + affine[:3, 3]
    return world.astype(np.float32), faces.astype(np.int32)


def save(out, name, verts, faces, index, **meta):
    np.savez_compressed(os.path.join(out, name + '.npz'), verts=verts, faces=faces)
    index[name] = dict(n_faces=int(len(faces)), centroid=verts.mean(0).tolist(), **meta)
    with open(os.path.join(out, 'index.json'), 'w') as fh:  # ecrit au fur et a mesure
        json.dump(index, fh, indent=1)
    print(f'  {name:45s} {len(faces):8d} faces', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--resample', type=float, default=None, help='taille de voxel (mm) pour tests')
    ap.add_argument('--sub-tissues', nargs='+', default=None,
                    help='tissus pour les sous-regions (defaut : %s ; CSF possible)' % ' '.join(SUB_TISSUES))
    ap.add_argument('--all-labels', action='store_true',
                    help='tous les labels SIAM (air du crane, dura et vaisseaux du CSF) pour les planches de doc')
    ap.add_argument('--skip-sub', action='store_true')
    ap.add_argument('--skip-layers', action='store_true',
                    help='reutilise les layer_*.npz deja calcules (index reconstruit)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    d = pd.read_csv(args.csv)
    t0 = time.time()
    subj = tio.Subject(label=tio.LabelMap(args.label))
    if args.resample:  # tests rapides (ex. 0.5 mm) : reechantillonnage nearest torchio
        subj = tio.Resample(args.resample)(subj)
    affine = subj.label.affine
    global VOX
    VOX = float(np.abs(affine[:3, :3]).sum(0).mean())
    print('loaded', subj.label.shape, time.time() - t0, flush=True)

    rules = layer_rules(d)
    layer_names = list(rules)
    # code = 2*k+1 (R) / 2*k+2 (L); 0 = hors couches
    mapping = {}
    for k, name in enumerate(layer_names):
        sel = rules[name][0]
        for lab, nm in zip(d.loc[sel, 'label'], d.loc[sel, 'Name']):
            mapping[int(lab)] = 2 * k + (2 if nm.startswith('L_') else 1)
    for lab in d['label']:
        mapping.setdefault(int(lab), 0)
    index = {'_meta': dict(label=os.path.abspath(args.label), csv=os.path.abspath(args.csv),
                           layers=layer_names, sub_tissues=SUB_TISSUES)}
    old_index = os.path.join(args.out, 'index.json')
    if os.path.exists(old_index):  # on garde les entrees existantes (sous-regions deja faites)
        index.update({k: v for k, v in json.load(open(old_index)).items() if k != '_meta'})
    if args.skip_layers:
        for name in layer_names:
            for suffix in ('', '_R', '_L'):
                fn = os.path.join(args.out, f'layer_{name}{suffix}.npz')
                if os.path.exists(fn):
                    z = np.load(fn)
                    index[f'layer_{name}{suffix}'] = dict(
                        n_faces=int(len(z['faces'])), centroid=z['verts'].mean(0).tolist(),
                        kind='layer', layer=name, side=suffix.strip('_') or 'RL',
                        color=rules[name][1])
    else:
        layers_and_index(subj, mapping, layer_names, rules, affine, index, args.out, dev)
    with open(os.path.join(args.out, 'index.json'), 'w') as fh:
        json.dump(index, fh, indent=1)
    print('layers done', time.time() - t0, flush=True)
    sub_regions(subj, d, affine, index, args, dev, t0)


def layers_and_index(subj, mapping, layer_names, rules, affine, index, out, dev):
    t0 = time.time()
    layers = tio.RemapLabels(mapping)(subj).label.data[0].numpy().astype(np.int16)
    print('remapped', time.time() - t0, flush=True)

    objs = ndimage.find_objects(layers)
    for k, name in enumerate(layer_names):
        _, color, pool, sigma = rules[name]
        cR, cL = 2 * k + 1, 2 * k + 2
        sl = [s for s in (objs[cR - 1] if cR - 1 < len(objs) else None,
                          objs[cL - 1] if cL - 1 < len(objs) else None) if s is not None]
        if not sl:
            print('empty layer', name); continue
        bb = tuple(slice(min(s[i].start for s in sl), max(s[i].stop for s in sl)) for i in range(3))
        crop = layers[bb]
        off = [s.start for s in bb]
        for suffix, codes in (('', (cR, cL)), ('_R', (cR,)), ('_L', (cL,))):
            v, f = smooth_mesh(np.isin(crop, codes), off, affine, pool, sigma, dev)
            if v is not None:
                save(out, 'layer_' + name + suffix, v, f, index, kind='layer', layer=name,
                     side=suffix.strip('_') or 'RL', color=color)
        torch.cuda.empty_cache()
    del layers


def sub_regions(subj, d, affine, index, args, dev, t0):
    if not args.skip_sub:
        lab = subj.label.data[0].numpy()
        objs = ndimage.find_objects(lab)
        for tissue in (args.sub_tissues or SUB_TISSUES):
            rows = d[(d.targetReg_Name == tissue) & d.Name.str.startswith('L_') &
                     (args.all_labels | ~d.Name.str.contains('air', case=False))]
            if tissue == 'CSF' and not args.all_labels:  # dura et vaisseaux : pas des sous-regions du CSF ici
                rows = rows[~rows.Name.str.contains('Dura|vascular')]
            rows = rows[[l - 1 < len(objs) and objs[l - 1] is not None for l in rows.label]]
            n = len(rows)
            for i, (l, nm) in enumerate(zip(rows.label, rows.Name)):
                bb = objs[l - 1]
                color = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.65, 0.95)
                big = tissue in ('Head', 'Skull') or (bb[0].stop - bb[0].start) * \
                    (bb[1].stop - bb[1].start) * (bb[2].stop - bb[2].start) > 3e7
                pool = 2 if big else 1
                v, f = smooth_mesh(lab[bb] == l, [s.start for s in bb], affine, pool,
                                   0.8 if big else 1.0, dev)
                if v is not None and len(f) > 50:
                    save(args.out, f'sub_{tissue}_{nm}', v, f, index, kind='sub', tissue=tissue,
                         region=nm, color=color, n_vox=int((lab[bb] == l).sum()))
            torch.cuda.empty_cache()
        print('sub-regions done', time.time() - t0, flush=True)

    with open(os.path.join(args.out, 'index.json'), 'w') as fh:
        json.dump(index, fh, indent=1)


if __name__ == '__main__':
    main()
