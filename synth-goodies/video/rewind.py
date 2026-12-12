#!/usr/bin/env python
"""Ajoute un rembobinage a la fin d'un film : coupe les --cut dernieres secondes, puis rejoue tout le film
a l'envers en --rewind secondes (images sous-echantillonnees, vitesse en douceur : lent -> rapide -> lent).

Lancer (dans ~/synthgen) :
  env -u PYTHONPATH .venv/bin/python video/rewind.py -i video/renders/sequence_Svas_03_final/sequence.mp4 \
      -o video/renders/sequence_Svas_03_final/sequence_rewind.mp4 --cut 2 --rewind 3
"""
import argparse, math
import numpy as np
import imageio.v2 as imageio

ap = argparse.ArgumentParser()
ap.add_argument('-i', '--input', required=True)
ap.add_argument('-o', '--output', required=True)
ap.add_argument('--cut', type=float, default=2.0, help='secondes retirees a la fin')
ap.add_argument('--rewind', type=float, default=3.0, help='duree du rembobinage (s)')
ap.add_argument('--ease', action='store_true', default=True, help='vitesse en cloche (lent-rapide-lent)')
ap.add_argument('--linear', dest='ease', action='store_false')
ap.add_argument('--quality', type=int, default=8, help='qualite x264 (imageio, 0-10)')
a = ap.parse_args()

rd = imageio.get_reader(a.input)
fps = rd.get_meta_data()['fps']
frames = [f for f in rd]
rd.close()
n_keep = max(1, len(frames) - int(round(a.cut * fps)))
kept = frames[:n_keep]
n_rw = max(2, int(round(a.rewind * fps)))
u = np.linspace(0, 1, n_rw)
if a.ease:
    u = 0.5 - 0.5 * np.cos(math.pi * u)
idx = np.round((1 - u) * (n_keep - 1)).astype(int)  # de la derniere image gardee vers la premiere
wr = imageio.get_writer(a.output, fps=fps, codec='libx264', quality=a.quality, macro_block_size=8)
for f in kept:
    wr.append_data(f)
for i in idx:
    wr.append_data(kept[i])
wr.close()
print(f'{a.output} : {n_keep} images gardees + {n_rw} de rembobinage ({len(frames)} au depart, {fps} fps)')
