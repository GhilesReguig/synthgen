#!/usr/bin/env python
"""Concatenation de videos : premiere video (coupee a la fin, + rembobinage optionnel), puis une liste de videos,
avec un fondu (fusion) optionnel entre deux videos : la derniere image disparait pendant que la premiere image de
la video suivante apparait, sur --add_fusion secondes (images fixes inserees, les videos ne sont pas raccourcies).

Exemple (dans renders/sequence_Svas_03_final) :
  env -u PYTHONPATH ~/synthgen/.venv/bin/python merge_video.py -first_video ./sequence.mp4 --rewind=2 \
      --add_video ../explode_final/Skull/explode_Skull.mp4,../explode_final/CSF/explode_CSF.mp4 \
      -add_fusion=1 --cut_first=1.6 -o merged.mp4
"""
import argparse, math
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument('-first_video', '--first_video', required=True, help='premiere video')
ap.add_argument('--cut_first', '-cut_first', type=float, default=0.0, help='secondes coupees a la fin de la 1re video')
ap.add_argument('--rewind', '-rewind', type=float, default=0.0,
                help='rembobinage de la 1re video (apres la coupe) sur N secondes, vitesse lent-rapide-lent ; 0 = aucun')
ap.add_argument('--add_video', '-add_video', default='', help='videos a ajouter, separees par des virgules')
ap.add_argument('-add_fusion', '--add_fusion', type=float, default=0.0,
                help='fondu (secondes) entre la fin d une video et le debut de la suivante ; 0 = coupe franche')
ap.add_argument('--title', '-title', default='',
                help="texte affiche pendant le rembobinage de la 1re video (apparition / disparition en fondu), "
                     "ex. 'From tissue to regions'")
ap.add_argument('--title_size', type=int, default=90, help='taille du texte (pixels)')
ap.add_argument('-o', '--out', default='merged.mp4')
ap.add_argument('--fps', type=float, default=None, help='images/s de sortie (defaut : celle de la 1re video)')
ap.add_argument('--quality', type=int, default=8, help='qualite x264 (0-10)')
a = ap.parse_args()

rd = imageio.get_reader(a.first_video)
meta = rd.get_meta_data()
fps = a.fps or meta['fps']
n_tot = rd.count_frames()
rd.close()
n_keep = max(1, n_tot - int(round(a.cut_first * fps)))
# indices de rembobinage (de la derniere image gardee vers la premiere)
rw_idx = []
if a.rewind > 0:
    u = np.linspace(0, 1, max(2, int(round(a.rewind * fps))))
    u = 0.5 - 0.5 * np.cos(math.pi * u)
    rw_idx = list(np.round((1 - u) * (n_keep - 1)).astype(int))
need = set(rw_idx)

def with_title(img, text, opacity):
    """texte blanc centre (ombre portee), opacite 0..1."""
    if not text or opacity <= 0:
        return img
    im = Image.fromarray(img).convert('RGBA')
    over = Image.new('RGBA', im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(over)
    try:
        font = ImageFont.load_default(size=a.title_size)
    except TypeError:
        font = ImageFont.load_default()
    W, H = im.size
    al = int(255 * opacity)
    dr.text((W / 2 + 3, H / 2 + 3), text, fill=(0, 0, 0, int(al * 0.7)), font=font, anchor='mm')
    dr.text((W / 2, H / 2), text, fill=(255, 255, 255, al), font=font, anchor='mm')
    im.alpha_composite(over)
    return np.asarray(im.convert('RGB'))


wr = imageio.get_writer(a.out, fps=fps, codec='libx264', quality=a.quality, macro_block_size=8)
stored, last = {}, None
nout = 0
for i, f in enumerate(imageio.get_reader(a.first_video)):
    if i >= n_keep:
        break
    wr.append_data(f); nout += 1; last = f
    if i in need:
        stored[i] = f
for k, i in enumerate(rw_idx):
    u = k / max(len(rw_idx) - 1, 1)
    op = min(1.0, u / 0.2, (1 - u) / 0.2)  # titre : fondu sur les 20 % du debut et de la fin du rembobinage
    wr.append_data(with_title(stored[i], a.title, op)); nout += 1
    last = stored[i]
print(f'{a.first_video} : {n_keep}/{n_tot} images gardees, rembobinage {len(rw_idx)} images')

for iv, v in enumerate([x for x in a.add_video.split(',') if x.strip()]):
    r = imageio.get_reader(v.strip())
    first = True
    nv = 0
    for f in r:
        if first and a.add_fusion > 0 and last is not None:
            nf = max(1, int(round(a.add_fusion * fps)))
            if f.shape != last.shape:
                raise SystemExit(f'tailles differentes : {v} {f.shape} vs {last.shape}')
            for k in range(1, nf + 1):  # fondu enchaine entre la derniere image et la premiere de la suivante
                w = k / (nf + 1)
                fr_ = ((1 - w) * last.astype(np.float32) + w * f.astype(np.float32)).astype(np.uint8)
                wr.append_data(fr_)
                nout += 1
        first = False
        wr.append_data(f); nout += 1; nv += 1
        last = f
    r.close()
    print(f'{v} : {nv} images' + (f' (+ fondu {a.add_fusion} s)' if a.add_fusion > 0 else ''))
wr.close()
print(f'{a.out} : {nout} images, {nout / fps:.1f} s a {fps} images/s')
