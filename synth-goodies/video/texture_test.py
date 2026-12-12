"""Test des textures (option -texture de doc_explore.py) sur le modele de tissus m4 : pour chaque tissu
(Head, Skull, CSF, GM, WM, Cereb, Thal, deep_nuclei) 3 textures proposees, une vue laterale gauche ;
resume sur une grande planche PNG (une ligne par tissu, une colonne par texture).

Meshes de tissus : couches de make_meshes.py (moitie gauche, training 0.5 mm).
Lancer depuis ~/synthgen :
  blender -b --factory-startup -P video/texture_test.py -- --meshes test_data_synth/video/meshes_Svas_03_r05 \
      --out video/doc_explore/texture_test_Svas_03
"""
import argparse, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_common as bc
import numpy as np
import bpy

# tissu m4 -> (couches, 3 textures proposees)
TISSUES = [
    ('Head', ['head'], ['skin', 'matte', 'velvet']),
    ('Skull', ['skull'], ['bone', 'speckle', 'matte']),
    ('CSF', ['ventricles'], ['glass', 'glossy', 'marble']),
    ('GM', ['gm'], ['noise_bump', 'cells', 'velvet']),
    ('WM', ['wm'], ['fibers', 'glossy', 'noise_bump']),
    ('Cereb', ['cereb'], ['fibers', 'noise_bump', 'cells']),
    ('Thal', ['thal'], ['speckle', 'cells', 'glossy']),
    ('deep_nuclei', ['deep_nuclei'], ['speckle', 'marble', 'glossy']),
]
ap = argparse.ArgumentParser()
ap.add_argument('--meshes', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--side', default='_L')
ap.add_argument('--tile', type=int, nargs=2, default=[700, 560])
ap.add_argument('--az', type=float, default=90.0)
ap.add_argument('--elev', type=float, default=10.0)
ap.add_argument('--samples', type=int, default=48)
ap.add_argument('--engine', default='CYCLES')
ap.add_argument('--texture-scale', type=float, default=1.0)
a = bc.parse_args(ap)
os.makedirs(a.out, exist_ok=True)
from PIL import Image, ImageDraw, ImageFont

W, H = a.tile
tiles = {}
for tname, layers, texs in TISSUES:
    for tex in texs:
        s = bc.setup_scene((W, H), samples=a.samples, engine=a.engine)
        lib = bc.MeshLib(a.meshes)
        obs = []
        for ly in layers:
            nm = f'layer_{ly}{a.side}'
            o = lib.load(nm, color=bc.COLORS[ly])
            bc.apply_texture(o, tex, a.texture_scale)
            obs.append(o)
        piv, cam = bc.camera_rig()
        piv.rotation_euler = (0, 0, math.radians(a.az))
        ctr, d = bc.fit_visible(s, obs, 1, cam, margin=1.0, elev_deg=a.elev)
        piv.location = tuple(ctr)
        e = math.radians(a.elev)
        cam.location = (0, d * math.cos(e), d * math.sin(e))
        fn = os.path.join(a.out, f'{tname}_{tex}.png')
        s.render.filepath = fn
        bpy.ops.render.render(write_still=True)
        tiles[(tname, tex)] = fn
        print('TILE', fn)

try:
    tf = ImageFont.load_default(size=30); sf = ImageFont.load_default(size=24)
except TypeError:
    tf = sf = ImageFont.load_default()
LW, TH = 230, 40
sheet = Image.new('RGB', (LW + 3 * W, len(TISSUES) * (H + TH)), (20, 20, 26))
dr = ImageDraw.Draw(sheet)
for r, (tname, layers, texs) in enumerate(TISSUES):
    y = r * (H + TH)
    dr.text((14, y + TH + H // 2 - 15), tname, fill=(255, 255, 255), font=tf)
    for c, tex in enumerate(texs):
        sheet.paste(Image.open(tiles[(tname, tex)]).convert('RGB'), (LW + c * W, y + TH))
        dr.text((LW + c * W + 10, y + 8), tex, fill=(220, 220, 220), font=sf)
fn = os.path.join(a.out, 'texture_test.png')
sheet.save(fn)
print('PLANCHE', fn)
