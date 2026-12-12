"""Test des textures, 2e passe (retours rrr 05/12) : une ligne par proposition, 3 colonnes.
- Ventricules : glass a 3 niveaux de transparence, plexus choroides opaques rouge-violace.
- Crane : marble avec une couleur plus jaune / moins verte + 2 nouvelles textures (porous, ivory).
- Tete : skin et 2 variantes renforcees (skin_strong, skin_wrinkle).
- GM, Cereb, Thal, noyaux : cells + 2 reglages (cells_fine, cells_large).
Lancer depuis ~/synthgen :
  blender -b --factory-startup -P video/texture_test2.py -- --meshes test_data_synth/video/meshes_Svas_03_r05 \
      --out video/doc_explore/texture_test2_Svas_03
"""
import argparse, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_common as bc
import numpy as np
import bpy

SKULL_YELLOW = (0.92, 0.90, 0.70)   # plus jaune, moins vert que COLORS['skull']
CHOROID = (0.85, 0.22, 0.38)        # rouge avec un peu de bleu
# ligne : (titre, couches/sous-regions, colonnes [(titre, texture, strength, couleur ou None)])
ROWSPEC = [
    ('Ventricles', 'ventricles', [('glass 0.5', 'glass', 0.5, None), ('glass 0.75', 'glass', 0.75, None),
                                  ('glass 0.95', 'glass', 0.95, None)]),
    ('Skull', ['layer_skull_L'], [('marble', 'marble', 1.0, SKULL_YELLOW), ('porous', 'porous', 1.0, SKULL_YELLOW),
                                  ('ivory', 'ivory', 1.0, SKULL_YELLOW)]),
    ('Head', ['layer_head_L'], [('skin', 'skin', 1.0, None), ('skin_strong', 'skin_strong', 1.0, None),
                                ('skin_wrinkle', 'skin_wrinkle', 1.0, None)]),
]
for nm, ly in (('GM', 'gm'), ('Cereb', 'cereb'), ('Thal', 'thal'), ('deep_nuclei', 'deep_nuclei')):
    ROWSPEC.append((nm, [f'layer_{ly}_L'], [('cells', 'cells', 1.0, None), ('cells_fine', 'cells_fine', 1.0, None),
                                           ('cells_large', 'cells_large', 1.0, None)]))

ap = argparse.ArgumentParser()
ap.add_argument('--meshes', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--tile', type=int, nargs=2, default=[700, 560])
ap.add_argument('--az', type=float, default=90.0)
ap.add_argument('--elev', type=float, default=10.0)
ap.add_argument('--samples', type=int, default=64)
ap.add_argument('--engine', default='CYCLES')
a = bc.parse_args(ap)
os.makedirs(a.out, exist_ok=True)
from PIL import Image, ImageDraw, ImageFont

W, H = a.tile
tiles = {}
for title, objs, cols in ROWSPEC:
    for ctitle, tex, st, col in cols:
        s = bc.setup_scene((W, H), samples=a.samples, engine=a.engine)
        lib = bc.MeshLib(a.meshes)
        obs = []
        if objs == 'ventricles':  # ventricules en verre + plexus choroides opaques
            for n in sorted(lib.names('sub', tissue='CSF')):
                r = lib.index[n]['region']
                if 'choroid' in r:
                    obs.append(lib.load(n, color=CHOROID))
                elif any(k in r for k in ('ventricle', 'aqueduct')):
                    o = lib.load(n, color=bc.COLORS['ventricles']); bc.apply_texture(o, tex, 1.0, st); obs.append(o)
        else:
            for n in objs:
                ly = n.replace('layer_', '').rsplit('_', 1)[0]
                o = lib.load(n, color=col or bc.COLORS[ly]); bc.apply_texture(o, tex, 1.0, st); obs.append(o)
        if a.engine.startswith('CYCLES'):
            s.cycles.transmission_bounces = 12
        piv, cam = bc.camera_rig()
        piv.rotation_euler = (0, 0, math.radians(a.az))
        ctr, d = bc.fit_visible(s, obs, 1, cam, margin=1.0, elev_deg=a.elev)
        piv.location = tuple(ctr)
        e = math.radians(a.elev)
        cam.location = (0, d * math.cos(e), d * math.sin(e))
        fn = os.path.join(a.out, f'{title}_{ctitle.replace(" ", "_")}.png')
        s.render.filepath = fn
        bpy.ops.render.render(write_still=True)
        tiles[(title, ctitle)] = fn

try:
    tf = ImageFont.load_default(size=30); sf = ImageFont.load_default(size=24)
except TypeError:
    tf = sf = ImageFont.load_default()
LW, TH = 230, 40
sheet = Image.new('RGB', (LW + 3 * W, len(ROWSPEC) * (H + TH)), (20, 20, 26))
dr = ImageDraw.Draw(sheet)
for r, (title, objs, cols) in enumerate(ROWSPEC):
    y = r * (H + TH)
    dr.text((14, y + TH + H // 2 - 15), title, fill=(255, 255, 255), font=tf)
    for c, (ctitle, tex, st, col) in enumerate(cols):
        sheet.paste(Image.open(tiles[(title, ctitle)]).convert('RGB'), (LW + c * W, y + TH))
        dr.text((LW + c * W + 10, y + 8), ctitle, fill=(220, 220, 220), font=sf)
fn = os.path.join(a.out, 'texture_test2.png')
sheet.save(fn)
sheet.save(fn.replace('.png', '.jpg'), quality=90)
print('PLANCHE', fn)
