"""Planche du plan sequence (fondu + ouverture) : une ligne par couche qui disparait, 10 vues par ligne.

Pour chaque couche : la moitie droite (labels R_) bascule de 90 deg vers la droite autour d'un axe
antero-posterieur (pivot dans le cou), pendant que la moitie gauche reste en place et passe a une
transparence totale. Une fois le crane couche, coupure du cou (z du haut des vertebres) : les moities deja
couchees sont rapprochees, le pivot remonte et la camera se recadre (zoom). Thalamus et noyaux gris
s'ouvrent ensemble ; les ventricules (verre) restent a la fin.
Dans une ligne, la colonne k (k = 0..n-1) montre l'avancement t = k/(n-1) et la camera a l'azimut
k * 360/n (0 -> 360 - 360/n).

Textures retenues (rrr, 05/12) : ventricules glass 0.75, crane ivory, tete skin_strong, GM cells_large,
cervelet cells, thalamus et noyaux cells_fine.

Lancer depuis ~/synthgen :
  blender -b --factory-startup -P video/sequence_planche.py -- --meshes test_data_synth/video/meshes_Svas_03_r05 \
      --out video/doc_explore/sequence_Svas_03
"""
import argparse, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_common as bc
import numpy as np
import bpy

# etapes : (titre, [(couche, alpha, texture, strength)])
STAGES = [
    ('Head', [('head', 1.0, 'skin_strong', 1.0)]),
    ('Skull + vessels', [('skull', 1.0, 'ivory', 1.0), ('vessels_head', 1.0, 'none', 1.0)]),
    ('Dura + vessels', [('dura', 0.35, 'none', 1.0), ('vessels_brain', 1.0, 'none', 1.0)]),
    ('GM', [('gm', 1.0, 'cells_large', 1.0)]),
    ('WM', [('wm', 1.0, 'none', 1.0)]),
    ('Cerebellum', [('cereb', 1.0, 'cells', 1.0)]),
    ('Thalamus + deep nuclei', [('thal', 1.0, 'cells_fine', 1.0), ('deep_nuclei', 1.0, 'cells_fine', 1.0)]),
]
FINAL = ('Ventricles', [('ventricles', 1.0, 'glass', 0.75)])
CUT_AFTER = 1  # coupure du cou une fois le crane couche (desactivee par --no-cut)

ap = argparse.ArgumentParser()
ap.add_argument('--meshes', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--nviews', type=int, default=7)
ap.add_argument('--vent-glass', type=float, default=0.75,
                help='transparence (transmission) des ventricules / CSF : 0 opaque -> 1 verre totalement transparent')
ap.add_argument('--vent-alpha', type=float, default=1.0, help='alpha des ventricules (< 1 : en plus, transparence dither)')
ap.add_argument('--dura-alpha', type=float, default=0.35, help='alpha de la dura')
ap.add_argument('--az-path', type=float, nargs='+', default=[0.0, 30.0],
                help="parcours en azimut : 'c A' -> lignes impaires c+A -> c-A, lignes paires retour ; "
                     "'c A c' -> aller-retour c+A -> c-A -> c+A sur chaque ligne ; 'full' : --az-path 0 360 1")
ap.add_argument('--continue-after', type=int, default=2,
                help="apres cette ligne (2 = dura/CSF, GM visible) la camera continue a tourner dans le meme sens "
                     "a la meme vitesse au lieu de faire l'aller-retour (-1 : jamais)")
ap.add_argument('--video', action='store_true', help='film mp4 au lieu de la planche')
ap.add_argument('--sec-per-stage', type=float, default=3.2)
ap.add_argument('--reverse-at', type=int, default=5, help='ligne ou la rotation change de sens une derniere fois (5 = cervelet ; -1 : jamais)')
ap.add_argument('--zoom-final', action='store_true', default=True, help='derniere sequence : cadrage sur les ventricules')
ap.add_argument('--fps', type=int, default=30)
ap.add_argument('--no-end-front', dest='end_front', action='store_false',
                help='ne pas couper la derniere sequence sur la vue de face des ventricules')
ap.add_argument('--preview', action='store_true',
                help='apercu rapide pour regler le cadrage : EEVEE 640x360, 4 echantillons, 10 images/s, sans texture')
ap.add_argument('--no-texture', action='store_true')
ap.add_argument('--smooth', type=int, default=31, help='lissage du cadrage (frames)')
ap.add_argument('--tile', type=int, nargs=2, default=[480, 380])
ap.add_argument('--elev', type=float, default=20.0)
ap.add_argument('--angle', type=float, default=90.0)
ap.add_argument('--samples', type=int, default=32)
ap.add_argument('--engine', default='CYCLES')
ap.add_argument('--margin', type=float, default=1.0)
ap.add_argument('--z-cut', type=float, default=None)
ap.add_argument('--no-cut', action='store_true', default=True, help='pas de coupure du cou (defaut, deplacement plus grand)')
ap.add_argument('--cut', dest='no_cut', action='store_false', help='coupure du cou apres le crane')
ap.add_argument('--zoom-in', type=float, default=0.0, help='duree (s) du zoom avant en debut de ligne ; 0 = zoom lent sur toute la ligne')
ap.add_argument('--zoom-steps', type=float, nargs='+', default=[0.9, 0.9, 0.9, 0.9, 0.72, 0.85, 0.85],
                help='facteur de distance applique au debut de chaque ligne a partir de la 2e (crane, dura, GM, WM, '
                     'cervelet, thal+noyaux, ventricules) : < 1 = zoom avant, cumulatif')
ap.add_argument('--zoom-tight-from', type=int, default=5,
                help='a partir de cette ligne (5 = cervelet) le cadrage reste serre sur les structures debout')
ap.add_argument('--zoom-out-max', type=float, nargs=2, default=[1.0, 0.3],
                help="part du recul (cadrage de tout) en fin de ligne : avant / apres --zoom-tight-from")
a = bc.parse_args(ap)
if a.preview:
    a.engine, a.samples, a.tile, a.fps, a.no_texture = 'EEVEE', 4, [640, 360], 10, True
    a.smooth = max(1, a.smooth // 3)
STAGES[2] = ('Dura + vessels', [('dura', a.dura_alpha, 'none', 1.0), ('vessels_brain', 1.0, 'none', 1.0)])
FINAL = ('Ventricles', [('ventricles', a.vent_alpha, 'glass', min(a.vent_glass, 0.999))])
if a.no_cut:
    CUT_AFTER = -1
os.makedirs(a.out, exist_ok=True)
from PIL import Image, ImageDraw, ImageFont

W, H = a.tile
s = bc.setup_scene((W, H), samples=a.samples, engine=a.engine)
if a.engine.startswith('CYCLES'):
    s.cycles.transmission_bounces = 12
    s.cycles.transparent_max_bounces = 32
lib = bc.MeshLib(a.meshes)
S = bc.SCALE
hz = np.load(os.path.join(a.meshes, 'layer_head.npz'))['verts']
head_lo = (hz.min(0) - lib.center) * S
wz = np.load(os.path.join(a.meshes, 'layer_wm.npz'))['verts']
y_c = float(((wz.min(0) + wz.max(0)) / 2 - lib.center)[1] * S)
_vf = os.path.join(a.meshes, 'sub_Skull_L_Vertebra.npz')
z_cut_mm = a.z_cut if a.z_cut is not None else (float(np.load(_vf)['verts'][:, 2].max()) if os.path.exists(_vf)
                                                 else float(hz[:, 2].min() + 0.3 * np.ptp(hz[:, 2])))
z_cut = (z_cut_mm - lib.center[2]) * S
pivot1 = np.array([0.0, y_c, head_lo[2]])
pivot2 = np.array([0.0, y_c, z_cut])
dz = float(pivot2[2] - pivot1[2])

allst = STAGES + [FINAL]
layers = []  # par etape : liste de dict(full=(L, R objets), cut=(L, R), alpha)
for k, (title, lys) in enumerate(allst):
    hinge = bpy.data.objects.new(f'hinge_{k}', None); s.collection.objects.link(hinge)
    # couches ouvertes apres la coupure : charniere directement au pivot haut (ne bouge jamais)
    hinge.location = tuple(pivot1 if k <= CUT_AFTER else pivot2); bpy.context.view_layer.update()
    st = dict(hinge=hinge, items=[])
    for ly, alpha, tex, strg in lys:
        it = dict(alpha=alpha)
        for side in ('L', 'R'):
            nm = f'layer_{ly}_{side}'
            if nm not in lib.index:
                continue
            par = hinge if side == 'R' else None
            o = lib.load(nm, color=bc.COLORS[ly], alpha=alpha, parent=par)
            oc = lib.load(nm, color=bc.COLORS[ly], alpha=alpha, parent=par, zcut=z_cut, obj_name=nm + '_cut')
            for ob in (o, oc):
                if ob is not None:
                    bc.apply_texture(ob, 'none' if a.no_texture and tex != 'glass' else tex, 1.0, strg)
            it[side] = (o, oc)
        st['items'].append(it)
    layers.append(st)
piv, cam = bc.camera_rig()


def ease(t):
    return 0.5 - 0.5 * math.cos(math.pi * min(max(t, 0.0), 1.0))


def set_state(stage, t):
    """stage : indice de la couche qui disparait ; t : avancement 0..1."""
    cut = CUT_AFTER >= 0 and stage > CUT_AFTER
    vis = []
    for k, st in enumerate(layers):
        hinge = st['hinge']
        if k < stage:
            rot, aL = 1.0, 0.0
        elif k == stage:
            rot, aL = ease(t), 1.0 - ease(t)
        else:
            rot, aL = 0.0, 1.0
        if k == len(layers) - 1:  # ventricules : restent entiers
            rot, aL = 0.0, 1.0
        hinge.rotation_euler = (0, math.radians(a.angle * rot), 0)
        if k <= CUT_AFTER:  # moities couchees avant la coupure : rapprochees apres (cavites coherentes)
            hinge.location = tuple(pivot1 + np.array([-dz, 0, dz])) if cut else tuple(pivot1)
        for it in st['items']:
            for side in ('L', 'R'):
                if side not in it:
                    continue
                o, oc = it[side]
                use, other = (oc, o) if (cut and oc is not None) else (o, oc)
                if other is not None:
                    other.hide_render = other.hide_viewport = True
                alpha = it['alpha'] * (aL if side == 'L' else 1.0)
                use.hide_render = use.hide_viewport = alpha <= 0.001
                bc.alpha_socket(use).default_value = alpha
                if not use.hide_render:
                    vis.append(use)
    bpy.context.view_layer.update()
    return vis


rows = [(i, title) for i, (title, _) in enumerate(STAGES)] + [(len(STAGES), FINAL[0])]


def az_of(r, c, u=None):
    """azimut de la colonne c de la ligne r (ou de l'avancement u dans la ligne) selon --az-path."""
    n = max(a.nviews - 1, 1)
    u = c / n if u is None else u
    ca = a.continue_after
    ra = a.reverse_at
    if ra >= 0 and r >= ra and ca >= 0 and ra > ca and len(a.az_path) == 2:  # dernier changement de sens
        ctr, amp = a.az_path
        sgn = 1 if ca % 2 == 0 else -1
        start = (ctr - sgn * amp) - sgn * 2 * amp * (ra - ca - 1)  # azimut atteint au debut de la ligne ra
        return start + sgn * 2 * amp * ((r - ra) + u)
    if ca >= 0 and r > ca and len(a.az_path) == 2:  # rotation continue dans le meme sens apres la ligne ca
        ctr, amp = a.az_path
        sgn = 1 if ca % 2 == 0 else -1
        end = ctr - sgn * amp                      # azimut a la fin de la ligne ca
        return end - sgn * 2 * amp * ((r - ca - 1) + u)
    if len(a.az_path) == 3 and a.az_path[2] == 1 and a.az_path[1] == 360:  # tour complet
        return a.az_path[0] + c * 360.0 / a.nviews
    ctr, amp = a.az_path[0], a.az_path[1]
    if len(a.az_path) >= 3:  # aller-retour sur la ligne
        v = 1 - 4 * u if u <= 0.5 else -1 + 4 * (u - 0.5)  # +1 -> -1 -> +1
        return ctr + amp * v
    sgn = 1 if r % 2 == 0 else -1  # ligne 1 (r=0) : c+A -> c-A ; ligne 2 : retour
    return ctr + sgn * amp * (1 - 2 * u)

if a.video:
    # timeline : chaque ligne dure sec_per_stage ; t et azimut continus ; cadrage pre-calcule puis lisse
    fps, nps = a.fps, int(round(a.fps * a.sec_per_stage))
    plan = []
    for r, (stage, title) in enumerate(rows):
        for f in range(nps):
            u = f / max(nps - 1, 1)
            plan.append((stage, u if stage < len(STAGES) else 1.0, az_of(r, 0, u)))
    if a.end_front:  # derniere sequence : s'arrete pile sur la vue de face (azimut multiple de 360)
        i0 = len(plan) - nps
        dist = [abs(((plan[i][2] + 180) % 360) - 180) for i in range(i0 + nps // 4, len(plan))]
        iend = i0 + nps // 4 + int(np.argmin(dist))
        plan = plan[:iend + 1]
        print('fin sur la vue de face : az', plan[-1][2], 'frame', len(plan))
    # cadrage : 'all' = tout ce qui est visible (moities couchees comprises), 'focus' = structures debout
    # (couche courante et suivantes ; ventricules seuls a la fin). Debut de ligne : zoom avant (--zoom-in s)
    # vers 'focus', puis recul progressif vers 'all' (part max --zoom-out-max) pendant que la moitie se couche.
    vent = {it[side][j] for it in layers[-1]['items'] for side in ('L', 'R') if side in it for j in (0, 1)} - {None}
    standing = [set(o for it in st['items'] for side in ('L', 'R') if side in it for o in it[side] if o is not None)
                for st in layers]
    FA, FF = [], []
    for stage, tt, az in plan:
        vis = set_state(stage, tt)
        piv.rotation_euler = (0, 0, math.radians(az))
        FA.append(bc.fit_visible(s, vis, 1, cam, margin=a.margin, elev_deg=a.elev))
        foc = set().union(*standing[stage:]) if stage < len(STAGES) else vent
        fv = [o for o in vis if o in foc] or vis
        FF.append(bc.fit_visible(s, fv, 1, cam, margin=a.margin, elev_deg=a.elev))
    sm = lambda x: 0.5 - 0.5 * math.cos(math.pi * min(max(x, 0.0), 1.0))
    # ligne 1 : cadrage de tout (recul tete -> crane couche). Lignes suivantes : zoom avant cumulatif,
    # distance multipliee par zoom_steps[r] pendant la 1re seconde de la ligne r (jamais de recul),
    # centre qui suit les structures encore debout.
    C, D = [], []
    nz = max(1, int(round(a.zoom_in * fps)))
    steps = list(a.zoom_steps) + [a.zoom_steps[-1]] * len(rows)
    dcur = None
    for i, (stage, tt, az) in enumerate(plan):
        r, f = divmod(i, nps)
        if r == 0:
            c, d = np.asarray(FA[i][0]), FA[i][1]
            dcur = d
        else:
            if f == 0:
                d_from = dcur
                d_to = dcur * steps[r - 1]
                c_from = C[-1]
            w = sm(f / max(nps - 1, 1)) if a.zoom_in <= 0 else (sm(f / nz) if f < nz else 1.0)
            d = (1 - w) * d_from + w * d_to
            c = (1 - w) * c_from + w * np.asarray(FF[i][0])
            if f == nps - 1:
                dcur = d_to
        C.append(np.asarray(c)); D.append(d)
    C = np.array(C); D = np.array(D)
    k = max(1, a.smooth) | 1
    ker = np.ones(k) / k
    pad = lambda x: np.concatenate([np.repeat(x[:1], k // 2, 0), x, np.repeat(x[-1:], k // 2, 0)])
    Cs = np.stack([np.convolve(pad(C[:, i]), ker, 'valid') for i in range(3)], 1)
    Ds = np.convolve(pad(D), ker, 'valid')
    def on_frame(scene, *args):
        i = min(max(scene.frame_current - 1, 0), len(plan) - 1)
        stage, tt, az = plan[i]
        set_state(stage, tt)
        piv.rotation_euler = (0, 0, math.radians(az))
        piv.location = tuple(Cs[i])
        e = math.radians(a.elev)
        cam.location = (0, Ds[i] * math.cos(e), Ds[i] * math.sin(e))

    bpy.app.handlers.frame_change_pre.append(on_frame)
    bc.set_output(s, a.out, 'sequence', len(plan))
    s.render.fps = fps
    s.render.film_transparent = False
    bc.write_provenance(a.out, [os.path.abspath(__file__), bc.__file__])
    bpy.ops.render.render(animation=True)
    import glob as _g
    for f_ in _g.glob(os.path.join(a.out, 'sequence_*.mp4')):
        os.replace(f_, os.path.join(a.out, 'sequence.mp4'))
    print('VIDEO', os.path.join(a.out, 'sequence.mp4'), len(plan), 'frames')
    sys.exit(0)

tiles = {}
for r, (stage, title) in enumerate(rows):
    for c in range(a.nviews):
        t = c / max(a.nviews - 1, 1) if stage < len(STAGES) else 1.0
        az = az_of(r, c)
        vis = set_state(stage, t)
        piv.rotation_euler = (0, 0, math.radians(az))
        ctr, d = bc.fit_visible(s, vis, 1, cam, margin=a.margin, elev_deg=a.elev)
        piv.location = tuple(ctr)
        e = math.radians(a.elev)
        cam.location = (0, d * math.cos(e), d * math.sin(e))
        fn = os.path.join(a.out, f'r{r}_c{c}.png')
        s.render.filepath = fn
        bpy.ops.render.render(write_still=True)
        tiles[(r, c)] = (fn, az, t)
    print('LIGNE', r, title)

try:
    tf = ImageFont.load_default(size=26); sf = ImageFont.load_default(size=18)
except TypeError:
    tf = sf = ImageFont.load_default()
LW, TH = 240, 30
sheet = Image.new('RGB', (LW + a.nviews * W, len(rows) * (H + TH)), (20, 20, 26))
dr = ImageDraw.Draw(sheet)
for r, (stage, title) in enumerate(rows):
    y = r * (H + TH)
    dr.text((12, y + TH + H // 2 - 13), title, fill=(255, 255, 255), font=tf)
    for c in range(a.nviews):
        fn, az, t = tiles[(r, c)]
        sheet.paste(Image.open(fn).convert('RGB'), (LW + c * W, y + TH))
        dr.text((LW + c * W + 8, y + 6), f'az {az:.0f}   t {t:.2f}', fill=(200, 200, 200), font=sf)
        os.remove(fn)
fn = os.path.join(a.out, 'sequence_planche.png')
sheet.save(fn)
sheet.save(fn.replace('.png', '.jpg'), quality=88)
print('PLANCHE', fn)
