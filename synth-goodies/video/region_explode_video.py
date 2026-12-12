"""Videos d'explosion des sous-regions, une video independante par region (suite du film des tissus).

Pour chaque region : les sous-regions (hemisphere gauche) s'ecartent puis se retractent pendant que l'ensemble
tourne sur lui-meme (un seul sens, un tour), camera fixe. Couleurs = celles des planches de doc.
  Skull        : explosion simple (x0.25)
  GM           : 2 temps, lobes (x0.8) puis regions dans le lobe (x0.4), sans hippocampe / amygdale
  WM           : le mesh WM (18) glisse sur la gauche en 1 s ; les autres sous-regions explosent a droite ;
                 les deux objets tournent au meme rythme, camera fixe entre les deux
  CSF          : le bloc CSF + dura + vaisseaux (transparent, couleurs du film des tissus) glisse a gauche ;
                 ventricules + plexus choroides tournent et explosent a droite
  subcortical  : 2 temps, groupes striatum (+ claustrum ...) / thalamus / hippocampe-amygdale / SN-STN-RU (x0.8)
                 puis sous-regions (x0.2)
  Cereb        : explosion simple (x0.7)

Lancer depuis ~/synthgen (apercu rapide : --preview ; final : --engine CYCLES --samples 128 --tile 1920 1080 --fps 30) :
  DISPLAY=:1 blender -b --factory-startup -P video/region_explode_video.py -- \
      --meshes test_data_synth/video/meshes_Svas_03_r05 --set GM --out video/renders/explode_GM_Svas_03 --preview
"""
import argparse, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_common as bc
import region_colors as rc
import numpy as np
import bpy
from mathutils import Vector

ap = argparse.ArgumentParser()
ap.add_argument('--meshes', required=True)
ap.add_argument('--set', required=True, choices=['Skull', 'GM', 'WM', 'CSF', 'subcortical', 'Cereb'])
ap.add_argument('--out', required=True)
ap.add_argument('--csv', default=os.path.expanduser('~/SIAM/SIAMpred/vascular_All_label_remaps.csv'))
ap.add_argument('--fps', type=int, default=8)
ap.add_argument('--hold', type=float, default=0.3, help='pause au debut et a la fin (s)')
ap.add_argument('--explode', type=float, default=2.0, help='duree de l extension a vue fixe (s) ; 2 temps : total')
ap.add_argument('--explode-groups', type=float, default=None, help='2 temps : duree de la 1re extension (groupes)')
ap.add_argument('--explode-regions', type=float, default=None, help='2 temps : duree de la 2e extension (regions)')
ap.add_argument('--sep', type=float, default=None,
                help='WM/CSF : ecartement final des blocs (distance entre centres / somme des demi-largeurs)')
ap.add_argument('-rotation-time', '--rotation-time', '--rotate', dest='rotate', type=float, default=4.0,
                help='duree de la phase de rotation (s), apres l extension')
ap.add_argument('--rotation-acceleration', type=float, default=None,
                help='vitesse de rotation par tiers : lent / x ACC / lent (ex. 1.2 = 2e tiers 1.2 fois plus rapide), '
                     'duree totale = --rotation-time ; sans cette option : demarrage et arret en douceur')
ap.add_argument('--retract', type=float, default=2.0, help='contraction a vue fixe apres la rotation (s)')
ap.add_argument('--retract-frac', type=float, default=0.0, help='(option) contraction pendant cette fin de rotation')
ap.add_argument('--vent-glass', type=float, default=0.9, help='transparence verre des ventricules / CSF')
ap.add_argument('-final', '--final', action='store_true',
                help='rendu final, comme le film des tissus : Cycles, 128 echantillons, 1920x1080, 30 images/s')
ap.add_argument('--slide', type=float, default=1.0, help='WM/CSF : duree du glissement du bloc a gauche (s)')
ap.add_argument('--turns', type=float, default=0.5, help='tours de rotation pendant la phase de rotation (0.5 = 180 deg)')
ap.add_argument('--factor', type=float, default=None, help='explosion simple (defaut selon la region)')
ap.add_argument('--group-factor', type=float, default=0.8, help='2 temps : amplitude de la 1re extension (groupes)')
ap.add_argument('--region-factor', type=float, default=None, help='2 temps : amplitude de la 2e extension (regions)')
ap.add_argument('--az', type=float, default=90.0, help='azimut de la camera fixe (90 = gauche)')
ap.add_argument('--elev', type=float, default=15.0)
ap.add_argument('--margin', type=float, default=1.0)
ap.add_argument('--engine', default='CYCLES')
ap.add_argument('--samples', type=int, default=64)
ap.add_argument('--tile', type=int, nargs=2, default=[1280, 720])
ap.add_argument('--preview', action='store_true', help='EEVEE 640x360, 8 echantillons')
a = bc.parse_args(ap)
if a.preview:
    a.engine, a.samples, a.tile = 'EEVEE', 8, [640, 360]
if a.final:
    a.engine, a.samples, a.tile, a.fps = 'CYCLES', 128, [1920, 1080], 30
os.makedirs(a.out, exist_ok=True)
rc.lobes_from_csv(a.csv)

FACTOR = {'Skull': 0.25, 'WM': 0.25, 'CSF': 0.12, 'Cereb': 0.7}
SEP = {'WM': 0.9, 'CSF': 1.05, 'Skull': 1.0}
if a.sep is None:
    a.sep = SEP.get(a.set, 1.0)
REGION_FACTOR = {'GM': 0.4, 'subcortical': 0.2}
TWO_STAGE = a.set in ('GM', 'subcortical')
fac1 = a.factor if a.factor is not None else FACTOR.get(a.set, 0.5)
facr = a.region_factor if a.region_factor is not None else REGION_FACTOR.get(a.set, 0.3)

s = bc.setup_scene(tuple(a.tile), samples=a.samples, engine=a.engine)
if a.engine.startswith('CYCLES'):
    s.cycles.transparent_max_bounces = 32
lib = bc.MeshLib(a.meshes)
S = bc.SCALE


def subs(tissue):
    return sorted(lib.names('sub', tissue=tissue))


def reg(n):
    return lib.index[n]['region'][2:]


# ---- selection des sous-regions (groupe A = explose, bloc B = glisse a gauche) ----
blocks = []   # [(noms, sens)] : sens +1 = vers la gauche de l'ecran, -1 = vers la droite
dirA = 0.0    # deplacement du groupe qui explose (WM : vers la droite)
HEAD_LEFT = ['skin_epidermis', 'vascular_head']                                                 # vue 1 (gauche)
HEAD_RIGHT = ['BodyOther', 'Muscles_Superior', 'CSF_head', 'Dura_head', 'WM_head',
              'Eye_ball', 'Eye_muscle', 'nerve_II_optic']                                        # vue 3 (droite)
if a.set == 'GM':   # GM sans hippocampe / amygdale + cervelet comme un groupe de plus
    namesA = [n for n in subs('GM') if rc.region_group('GM', reg(n), (.8, .8, .8))[0] not in ('hippo', 'amygdala')]
    namesA += subs('Cereb')
elif a.set == 'Skull':  # crane au centre (explose) ; tete en deux blocs fixes a gauche / a droite
    namesA = subs('Skull')
    blocks = [([n for n in subs('Head') if reg(n) in HEAD_LEFT], +1),
              ([n for n in subs('Head') if reg(n) in HEAD_RIGHT], -1)]
elif a.set == 'WM':
    namesA = [n for n in subs('WM') if reg(n) != 'WM']
    blocks = [([n for n in subs('WM') if reg(n) == 'WM'], +1)]   # mesh WM a gauche, le reste a droite
    dirA = -1.0
elif a.set == 'CSF':
    namesA = [n for n in subs('CSF') if any(k in reg(n) for k in ('ventric', 'aqueduct', 'choroid'))]
    rest = [n for n in subs('CSF') if n not in namesA]
    blocks = [([n for n in rest if reg(n) == 'CSF'], +1),                 # CSF a gauche
              ([n for n in rest if reg(n) in ('Dura', 'vascular_brain')], -1)]  # dura + vaisseaux a droite
elif a.set == 'subcortical':
    ha = [n for n in subs('GM') if rc.region_group('GM', reg(n), (.8, .8, .8))[0] in ('hippo', 'amygdala')]
    namesA = subs('deep_nuclei') + [n for n in subs('Thal') if reg(n) != 'thalamus'] + ha
else:
    namesA = subs(a.set)


def group_of(n):
    t, r = lib.index[n]['tissue'], reg(n)
    if a.set == 'GM' and t == 'Cereb':
        return 'cerebellum'
    if a.set == 'subcortical':
        if t == 'Thal':
            return 'thalamus'
        if t == 'GM':
            return rc.region_group('GM', r, (.8, .8, .8))[0]  # hippocampe / amygdale : groupes distincts
        if r in ('STN', 'RU', 'SN'):
            return 'stn_ru_sn'
        return 'striatum'
    return rc.region_group(t, r, (.8, .8, .8))[0]


# ---- couleurs (planches de doc) ----
def colors_for(names):
    tis = [lib.index[n]['tissue'] for n in names]
    rg = [reg(n) for n in names]
    cs = (np.array([lib.index[n]['centroid'] for n in names]) - lib.center) * S
    w = np.array([lib.index[n]['n_vox'] for n in names], float)
    base = bc.COLORS.get({'GM': 'gm', 'WM': 'wm', 'Cereb': 'cereb', 'Thal': 'thal', 'deep_nuclei': 'deep_nuclei',
                          'CSF': 'ventricles', 'Skull': 'skull'}.get(tis[0], 'gm'))
    if a.set == 'GM':
        cols, _ = rc.assign_colors(tis, rg, cs, w, base, None, spread=0.14, hue_jit=0.035)
    else:
        cols, groups = rc.assign_colors(tis, rg, cs, w, base, None)
        if len(set(groups)) == 1 and rc.region_group(tis[0], rg[0], base)[2] in ('shade', 'radial'):
            cols = rc.spread_colors(rc.region_group(tis[0], rg[0], base)[1], cs, w)
    return cols


colsA = colors_for(namesA)
# style des blocs : region -> (couleur, alpha, texture, strength) ; textures = choix du film des tissus
WMc, SKIN = bc.COLORS['wm'], bc.COLORS['head']
B_STYLE = {'CSF': ((0.74, 0.52, 0.86), 0.35, 'glass', a.vent_glass), 'Dura': (bc.COLORS['dura'], 0.2, 'none', 1.0),
           'vascular_brain': (bc.COLORS['vessels_brain'], 1.0, 'none', 1.0), 'WM': (WMc, 1.0, 'none', 1.0),
           'skin_epidermis': (SKIN, 0.3, 'skin_strong', 1.0), 'Eye_ball': ((0.55, 0.78, 1.0), 1.0, 'glass', a.vent_glass),
           'Eye_muscle': ((0.98, 0.6, 0.48), 0.2, 'fibers', 1.0), 'nerve_II_optic': (WMc, 1.0, 'none', 1.0),
           'vascular_head': (bc.COLORS['vessels_head'], 1.0, 'none', 1.0), 'BodyOther': ((0.93, 0.72, 0.66), 1.0, 'cells_fine', 1.0),
           'Muscles_Superior': ((0.84, 0.52, 0.50), 1.0, 'cells_fine', 1.0), 'CSF_head': ((0.74, 0.52, 0.86), 0.5, 'glass', a.vent_glass),
           'Dura_head': (bc.COLORS['dura'], 0.3, 'none', 1.0), 'WM_head': (WMc, 1.0, 'none', 1.0)}
TEXA = {'GM': 'cells_large', 'Cereb': 'cells', 'Thal': 'cells_fine', 'deep_nuclei': 'cells_fine', 'Skull': 'ivory',
        'WM': 'none'}

# ---- objets : racine A (rotation autour de son centre) et racine B (bloc) ----
cA = (np.array([lib.index[n]['centroid'] for n in namesA]) - lib.center) * S
wA = np.array([lib.index[n]['n_vox'] for n in namesA], float)
CA = (cA * wA[:, None]).sum(0) / wA.sum()
rootA = bpy.data.objects.new('rootA', None); s.collection.objects.link(rootA)
rootA.location = tuple(CA); bpy.context.view_layer.update()
obsA = [lib.load(n, color=c, parent=rootA) for n, c in zip(namesA, colsA)]
for n, o in zip(namesA, obsA):
    t_, r_ = lib.index[n]['tissue'], reg(n)
    if t_ == 'CSF':
        if 'choroid' not in r_:
            bc.apply_texture(o, 'glass', 1.0, min(a.vent_glass, 0.999))
    elif a.set == 'subcortical':
        bc.apply_texture(o, 'cells_fine')
    else:
        bc.apply_texture(o, TEXA.get(t_, 'none'))
P0 = np.array([tuple(o.location) for o in obsA])  # positions locales (relatives a rootA)
groupsA = [group_of(n) for n in namesA]
Cg = np.zeros_like(P0)
for g in set(groupsA):
    idx = [i for i, gg in enumerate(groupsA) if gg == g]
    Cg[idx] = (P0[idx] * wA[idx, None]).sum(0) / wA[idx].sum()
Cloc = (P0 * wA[:, None]).sum(0) / wA.sum()
roots, obsB = [], []   # blocs : (racine, centre initial, sens)
for k, (bn, sens) in enumerate(blocks):
    if not bn:
        continue
    cB = (np.array([lib.index[n]['centroid'] for n in bn]) - lib.center) * S
    wB = np.array([lib.index[n]['n_vox'] for n in bn], float)
    CB = (cB * wB[:, None]).sum(0) / wB.sum()
    rt = bpy.data.objects.new(f'rootB{k}', None); s.collection.objects.link(rt)
    rt.location = tuple(CB); bpy.context.view_layer.update()
    ob_k = []
    for n in bn:
        r = reg(n)
        col, al, tex, st = B_STYLE.get(r, ((0.8, 0.8, 0.8), 0.4, 'none', 1.0))
        o = lib.load(n, color=col, alpha=al, parent=rt)
        bc.apply_texture(o, tex, 1.0, min(st, 0.999) if tex == 'glass' else st)
        ob_k.append(o)
    obsB += ob_k
    roots.append([rt, np.array(CB), sens, ob_k, 0.0])
blockB = bool(roots)

# ---- timeline ----
fps = a.fps
segs = [('hold', a.hold)]
if blockB:
    segs.append(('slide', a.slide))
if TWO_STAGE:  # extension a vue fixe : groupes puis regions (total --explode par defaut)
    segs += [('groups', a.explode_groups or a.explode / 2), ('regions', a.explode_regions or a.explode / 2)]
else:
    segs.append(('explode', a.explode))
segs += [('rotate', a.rotate), ('retract', a.retract), ('hold2', a.hold)]
T = sum(d for _, d in segs)
nf = int(round(T * fps)) + 1
sm = lambda x: 0.5 - 0.5 * math.cos(math.pi * min(max(x, 0.0), 1.0))

piv, cam = bc.camera_rig()
piv.rotation_euler = (0, 0, math.radians(a.az))
e = math.radians(a.elev)
cam.location = (0, 10 * math.cos(e), 10 * math.sin(e))
bpy.context.view_layer.update()
left = cam.matrix_world.to_3x3() @ Vector((-1, 0, 0)); left.z = 0; left.normalize()
left = np.array(left)


def state(time):
    """(fg, fr, slide) : facteurs d'explosion groupes / regions et avancement du glissement."""
    t0, fg, fr, sl = 0.0, 0.0, 0.0, 0.0
    done = {}
    for name, d in segs:
        u = sm((time - t0) / d) if d > 0 else 1.0
        if time < t0:
            u = 0.0
        done[name] = u
        t0 += d
    sl = done.get('slide', 1.0 if not blockB else 0.0)
    ex = done.get('explode', 0.0)
    g = done.get('groups', ex)
    r_ = done.get('regions', ex)
    # rotation (un tour) pendant la phase 'rotate' ; contraction sur sa derniere fraction
    t_rot0 = sum(d for nme, d in segs[:[x[0] for x in segs].index('rotate')])
    urot = min(max((time - t_rot0) / a.rotate, 0.0), 1.0) if a.rotate > 0 else 0.0
    back = 1.0 - sm((urot - (1 - a.retract_frac)) / a.retract_frac) if a.retract_frac > 0 else 1.0
    back = min(back, 1.0 - done.get('retract', 0.0))  # contraction a vue fixe apres la rotation
    return g * back, r_ * back, sl, urot


def rot_profile(u):
    """fraction de l'angle parcourue a l'avancement u (0..1) de la phase de rotation."""
    acc = a.rotation_acceleration
    if acc is None:
        return sm(u)
    k = 1.0 / (2.0 + acc)          # vitesses v, acc*v, v sur les 3 tiers ; angle total = 1
    if u < 1 / 3:
        return 3 * k * u
    if u < 2 / 3:
        return k + 3 * k * acc * (u - 1 / 3)
    return k + k * acc + 3 * k * (u - 2 / 3)


def apply(time):
    fg, fr, sl, urot = state(time)
    ang = math.radians(360.0 * a.turns * rot_profile(urot))
    if TWO_STAGE:
        P = P0 + (a.group_factor * fg) * (Cg - Cloc) + (facr * fr) * (P0 - Cg)
    else:
        P = P0 + (fac1 * fg) * (P0 - Cloc)
    for o, p in zip(obsA, P):
        o.location = tuple(p)
    rootA.rotation_euler = (0, 0, ang)
    rootA.location = tuple(CA + sl * offA * left)
    for rt, c0, sens, _, off in roots:
        rt.rotation_euler = (0, 0, ang)
        rt.location = tuple(c0 + sl * off * left)
    bpy.context.view_layer.update()


# ecartement : distance finale entre centres = sep * (demi-largeur A + demi-largeur bloc), le long de l'ecran
def width(objs):
    pts = np.array([tuple(o.matrix_world @ Vector(c)) for o in objs for c in o.bound_box])
    return float(np.ptp(pts @ left))
offA = 0.0
if roots:
    wA_ = width(obsA)
    for rr in roots:
        wb = width(rr[3])
        total = a.sep * (wA_ + wb) / 2
        if dirA != 0:            # WM : les deux objets s'ecartent chacun de la moitie, depuis le centre
            rr[4] = rr[2] * total / 2
            offA = dirA * total / 2
        else:                    # CSF : ventricules au centre, blocs de part et d'autre
            rr[4] = rr[2] * total
# cadrage fixe : englobe tous les etats (rotation, explosion, glissement)
fits = []
for time in np.linspace(0, T, 24):
    apply(time)
    fits.append(bc.fit_visible(s, obsA + obsB, 1, cam, margin=a.margin, elev_deg=a.elev))
ctr = np.array(CA) if roots else np.mean([f[0] for f in fits], 0)  # camera fixe sur le centre de depart
dist = max(f[1] for f in fits)
piv.location = tuple(ctr)
cam.location = (0, dist * math.cos(e), dist * math.sin(e))


def on_frame(scene, *args):
    apply((scene.frame_current - 1) / fps)


bpy.app.handlers.frame_change_pre.append(on_frame)
name = f'explode_{a.set}'
bc.set_output(s, a.out, name, nf)
s.render.fps = fps
bc.write_provenance(a.out, [os.path.abspath(__file__), bc.__file__, rc.__file__])
bpy.ops.render.render(animation=True)
import glob as _g
for f_ in _g.glob(os.path.join(a.out, name + '_*.mp4')):
    os.replace(f_, os.path.join(a.out, name + '.mp4'))
print('VIDEO', os.path.join(a.out, name + '.mp4'), nf, 'frames', f'{T:.1f} s')
