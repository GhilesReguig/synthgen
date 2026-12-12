"""Video 2 : ouverture successive des couches (ecartement gauche / droite).

Chaque couche est coupee en deux moities (labels R_ / L_). Les deux moities pivotent
de +/-90 deg autour d'un axe antero-posterieur sur la ligne mediane : le haut s'ouvre, les
moities restent couchees et laissent voir la structure suivante ; les moities suivantes
viennent se loger dans la cavite des moities deja couchees.

Phase 1 : pivot dans le cou (bas du champ de vue) pour tete puis crane.
Coupure (transition brusque, une frame) une fois le crane replie : tout ce qui est sous
z_cut (haut des vertebres) est coupe, le pivot remonte a z_cut, les moities deja couchees
sont translatees de (-/+dz, 0, +dz) (rapprochement G/D, cavites coherentes avec le
nouveau pivot) et la camera saute plus pres.
Phase 2 : dura, GM, WM + cervelet s'ouvrent autour du nouveau pivot.

Lancer depuis ~/synthgen :
  DISPLAY=:1 blender -b --factory-startup -P video/video_open.py -- \
      --meshes test_data_synth/video/meshes_Svas_03 --out video/renders/open_Svas_03
"""
import argparse, math, os, sys
import bpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_common as bc
import numpy as np

STAGES = [
    [('head', 1.0)],
    [('skull', 1.0), ('vessels_head', 1.0)],
    [('dura', 0.35), ('vessels_brain', 1.0)],
    [('gm', 1.0)],
    [('wm', 1.0), ('cereb', 1.0)],
    [('thal', 1.0), ('deep_nuclei', 1.0), ('ventricles', 1.0)],  # reste debout
]
NAMES = ['tete', 'crane + vaisseaux', 'dura + vaisseaux', 'GM', 'WM + cervelet', 'noyaux + ventricules']

ap = argparse.ArgumentParser()
ap.add_argument('--meshes', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--name', default='open')
ap.add_argument('--hold', type=int, default=60)
ap.add_argument('--open', type=int, default=60, help='frames pour une ouverture')
ap.add_argument('--angle', type=float, default=90.0)
ap.add_argument('--cut-after', type=int, default=1, help='coupure apres l ouverture de l etape k (1 = crane)')
ap.add_argument('--z-cut', type=float, default=None,
                help='z de coupe (mm monde) ; defaut = haut des vertebres (sub_Skull_L_Vertebra)')
ap.add_argument('--final-hold', type=int, default=180)
ap.add_argument('--sec-per-turn', type=float, default=14.0)
ap.add_argument('--elev', type=float, default=30.0)
ap.add_argument('--margin', type=float, default=1.0, help='cadrage (plus petit = plus serre)')
ap.add_argument('--res', type=int, nargs=2, default=[1920, 1080])
ap.add_argument('--samples', type=int, default=32)
ap.add_argument('--engine', default='EEVEE')
ap.add_argument('--planche', action='store_true', help='planche PNG (scenes x 6 angles) au lieu de la video')
ap.add_argument('--n-angles', type=int, default=6)
ap.add_argument('--preview', type=int, nargs='*')
a = bc.parse_args(ap)

s = bc.setup_scene(tuple(a.res), engine=a.engine, samples=a.samples)
lib = bc.MeshLib(a.meshes)
S = bc.SCALE

hz = np.load(os.path.join(a.meshes, 'layer_head.npz'))['verts']
head_lo = (hz.min(0) - lib.center) * S
wz = np.load(os.path.join(a.meshes, 'layer_wm.npz'))['verts']
y_c = float(((wz.min(0) + wz.max(0)) / 2 - lib.center)[1] * S)
if a.z_cut is None:
    vfile = os.path.join(a.meshes, 'sub_Skull_L_Vertebra.npz')
    z_cut_mm = float(np.load(vfile)['verts'][:, 2].max())
else:
    z_cut_mm = a.z_cut
z_cut = (z_cut_mm - lib.center[2]) * S
pivot1 = np.array([0.0, y_c, head_lo[2]])
pivot2 = np.array([0.0, y_c, z_cut])
dz = float(pivot2[2] - pivot1[2])
print(f'pivot cou z={pivot1[2]:.3f}  coupe z={z_cut:.3f} ({z_cut_mm:.1f} mm)  dz={dz:.3f}')

# frames
f = 1 + a.hold
f_open = []
for k in range(len(STAGES) - 1):
    f_open.append((f, f + a.open))
    f = f + a.open + a.hold
f_end = f - a.hold + a.final_hold
f_cut = f_open[a.cut_after][1] + a.hold // 2  # frame de la coupure

stages = []
all_obs = []
for k, stage in enumerate(STAGES):
    st = {}
    for side, sign in (('R', 1), ('L', -1)):
        emp = bpy.data.objects.new(f'hinge_{k}_{side}', None)
        s.collection.objects.link(emp)
        emp.location = tuple(pivot1 if k <= a.cut_after else pivot2)  # pas de saut des couches debout
        bpy.context.view_layer.update()
        for layer, alpha in stage:
            nm = f'layer_{layer}_{side}'
            if nm not in lib.index:
                continue
            o = lib.load(nm, alpha=alpha, parent=emp)
            oc = lib.load(nm, alpha=alpha, parent=emp, zcut=z_cut, obj_name=nm + '_cut')
            bc.key_hide(o, 1, False); bc.key_hide(o, f_cut, True)
            all_obs.append(o)
            if oc is not None:
                bc.key_hide(oc, 1, True); bc.key_hide(oc, f_cut, False)
                all_obs.append(oc)
        st[side] = (emp, sign)
    stages.append(st)

# charnieres : rotation + saut de pivot a la coupure
for k, st in enumerate(stages):
    for side, (emp, sign) in st.items():
        rot = math.radians(sign * a.angle)
        if k < len(stages) - 1:
            f0, f1 = f_open[k]
            emp.rotation_euler = (0, 0, 0); emp.keyframe_insert('rotation_euler', index=1, frame=f0)
            emp.rotation_euler = (0, rot, 0); emp.keyframe_insert('rotation_euler', index=1, frame=f1)
        # avant la coupure : pivot dans le cou ; apres : pivot a z_cut. Les moities deja couchees
        # (k <= cut_after) sont translatees de (-sign*dz, 0, +dz) pour rester emboitees.
        p_before = pivot1 if k <= a.cut_after else pivot2
        p_after = pivot1 + np.array([-sign * dz, 0, dz]) if k <= a.cut_after else pivot2
        emp.location = tuple(p_before); emp.keyframe_insert('location', frame=1)
        emp.keyframe_insert('location', frame=f_cut - 1)
        emp.location = tuple(p_after); emp.keyframe_insert('location', frame=f_cut)
        for fc in emp.animation_data.action.fcurves:
            if fc.data_path == 'location':
                for kp in fc.keyframe_points:
                    kp.interpolation = 'CONSTANT'

# camera : cadrage serre recalcule a chaque etape (saut a la coupure)
piv, cam = bc.camera_rig()
key_frames = sorted(set([1, f_cut - 1, f_cut, f_end] + [x for fo in f_open for x in fo]))
fits = {fr: bc.fit_visible(s, all_obs, fr, cam, margin=a.margin, elev_deg=a.elev) for fr in key_frames}
for fr in key_frames:
    c, d = fits[fr]
    piv.location = tuple(c); piv.keyframe_insert('location', frame=fr)
    bc.key_cam(cam, fr, d, a.elev)
for ob in (piv, cam):
    for fc in ob.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            if int(round(kp.co[0])) == f_cut - 1:
                kp.interpolation = 'CONSTANT'  # saut net
turns = round((f_end / s.render.fps) / a.sec_per_turn, 2)
bc.key_orbit(piv, 1, f_end, turns=turns)

rows = [('ferme', 1)]
for k, (f0, f1) in enumerate(f_open):
    rows.append((NAMES[k] + ' mi-ouverture', (f0 + f1) // 2))
    if k == a.cut_after:
        rows.append((NAMES[k] + ' ouvert (avant coupure)', f_cut - 2))
        rows.append(('apres coupure', f_cut + 2))
    else:
        rows.append((NAMES[k] + ' ouvert', f1 + a.hold // 2))

bc.set_output(s, a.out, a.name, f_end)
bc.write_provenance(a.out, [os.path.abspath(__file__), bc.__file__])
if a.planche:
    bc.planche(s, piv, rows, a.out, 'planche_' + a.name, n_angles=a.n_angles)
else:
    bc.render(s, a.out, a.name, preview_frames=a.preview)
print('DONE', a.out, f_end, 'frames')
