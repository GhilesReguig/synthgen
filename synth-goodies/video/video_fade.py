"""Video 1 : epluchage de la tete par fondus successifs, camera en orbite.

tete -> crane + vaisseaux tete -> dura (transparente) + vaisseaux cerveau -> GM
-> WM + cervelet -> thalamus + noyaux gris + ventricules

Lancer depuis ~/synthgen :
  DISPLAY=:1 blender -b --factory-startup -P video/video_fade.py -- \
      --meshes test_data_synth/video/meshes_Svas_03 --out video/renders/fade_Svas_03
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_common as bc

# etapes (de l'exterieur vers l'interieur) : liste de (couche, alpha quand visible)
STAGES = [
    [('head', 1.0)],
    [('skull', 1.0), ('vessels_head', 1.0)],
    [('dura', 0.35), ('vessels_brain', 1.0)],
    [('gm', 1.0)],
    [('wm', 1.0), ('cereb', 1.0)],
    [('thal', 1.0), ('deep_nuclei', 1.0), ('ventricles', 1.0)],
]

ap = argparse.ArgumentParser()
ap.add_argument('--meshes', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--name', default='fade')
ap.add_argument('--hold', type=int, default=75, help='frames de pause par etape')
ap.add_argument('--fade', type=int, default=45, help='frames de fondu')
ap.add_argument('--final-hold', type=int, default=150)
ap.add_argument('--sec-per-turn', type=float, default=12.0)
ap.add_argument('--margin', type=float, default=0.75, help='cadrage (plus petit = plus pres)')
ap.add_argument('--elev', type=float, default=15.0)
ap.add_argument('--res', type=int, nargs=2, default=[1920, 1080])
ap.add_argument('--samples', type=int, default=32)
ap.add_argument('--engine', default='EEVEE')
ap.add_argument('--planche', action='store_true', help='planche PNG (scenes x 6 angles) au lieu de la video')
ap.add_argument('--n-angles', type=int, default=6)
ap.add_argument('--preview', type=int, nargs='*', help='frames a rendre en png (test)')
a = bc.parse_args(ap)

s = bc.setup_scene(tuple(a.res), engine=a.engine, samples=a.samples)
lib = bc.MeshLib(a.meshes)
obs = []  # par etape : liste d'objets
for stage in STAGES:
    st = []
    for layer, alpha in stage:
        nm = 'layer_' + layer
        if nm in lib.index:
            st.append((lib.load(nm, alpha=alpha), alpha))
    obs.append(st)

piv, cam = bc.camera_rig()
f = 1
n = len(obs)
rows = []
NAMES = ['tete', 'crane + vaisseaux', 'dura + vaisseaux', 'GM', 'WM + cervelet', 'noyaux + ventricules']
for i, st in enumerate(obs):
    # distance camera adaptee a ce qui reste visible
    rest = [o.name for s2 in obs[i:] for o, _ in s2]
    lo, hi = bc.bbox_union(lib, rest)
    radius = 0.5 * float(((hi - lo) ** 2).sum() ** 0.5)
    dist = bc.fit_distance(radius, cam, margin=a.margin)
    ctr = tuple((lo + hi) / 2)
    fk = 1 if i == 0 else f
    bc.key_cam(cam, fk, dist, a.elev)
    piv.location = ctr; piv.keyframe_insert('location', frame=fk)
    if i < n - 1:
        f_fade0 = f + a.hold
        rows.append((NAMES[i], f + a.hold // 2))
        f_fade1 = f_fade0 + a.fade
        bc.key_cam(cam, f_fade0, dist, a.elev)
        piv.location = ctr; piv.keyframe_insert('location', frame=f_fade0)
        for o, alpha in st:
            bc.fade(o, f_fade0, f_fade1, alpha, 0.0)
        rows.append((NAMES[i] + ' (fondu)', f_fade0 + a.fade // 2))
        f = f_fade1
f_end = f + a.final_hold
rows.append((NAMES[-1], f + a.final_hold // 2))
turns = round((f_end / s.render.fps) / a.sec_per_turn, 2)
bc.key_orbit(piv, 1, f_end, turns=turns)

bc.set_output(s, a.out, a.name, f_end)
bc.write_provenance(a.out, [os.path.abspath(__file__), bc.__file__])
if a.planche:
    bc.planche(s, piv, rows, a.out, 'planche_' + a.name, n_angles=a.n_angles)
else:
    bc.render(s, a.out, a.name, preview_frames=a.preview)
print('DONE', a.out, f_end, 'frames')
