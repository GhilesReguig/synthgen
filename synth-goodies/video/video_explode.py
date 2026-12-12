"""Video 3 : explosion des sous-regions d'un tissu (moitie gauche, labels L_*).

Chaque sous-region (un mesh par label) est poussee radialement depuis le centre de masse
du tissu (deplacement = factor * (c_i - C)), un peu de transparence, pendant un tour de camera.
- couleurs : teinte du tissu, variations sombre / clair (+ legere variation de teinte),
  attribuees de facon gloutonne pour que des regions voisines aient des nuances eloignees ;
- regions "coque" (ex. L_WM, ou regions englobantes detectees) : non deplacees, maillage
  transparent qui disparait pendant l'explosion ;
- Skull : on ajoute les yeux (globe + nerf optique, labels Head).

Lancer depuis ~/synthgen (tissu m4 parmi Skull GM WM Cereb Thal deep_nuclei [Head]) :
  DISPLAY=:1 blender -b --factory-startup -P video/video_explode.py -- \
      --meshes test_data_synth/video/meshes_Svas_03 --tissue GM \
      --out video/renders/explode_GM_Svas_03 [--planche]
"""
import argparse, colorsys, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_common as bc
import region_colors as rc
import numpy as np

TISSUE_LAYER = {'Head': 'head', 'Skull': 'skull', 'GM': 'gm', 'WM': 'wm', 'Cereb': 'cereb',
                'Thal': 'thal', 'deep_nuclei': 'deep_nuclei', 'CSF': 'ventricles',
                'subcortical': 'deep_nuclei', 'hippo_amyg': 'gm', 'striatum': 'deep_nuclei',
                'stn_ru_sn': 'deep_nuclei'}
# groupes de presentation des noyaux : hippo_amyg, Thal, striatum (noyaux gris sauf STN/RU/SN), stn_ru_sn
STN_RU_SN = ['L_STN', 'L_RU', 'L_SN']
# 'subcortical' = deep_nuclei + Thal + hippocampe/amygdale (GM), explosion en 2 temps par groupe
SHELLS = {'Thal': ['L_thalamus'], 'subcortical': ['L_thalamus']}
DROP = {'WM': ['L_WM'], 'Cereb': ['L_cerebellar_deep_nuclei'], 'Skull': ['L_ears_air', 'L_nose_Air'],
        'CSF': ['L_Dura', 'L_vascular_brain']}  # regions retirees (choix rrr)
EXTRA = {'Skull': ['sub_Head_L_Eye_ball', 'sub_Head_L_nerve_II_optic'],
         'WM': ['sub_Head_L_Eye_ball', 'sub_Head_L_nerve_II_optic']}

ap = argparse.ArgumentParser()
ap.add_argument('--meshes', required=True)
ap.add_argument('--tissue', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--name', default=None)
ap.add_argument('--alpha', type=float, default=0.85)
ap.add_argument('--alpha-shell', type=float, default=0.3)
ap.add_argument('--auto-shell', type=float, default=0.0,
                help='region englobante si sa bbox contient > cette fraction des centres (0 = off)')
ap.add_argument('--factor', type=float, default=None, help='deplacement radial relatif (video) ; defaut par tissu')
ap.add_argument('--factors', type=float, nargs='+', default=[0.25, 0.8, 1.2],
                help='planche : une ligne par facteur')
ap.add_argument('--csf-mode', default='without', choices=['with', 'without', 'shell'],
                help='CSF : L_CSF explose avec les ventricules / absent / coque transparente')
ap.add_argument('--two-stage', action='store_true',
                help='explosion en 2 temps : groupes (lobes...) depuis C, puis regions depuis le centre du groupe')
ap.add_argument('--group-factors', type=float, nargs='+', default=[0.4, 0.8],
                help='2 temps, planche : facteurs des groupes (le dernier sert pour la 2e etape)')
ap.add_argument('--region-factors', type=float, nargs='+', default=[0.4, 0.8],
                help='2 temps, planche : facteurs des regions dans leur groupe')
ap.add_argument('--group-factor', type=float, default=0.8, help='2 temps, video')
ap.add_argument('--one-stage', action='store_true', help='GM : explosion en 1 temps (defaut 2 temps)')
ap.add_argument('--hippo-amyg-in-nuclei', action='store_true',
                help='hippocampe et amygdale explosent avec deep_nuclei et sont retires de la GM')
ap.add_argument('--label-cols', type=int, nargs='*', default=[],
                help='planche : colonnes (0..n-1) ou afficher le nom des regions, ex. 0 3')
ap.add_argument('--gm-keep-ha', action='store_true', help='GM : garder hippocampe et amygdale')
ap.add_argument('--final-only', action='store_true', help='planche : une seule ligne, etat final valide')
ap.add_argument('--tile', type=int, nargs=2, default=[640, 360])
ap.add_argument('--title', default=None, help='planche : titre de la ligne')
ap.add_argument('--focus', nargs='+', default=None,
                help='vue focus : groupes cibles (ex. thal ; hippo amygdala ; frontal)')
ap.add_argument('--focus-factor', type=float, default=0.25)
ap.add_argument('--base-factor', type=float, default=0.0, help='(non utilise : le contexte reste en place)')
ap.add_argument('--context-alpha', type=float, default=None, help='vue focus : alpha des structures non ciblees')
ap.add_argument('--only-label-cols', action='store_true', help='planche : ne garder que les colonnes etiquetees')
ap.add_argument('--n-shades', type=int, default=8)
ap.add_argument('--frames', type=int, default=420, help='duree = un tour de camera')
ap.add_argument('--explode', type=float, nargs=2, default=[0.12, 0.55],
                help='debut / fin de l explosion (fraction de la duree)')
ap.add_argument('--elev', type=float, default=20.0)
ap.add_argument('--start-deg', type=float, default=90.0, help='90 = vue de gauche (0 = face)')
ap.add_argument('--margin', type=float, default=0.85)
ap.add_argument('--res', type=int, nargs=2, default=[1920, 1080])
ap.add_argument('--samples', type=int, default=32)
ap.add_argument('--engine', default='EEVEE')
ap.add_argument('--planche', action='store_true')
ap.add_argument('--n-angles', type=int, default=6)
ap.add_argument('--preview', type=int, nargs='*')
a = bc.parse_args(ap)
name = a.name or f'explode_{a.tissue}'
if a.context_alpha is None:
    a.context_alpha = a.alpha
if a.title:
    a.title = a.title.replace('\\n', '\n')
TISSUE_FACTOR = {'Skull': 0.25, 'GM': 0.4, 'WM': 0.25, 'CSF': 0.1, 'subcortical': 0.2,
                 'hippo_amyg': 0.2, 'Thal': 0.2, 'striatum': 0.2, 'stn_ru_sn': 0.2}  # choix valides sur planches
if a.factor is None:
    a.factor = TISSUE_FACTOR.get(a.tissue, 0.7)
if a.tissue in ('GM', 'subcortical', 'hippo_amyg', 'Thal', 'striatum', 'stn_ru_sn') and not a.one_stage:
    a.two_stage = True  # GM valide : lobes x0.8 puis regions x0.4
HIPPO_AMYG = lambda n: ('hippocampus' in n or 'amygd' in n or n.endswith('_nucleus') or 'nuclear_group' in n)

s = bc.setup_scene(tuple(a.res), engine=a.engine, samples=a.samples)
lib = bc.MeshLib(a.meshes)
HA = sorted(n for n in lib.names('sub', tissue='GM') if HIPPO_AMYG(n))
if a.tissue == 'subcortical':
    names = sorted(lib.names('sub', tissue='deep_nuclei')) + sorted(lib.names('sub', tissue='Thal')) + HA
elif a.tissue == 'hippo_amyg':
    names = HA
elif a.tissue in ('striatum', 'stn_ru_sn'):
    dn = sorted(lib.names('sub', tissue='deep_nuclei'))
    names = [n for n in dn if (lib.index[n].get('region') in STN_RU_SN) == (a.tissue == 'stn_ru_sn')]
else:
    names = sorted(lib.names('sub', tissue=a.tissue)) + [n for n in EXTRA.get(a.tissue, []) if n in lib.index]
names = [n for n in names if lib.index[n].get('region') not in DROP.get(a.tissue, [])]
if a.tissue == 'GM' and not a.gm_keep_ha:  # hippocampe/amygdale presentes a part (hippo_amyg)
    names = [n for n in names if n not in HA]
if a.tissue == 'deep_nuclei' and a.hippo_amyg_in_nuclei:
    names += HA
if not names:
    raise SystemExit(f'aucune sous-region pour {a.tissue}')
if a.tissue == 'CSF':
    if a.csf_mode == 'without':
        names = [n for n in names if lib.index[n].get('region') != 'L_CSF']
    elif a.csf_mode == 'shell':
        SHELLS['CSF'] = ['L_CSF']
cs = np.array([np.array(lib.index[n]['centroid']) for n in names])
cs = (cs - lib.center) * bc.SCALE
w = np.array([lib.index[n]['n_vox'] for n in names], float)

# --- coques : explicites + englobantes ---
shell = np.array([lib.index[n].get('region') in SHELLS.get(a.tissue, []) for n in names])
if a.auto_shell > 0 and len(names) > 3:
    for i, n in enumerate(names):
        z = np.load(os.path.join(a.meshes, n + '.npz'))['verts']
        lo_, hi_ = (z.min(0) - lib.center) * bc.SCALE, (z.max(0) - lib.center) * bc.SCALE
        if np.all((cs >= lo_) & (cs <= hi_), 1).mean() > a.auto_shell:
            shell[i] = True
print(a.tissue, len(names), 'sous-regions ; coques :', [n for n, sh in zip(names, shell) if sh])
C = (cs[~shell] * w[~shell, None]).sum(0) / w[~shell].sum()

# --- couleurs (region_colors.py) : groupe (lobe, noyau FreeSurfer, lobule, groupe WM...) ;
# au sein d'un groupe 'shade', nuances pastel attribuees glouton (voisins du meme groupe eloignes)
base = bc.COLORS[TISSUE_LAYER[a.tissue]]
def _group(n):
    reg = lib.index[n].get('region', n.split('_', 2)[-1])
    g = rc.region_group(lib.index[n].get('tissue', a.tissue), reg, base)  # tissu d'origine
    return g if g[0] != 'other' else rc.region_group(a.tissue, reg, base)


groups = [_group(n) for n in names]
assign = {}
shade_idx = {}
order = np.argsort(-w)
D = np.linalg.norm(cs[:, None] - cs[None], axis=2)
for i in order:
    g, rgb, mode = groups[i]
    if shell[i]:
        assign[i] = rgb if g != 'other' else base
        continue
    if mode == 'fixed':
        assign[i] = rgb
        continue
    if mode == 'radial':  # gradient clair (centre) -> fonce (exterieur)
        idx = [j for j in range(len(names)) if groups[j][0] == g and not shell[j]]
        cg = (cs[idx] * w[idx, None]).sum(0) / w[idx].sum()  # centre du groupe
        dmax = max(np.linalg.norm(cs[j] - cg) for j in idx)
        tt = float(np.linalg.norm(cs[i] - cg) / dmax) ** 0.8
        assign[i] = tuple((1 - tt) * x + tt * y for x, y in zip(rc.THAL_IN, rc.THAL_OUT))
        continue
    pal = rc.shades(rgb, a.n_shades)
    same = [j for j in np.argsort(D[i])[1:] if groups[j][0] == g][:5]
    neigh = [shade_idx[j] for j in same if j in shade_idx]
    best, best_score = 0, -1
    for j in range(a.n_shades):
        score = min([abs(j - k) for k in neigh], default=a.n_shades)
        score += 0.01 * ((j * 7 + i) % a.n_shades)  # departage
        if score > best_score:
            best, best_score = j, score
    shade_idx[i] = best
    assign[i] = pal[best]
for n, gr in zip(names, groups):
    print('   ', n, gr[0])
obs = []
for i, n in enumerate(names):
    col = assign[i]
    obs.append(lib.load(n, color=col, alpha=a.alpha_shell if shell[i] else a.alpha))
cs = np.array([tuple(o.location) for o in obs])  # centres reels des objets
# centres de gravite des groupes (2 temps)
gname = [g[0] for g in groups]
Cg = np.zeros_like(cs)
for g in set(gname):
    idx = [i for i in range(len(names)) if gname[i] == g and not shell[i]]
    if idx:
        cg = (cs[idx] * w[idx, None]).sum(0) / w[idx].sum()
        for i in idx:
            Cg[i] = cg

piv, cam = bc.camera_rig(target=tuple(C))


def target(i, fac, fac_r=None):
    """position : 1 temps c + fac (c - C) ; 2 temps c + fac (Cg - C) + fac_r (c - Cg)."""
    c = cs[i]
    if fac_r is None:
        return c + fac * (c - C)
    return c + fac * (Cg[i] - C) + fac_r * (c - Cg[i])


def set_state(fac, shell_alpha, fac_r=None):
    for i, (o, sh) in enumerate(zip(obs, shell)):
        if sh:
            bc.alpha_socket(o).default_value = shell_alpha
            o.hide_render = shell_alpha <= 0
        else:
            o.location = tuple(target(i, fac, fac_r))


# --- vue focus : tout le monde x base, groupes cibles ecartes depuis leur propre centre ---
focus = np.array([gname[i] in (a.focus or []) for i in range(len(names))]) & ~shell
if focus.any():
    Cf = (cs[focus] * w[focus, None]).sum(0) / w[focus].sum()


def set_focus_state():
    for i, (o, sh) in enumerate(zip(obs, shell)):
        if sh:
            o.hide_render = True
            continue
        c = cs[i]
        p = c.copy()  # contexte : en place, transparent
        if focus[i]:
            p = p + a.focus_factor * (c - Cf)
            bc.alpha_socket(o).default_value = a.alpha
        else:
            bc.alpha_socket(o).default_value = a.context_alpha
        o.location = tuple(p)


def focus_items():
    """etiquettes : une par region ciblee, une par groupe pour le contexte."""
    from mathutils import Vector
    items = []
    for i, n in enumerate(names):
        if focus[i]:
            items.append((obs[i], lib.index[n].get('region', n)[2:].replace('_', ' '), assign[i]))
    return items


def fit():
    ctr, d = bc.fit_visible(s, obs, s.frame_current, cam, margin=a.margin, elev_deg=a.elev)
    return ctr, d


if a.planche:
    rows = []
    if a.focus:
        steps = []
        def row():
            set_focus_state()
            bpy_ctx_update()
            ctr, d = fit()
            piv.location = tuple(ctr)
            e = math.radians(a.elev)
            cam.location = (0, d * math.cos(e), d * math.sin(e))
        rows.append((a.title or 'focus ' + ' '.join(a.focus), row))
    elif a.final_only:
        steps = [(a.group_factor, a.factor, a.title or f'{a.tissue}\ngroupes x{a.group_factor:g} + regions x{a.factor:g}')
                 if a.two_stage else (a.factor, None, a.title or f'{a.tissue}  x{a.factor:g}')]
    elif a.two_stage:
        steps = [(f, 0.0, f'{a.tissue} groupes x{f:g}') for f in a.group_factors]
        fg = a.group_factors[-1]
        steps += [(fg, fr, f'{a.tissue} groupes x{fg:g}\n+ regions x{fr:g}') for fr in a.region_factors]
    else:
        steps = [(f, None, f'{a.tissue}  x{f:g}') for f in a.factors]
    for fac, fac_r, lab in steps:
        def row(fac=fac, fac_r=fac_r):
            set_state(fac, a.alpha_shell * max(0.0, 1 - fac / 0.5), fac_r)
            bpy_ctx_update()
            ctr, d = fit()
            piv.location = tuple(ctr)
            e = math.radians(a.elev)
            cam.location = (0, d * math.cos(e), d * math.sin(e))
        rows.append((lab, row))

import bpy  # noqa: E402


def bpy_ctx_update():
    bpy.context.view_layer.update()


bc.write_provenance(a.out, [os.path.abspath(__file__), bc.__file__, rc.__file__])
if a.planche:
    items = [(o, lib.index[n].get('region', n)[2:].replace('_', ' '), col)
             for o, n, col, sh in zip(obs, names, [assign[i] for i in range(len(names))], shell) if not sh]
    ignore = [o for i, o in enumerate(obs) if shell[i] or (a.focus and not focus[i])]
    lab_fn = (lambda: bc.project_labels(s, cam, focus_items(), occlusion_ignore=ignore)) if a.focus else \
        (lambda: bc.project_labels(s, cam, items))
    bc.planche(s, piv, rows, a.out, 'planche_' + name, n_angles=a.n_angles, start_deg=a.start_deg, tile=tuple(a.tile),
               labels=lab_fn, label_cols=a.label_cols, only_label_cols=a.only_label_cols,
               title_on_tiles=bool(a.focus))
else:
    f0 = int(a.explode[0] * a.frames) + 1
    f1 = int(a.explode[1] * a.frames) + 1
    fm = (f0 + f1) // 2
    for i, (o, c, sh) in enumerate(zip(obs, cs, shell)):
        if sh:
            bc.fade(o, f0, f1, a.alpha_shell, 0.0)
        elif a.two_stage:  # groupes de f0 a fm, puis regions de fm a f1
            o.location = tuple(c); o.keyframe_insert('location', frame=f0)
            o.location = tuple(target(i, a.group_factor, 0.0)); o.keyframe_insert('location', frame=fm)
            o.location = tuple(target(i, a.group_factor, a.factor)); o.keyframe_insert('location', frame=f1)
        else:
            o.location = tuple(c); o.keyframe_insert('location', frame=f0)
            o.location = tuple(target(i, a.factor)); o.keyframe_insert('location', frame=f1)
    for fr in ((1, f0, fm, f1) if a.two_stage else (1, f0, f1)):
        ctr, d = bc.fit_visible(s, obs, fr, cam, margin=a.margin, elev_deg=a.elev)
        piv.location = tuple(ctr); piv.keyframe_insert('location', frame=fr)
        bc.key_cam(cam, fr, d, a.elev)
    bc.key_orbit(piv, 1, a.frames + 1, turns=1.0, start_deg=a.start_deg)
    bc.set_output(s, a.out, name, a.frames)
    bc.render(s, a.out, name, preview_frames=a.preview)
print('DONE', a.out)
