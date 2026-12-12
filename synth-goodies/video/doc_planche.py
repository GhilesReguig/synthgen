"""Planches de documentation des labels SIAM : un PNG par region du modele (et par lobe pour la GM),
2 ou 3 vues 3D etiquetees (moitie gauche, labels L_*). Les vues sont choisies automatiquement parmi
des angles candidats pour maximiser le nombre de sous-structures visibles (lancer de rayons), ou
imposees par --views.

Lancer depuis ~/synthgen (un ou plusieurs jeux, voir SETS ; 'all' = tous) :
  DISPLAY=:1 blender -b --factory-startup -P video/doc_planche.py -- \
      --meshes test_data_synth/video/meshes_Svas_03_r05 --sets GM_frontal --out video/doc/Svas_03
"""
import argparse, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_common as bc
import region_colors as rc
import numpy as np
import bpy

GM_LOBES = ['frontal', 'parietal', 'temporal', 'occipital', 'limbic', 'insula']
# jeu -> (titre, tissus sources, filtre (tissu, region, groupe) -> bool, regions transparentes, alpha coque)
SETS = {}
for lobe in GM_LOBES:
    SETS['GM_' + lobe] = (f'GM - lobe {lobe}', ['GM'], (lambda lb: lambda t, r, g: g == lb)(lobe), [])
SETS['GM_hippo_amyg'] = ('GM - hippocampe / amygdale', ['GM'], lambda t, r, g: g in ('hippo', 'amygdala'), [])
SETS['WM'] = ('Left WM', ['WM'], lambda t, r, g: True, ['L_WM'])
SETS['Cereb'] = ('Left Cerebellum', ['Cereb'], lambda t, r, g: True, [])
SETS['Thal'] = ('Left Thalamus', ['Thal'], lambda t, r, g: True, ['L_thalamus'])
SETS['deep_nuclei'] = ('Left Deep nuclei', ['deep_nuclei'], lambda t, r, g: True, [])
SETS['CSF'] = ('Left CSF', ['CSF'], lambda t, r, g: True, ['L_CSF', 'L_Dura'])
SETS['Skull'] = ('Left Skull', ['Skull'], lambda t, r, g: True, [])
SETS['Head'] = ('Left Head', ['Head'], lambda t, r, g: True, ['L_skin_epidermis', 'L_FAT_SKIN', 'L_BodyOther', 'L_BodyFat', 'L_Muscles_Superior'])

SHELL_ALPHA = {'CSF': 0.1, 'Thal': 0.15}
VIEWS = {'Skull': [(270, -30), (90, -30)],  # vues imposees (choix rrr) ; sinon choix automatique
         # CSF : une vue auto + la vue opposee (comme le crane)
         'CSF': [{'auto': 1}, 'opposite'],
         # WM : vue globale avec seulement l'etiquette WM (18), puis 2 vues auto sans le mesh WM
         'WM': [(60, -30, {'only': ['L_WM']}), {'auto': 2, 'hide': ['L_WM']}]}
GM_ROW_VIEWS = {'Hippocampus / Amygdala': [(45, 15), (30, -55), (270, 10)]}  # hippocampe moins large

ap = argparse.ArgumentParser()
ap.add_argument('--meshes', required=True)
ap.add_argument('--sets', nargs='+', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--n-views', type=int, default=3)
ap.add_argument('--siam-glob', default='*vascular*', help="modeles de region pour les numeros (ex. '*GM_allen*')")
ap.add_argument('--tag', default='', help='suffixe du titre (ex. SIAM GM_allen)')
ap.add_argument('--old-names', action='store_true', help='afficher les anciens noms des meshes (avant correction)')
ap.add_argument('--labels-csv', default=os.path.expanduser('~/SIAM/SIAMpred/vascular_All_label_remaps.csv'),
                help='table SIAM a jour (noms corriges, lobes)')
ap.add_argument('--old-csv', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'labelAllen_v1',
                                                  'vascular', 'RL_All_label_remap.csv'),
                help='table utilisee pour generer les meshes')
ap.add_argument('--label-style', default='num', choices=['num', 'full'],
                help="num : numero seul sur les vues + colonne de legende 'num : nom' ; full : 'num:nom'")
ap.add_argument('--legend-width', type=int, default=640)
ap.add_argument('--hue-span-max', type=float, default=0.36, help='GM : etendue max des teintes par lobe')
ap.add_argument('--hue-span-per-region', type=float, default=0.05)
ap.add_argument('--gm-shade-spread', type=float, default=0.14, help='GM : variation de luminosite des sous-regions')
ap.add_argument('--gm-hue-jit', type=float, default=0.035, help='GM : variation de teinte des sous-regions')
ap.add_argument('--gm-expand', type=float, default=0.2, help='GM lignes de lobe : petit ecartement')
ap.add_argument('--siam-regions', default=os.path.expanduser('~/siam_params/siam_model_v04/regions'),
                help='dossier des modeles de region SIAM (dataset.json -> numero de label avant fusion)')
ap.add_argument('--views', type=float, nargs='*', default=None,
                help='vues imposees : az1 el1 az2 el2 ... (degres ; az 0 = face, 90 = gauche)')
ap.add_argument('--factor', type=float, default=0.0, help='petit ecartement radial (lisibilite)')
ap.add_argument('--alpha', type=float, default=1.0)
ap.add_argument('--alpha-shell', type=float, default=0.25)
ap.add_argument('--tile', type=int, nargs=2, default=[1200, 900])
ap.add_argument('--samples', type=int, default=32)
ap.add_argument('--margin', type=float, default=1.05)
ap.add_argument('--pad', type=float, default=0.03, help='marge autour de la silhouette apres recadrage')
a = bc.parse_args(ap)
sets = ['GM'] + [k for k in SETS if not k.startswith('GM_')] if a.sets == ['all'] else a.sets
import glob, json
LABEL_NUM = {}  # nom (L_xxx) -> numero dans le modele de region SIAM (avant fusion)
NEW_NAME = {}   # ancien nom (CSV / meshes) -> nom actuel du dataset.json (labels renommes depuis)
rc.LOBES_FROM_CSV = rc.lobes_from_csv(a.labels_csv)  # lobes GM de la table choisie (vascular ou allen)
for f in sorted(glob.glob(os.path.join(a.siam_regions, a.siam_glob, '*', 'dataset.json'))):
    cur = json.load(open(f))['labels']
    for k, v in cur.items():
        LABEL_NUM.setdefault(k, int(v))
    inv = {int(v): k for k, v in cur.items()}
    for bak in sorted(glob.glob(f + '.bak*')):  # anciens noms : meme numero, nom corrige
        for k, v in json.load(open(bak))['labels'].items():
            if k not in cur and int(v) in inv:
                LABEL_NUM.setdefault(k, int(v)); NEW_NAME[k] = inv[int(v)]
# renommages de la table SIAM a jour (meme numero de label, nouveau nom) : ancien CSV des meshes -> CSV SIAM
import csv
_old = {r['label']: r['Name'] for r in csv.DictReader(open(a.old_csv))} if os.path.exists(a.old_csv) else {}
_new = {r['label']: r['Name'] for r in csv.DictReader(open(a.labels_csv))} if os.path.exists(a.labels_csv) else {}
for k, nm in (_old.items() if 'vascular' in a.siam_glob else []):  # anciens noms des meshes (table vascular)
    if k in _new and _new[k] != nm and nm not in LABEL_NUM and _new[k] in LABEL_NUM:
        NEW_NAME[nm] = _new[k]
for nm, nn in NEW_NAME.items():
    if nn in LABEL_NUM:
        LABEL_NUM[nm] = LABEL_NUM[nn]
print('numeros de labels SIAM :', len(LABEL_NUM), '; renommes :', NEW_NAME, '; lobes CSV :', rc.LOBES_FROM_CSV)


def disp_name(region):
    # anciens noms (CSV) par defaut ; --new-names : noms actuels des dataset.json
    return (region if a.old_names else NEW_NAME.get(region, region))[2:].replace('_', ' ')


def lab_text(region):
    num = LABEL_NUM.get(region)
    nm = disp_name(region)
    if a.label_style == 'num' and num is not None:
        return str(num)
    return f'{num}:{nm}' if num is not None else nm


CAND = [(az, el) for el in (-30, 0, 30, 70) for az in range(0, 360, 30)]


def cam_at(piv, cam, s, obs, az, el):
    piv.rotation_euler = (0, 0, math.radians(az))
    ctr, d = bc.fit_visible(s, obs, s.frame_current, cam, margin=a.margin, elev_deg=el)
    piv.location = tuple(ctr)
    e = math.radians(el)
    cam.location = (0, d * math.cos(e), d * math.sin(e))
    bpy.context.view_layer.update()


def visible_set(s, cam, items, ign):
    return {i for i, (o, _, _) in enumerate(items) if bc.visible_anchor(s, cam, o, ign, n=24) is not None}


def sep(v1, v2):
    """angle (deg) entre deux directions de vue."""
    def d(v):
        az, el = map(math.radians, v)
        return np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)])
    return math.degrees(math.acos(float(np.clip(d(v1) @ d(v2), -1, 1))))


def choose_views(s, piv, cam, obs, items, ign, n):
    vis = {}
    for az, el in CAND:
        cam_at(piv, cam, s, obs, az, el)
        vis[(az, el)] = visible_set(s, cam, items, ign)
    chosen, covered = [], set()
    for _ in range(n):  # glouton : nouvelles structures d'abord, puis nombre total
        best = max((v for v in CAND if v not in chosen),
                   key=lambda v: (len(vis[v] - covered), min([sep(v, c) for c in chosen] or [180]) >= 60,
                                  len(vis[v])))
        chosen.append(best); covered |= vis[best]
    return chosen, len(covered)


GM_ROWS = [  # planche GM : (titre, groupes affiches, mode d'etiquette, ecartement, groupes non etiquetes)
    ('GM', None, 'group', 0.0, ()),
    ('Frontal', ['frontal'], 'region', None, ()),
    ('Parietal', ['parietal'], 'region', None, ()),
    ('Temporal', ['temporal'], 'region', None, ()),
    ('Occipital', ['occipital'], 'region', None, ()),
    ('Limbic / Insula', ['limbic', 'insula', 'hippo', 'amygdala'], 'region', None, ('hippo', 'amygdala')),
    ('Hippocampus / Amygdala', ['hippo', 'amygdala'], 'region', 0.5, ()),
]
GROUP_LABEL = {'hippo': 'hippocampus', 'amygdala': 'amygdala', 'limbic': 'limbic', 'insula': 'insula'}
FULL_VIEWS = [(90, 10), (180, -70), (270, 10)]  # lateral, inferieure, medial


def group_spread_colors(groups, base_cols, cs, w, shell):
    """teintes etalees autour de la couleur de chaque groupe (etendue ~ taille du groupe)."""
    cols = list(base_cols)
    for g in dict.fromkeys(groups):
        idx = [i for i in range(len(groups)) if groups[i] == g and not shell[i]]
        if not idx:
            continue
        rgb = rc.region_group(*GRP_SRC[g], (0.8, 0.8, 0.8))[1] if g in GRP_SRC else cols[idx[0]]
        sc = rc.spread_colors(rgb, cs[idx], w[idx], hue_span=min(a.hue_span_max, a.hue_span_per_region * len(idx)))
        for i, c in zip(idx, sc):
            cols[i] = c
    return cols


GRP_SRC = {}


def load_scene(names_all, lib, colors, shell, ash, show):
    """charge seulement les regions `show` ; renvoie objets alignes sur show."""
    s = bpy.context.scene
    obs = [lib.load(n, color=colors[n], alpha=ash if shell[n] else a.alpha) for n in show]
    return obs


def autocrop(im, labs, pad=0.03, H=None, wmin=0.35, wmax=2.2):
    """Recadre sur la silhouette (alpha) + marge pad et redimensionne a la hauteur H ; la largeur suit
    la forme de l'objet (pas de bandes noires sur les cotes). Coordonnees d'etiquettes transformees."""
    from PIL import Image
    W0, H0 = im.size
    H = H or H0
    al = np.asarray(im)[:, :, 3] > 8
    ys, xs = np.nonzero(al)
    if len(xs) == 0:
        return im, labs
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = (x1 - x0) * (1 + 2 * pad) + 4, (y1 - y0) * (1 + 2 * pad) + 4
    Wn = int(np.clip(bw / bh * H, wmin * H, wmax * H))
    sc = max(bw / Wn, bh / H)
    cw, ch = Wn * sc, H * sc
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
    out = im.transform((Wn, H), Image.EXTENT, box, resample=Image.BICUBIC)
    nl = [(((x * W0) - box[0]) / cw, ((y * H0) - box[1]) / ch, txt, rgb) for x, y, txt, rgb in labs]
    return out, nl


def legend_image(ent, H, title):
    """colonne de legende 'num : nom' (pastille couleur), largeur ajustee au contenu."""
    from PIL import Image, ImageDraw, ImageFont
    step = min(36, max(16, (H - 70) // max(len(ent), 1)))
    try:
        lf = ImageFont.load_default(size=max(11, min(26, step - 6))); tf = ImageFont.load_default(size=28)
    except TypeError:
        lf = tf = ImageFont.load_default()
    tmp = ImageDraw.Draw(Image.new('RGB', (10, 10)))
    tw = max([tmp.textlength(f'{n} : {m}', font=lf) for n, m, _ in ent] + [tmp.textlength(title, font=tf) - step])
    Wl = int(step + tw + 40)
    im = Image.new('RGB', (Wl, H), (32, 33, 43))
    dr = ImageDraw.Draw(im)
    y = max(56, (H - step * len(ent)) // 2 + 20)
    dr.text((14, y - 46), title, fill=(255, 255, 255), font=tf)
    for num, nm, c in ent:
        col = tuple(int(255 * min(1.0, v)) for v in c)
        dr.rectangle([14, y + 3, 14 + step - 10, y + step - 7], fill=col)
        dr.text((14 + step, y), f'{num} : {nm}', fill=(235, 235, 235), font=lf)
        y += step
    return im


def render_row(title, sub, names, lib, colors, shell, ash, label_mode, groups, views=None, expand=0.0,
               legend_title=None, nolabel=None):
    from PIL import Image, ImageDraw, ImageFont
    s = bc.setup_scene(tuple(a.tile), samples=a.samples)
    lib.coll = bpy.context.scene.collection
    obs = [lib.load(n, color=colors[n], alpha=ash if shell[n] else a.alpha) for n in names]
    if expand:  # petit ecartement radial depuis le centre de la ligne
        wv = np.array([lib.index[n]['n_vox'] for n in names], float)
        P = np.array([tuple(o.location) for o in obs])
        Cr = (P * wv[:, None]).sum(0) / wv.sum()
        for o, p in zip(obs, P):
            o.location = tuple(p + expand * (p - Cr))
        bpy.context.view_layer.update()
    piv, cam = bc.camera_rig()
    regions = [lib.index[n]['region'] for n in names]
    items = [(o, lab_text(r), colors[n]) for o, r, n in zip(obs, regions, names)]
    shells_obs = [o for o, n in zip(obs, names) if shell[n]]
    ign = set(o.name for o in shells_obs)
    ncov = None
    if views is None:
        views, ncov = choose_views(s, piv, cam, obs, items, ign, a.n_views)
        views = sorted(views, key=lambda v: ((v[0] - 90) % 360, v[1]))  # meme ordre : depuis la vue gauche
    else:  # specifications : (az, el[, opts]) | {'auto': n, 'hide': [...]} | 'opposite'
        reg2ob = {r: o for r, o in zip(regions, obs)}
        vv = []
        for v in views:
            if isinstance(v, dict):
                hide = [reg2ob[r] for r in v.get('hide', []) if r in reg2ob]
                for o in hide:
                    o.hide_render = o.hide_viewport = True
                keep = [(o, x, c) for o, x, c in items if o not in hide]
                ch, _ = choose_views(s, piv, cam, [o for o in obs if o not in hide], keep, ign, v['auto'])
                ch = sorted(ch, key=lambda q: ((q[0] - 90) % 360, q[1]))
                for o in hide:
                    o.hide_render = o.hide_viewport = False
                vv += [(az_, el_, {'hide': v.get('hide', [])}) for az_, el_ in ch]
            elif v == 'opposite':
                az_, el_ = vv[-1][:2]
                vv.append(((az_ + 180) % 360, el_))
            else:
                vv.append(v)
        views = vv
    print(title, len(names), 'regions ; vues', views, 'couvertes', ncov)
    W, H = a.tile
    top = 70
    legend = a.label_style == 'num' and label_mode == 'region'
    try:
        tf = ImageFont.load_default(size=40); sf = ImageFont.load_default(size=22)
    except TypeError:
        tf = sf = ImageFont.load_default()
    tmp = os.path.join(a.out, '_tile.png')
    s.render.image_settings.file_format = 'PNG'
    s.render.image_settings.color_mode = 'RGBA'
    s.render.film_transparent = True
    nolab = set(nolabel or ())
    tiles = []
    for k, v in enumerate(views):
        az, el = v[:2]
        opts = v[2] if len(v) > 2 else {}
        hid = [o for r, o in zip(regions, obs) if r in opts.get('hide', [])]
        for o in hid:
            o.hide_render = o.hide_viewport = True
        lab_items = [it for it, n, r in zip(items, names, regions) if n not in nolab and
                     (not opts.get('only') or r in opts['only']) and r not in opts.get('hide', [])]
        cam_at(piv, cam, s, [o for o in obs if o not in hid], az, el)
        s.render.filepath = tmp
        bpy.ops.render.render(write_still=True)
        im = Image.open(tmp).convert('RGBA')
        if label_mode == 'group':  # une etiquette par groupe, sur la plus grosse region visible
            labs_items = []
            for g in dict.fromkeys(groups):
                idx = sorted([i for i in range(len(names)) if groups[i] == g],
                             key=lambda i: -lib.index[names[i]]['n_vox'])
                for i in idx:
                    p = bc.visible_anchor(s, cam, obs[i], ign, n=24)
                    if p is not None:
                        labs_items.append((tuple(p), GROUP_LABEL.get(g, g), rc.region_group('GM', regions[i][2:], (0.8, 0.8, 0.8))[1]))
                        break
            labs = bc.project_labels(s, cam, labs_items)
        else:
            labs = bc.project_labels(s, cam, lab_items, occlusion_ignore=shells_obs)
        im, labs = autocrop(im, labs, pad=a.pad, H=H)
        if label_mode == 'group':
            im = bc.draw_labels_on(im, labs, font_size=max(18, W // 40))
        elif a.label_style == 'num':
            im = bc.draw_labels_on(im, labs, font_size=max(18, W // 38))
        else:
            im = bc.draw_labels(bc.flatten(im), labs, font_size=max(12, W // 66))
        ImageDraw.Draw(im).text((8, H - 26), f'az {az:.0f}  el {el:.0f}', fill=(140, 140, 140), font=sf)
        tiles.append(im)
        for o in hid:
            o.hide_render = o.hide_viewport = False
    os.remove(tmp)
    if legend:
        ent = sorted([(LABEL_NUM.get(r, 9999), disp_name(r), colors[n])
                      for r, n in zip(regions, names) if n not in nolab])
        leg = legend_image(ent, H, legend_title or f'Left {title} labels')
        if len(tiles) == 2:
            tiles = [tiles[0], leg, tiles[1]]  # legende au milieu
        else:
            tiles = tiles + [leg]
    gap = 6
    Wrow = sum(ti.width for ti in tiles) + gap * (len(tiles) - 1)
    row = Image.new('RGB', (Wrow, H + top), (20, 20, 26))
    dr = ImageDraw.Draw(row)
    dr.text((20, 12), title, fill=(255, 255, 255), font=tf)
    dr.text((20 + dr.textlength(title, font=tf) + 30, 28), sub, fill=(180, 180, 180), font=sf)
    x = 0
    for ti in tiles:
        row.paste(ti, (x, top)); x += ti.width + gap
    return row


def do_gm():
    """planche GM unique : vue complete + une ligne par lobe (couleurs coherentes entre lignes)."""
    from PIL import Image
    bc.setup_scene(tuple(a.tile), samples=a.samples)
    lib = bc.MeshLib(a.meshes)
    names = sorted(lib.names('sub', tissue='GM'))
    regions = [lib.index[n]['region'][2:] for n in names]
    groups = [rc.region_group('GM', r, (0.8, 0.8, 0.8))[0] for r in regions]
    for n, r, g in zip(names, regions, groups):
        GRP_SRC.setdefault(g, ('GM', r))
    cs = (np.array([lib.index[n]['centroid'] for n in names]) - lib.center) * bc.SCALE
    w = np.array([lib.index[n]['n_vox'] for n in names], float)
    shell_arr = np.zeros(len(names), bool)
    # memes couleurs que les planches focus (video_explode : nuances par lobe, attribution gloutonne)
    cols, _ = rc.assign_colors(['GM'] * len(names), regions, cs, w, bc.COLORS['gm'], shell_arr,
                               spread=a.gm_shade_spread, hue_jit=a.gm_hue_jit)
    colors = dict(zip(names, cols)); shell = dict.fromkeys(names, False)
    rows = []
    for title, gsel, mode, expand, nolab_groups in GM_ROWS:
        sel = [i for i in range(len(names)) if gsel is None or groups[i] in gsel]
        nm = [names[i] for i in sel]
        nolab = [names[i] for i in sel if groups[i] in nolab_groups]
        sub = f'{len(nm) - len(nolab)} labels'
        rows.append(render_row('Left ' + title + (f' ({a.tag})' if a.tag and gsel is None else ''), sub, nm, lib, colors, shell, a.alpha_shell, mode,
                               [groups[i] for i in sel], GM_ROW_VIEWS.get(title, FULL_VIEWS),  # memes vues pour tous les lobes
                               expand=a.gm_expand if expand is None else expand,
                               legend_title=f'Left {title} labels', nolabel=nolab))
    W = max(r.width for r in rows)
    sheet = Image.new('RGB', (W, sum(r.height for r in rows)), (20, 20, 26)); y = 0
    for r in rows:
        sheet.paste(r, ((W - r.width) // 2, y)); y += r.height
    fn = os.path.join(a.out, 'doc_GM.png')
    sheet.save(fn)
    print('PLANCHE', fn)


def do_set(key):
    if key == 'GM':
        return do_gm()
    title, tissues, filt, shells = SETS[key]
    bc.setup_scene(tuple(a.tile), samples=a.samples)
    lib = bc.MeshLib(a.meshes)
    names = []
    for t in tissues:
        for n in sorted(lib.names('sub', tissue=t)):
            r = lib.index[n]['region']
            g = rc.region_group(t, r, (0.8, 0.8, 0.8))[0]
            if filt(t, r[2:], g):
                names.append(n)
    regions = [lib.index[n]['region'] for n in names]
    tis = [lib.index[n]['tissue'] for n in names]
    cs = (np.array([lib.index[n]['centroid'] for n in names]) - lib.center) * bc.SCALE
    w = np.array([lib.index[n]['n_vox'] for n in names], float)
    shell = np.array([r in shells for r in regions])
    base = bc.COLORS.get({'GM': 'gm', 'WM': 'wm', 'Cereb': 'cereb', 'Thal': 'thal', 'deep_nuclei': 'deep_nuclei',
                          'CSF': 'ventricles', 'Skull': 'skull', 'Head': 'head'}[tis[0]])
    cols, groups = rc.assign_colors(tis, [r[2:] for r in regions], cs, w, base, shell)
    gset = set(g for g, sh in zip(groups, shell) if not sh)
    if len(gset) == 1 and rc.region_group(tis[0], regions[0][2:], base)[2] in ('shade', 'radial'):
        ns = ~shell
        sc = rc.spread_colors(rc.region_group(tis[0], regions[0][2:], base)[1], cs[ns], w[ns])
        it = iter(sc)
        cols = [next(it) if not sh else c for c, sh in zip(cols, shell)]
    views = list(zip(a.views[0::2], a.views[1::2])) if a.views else VIEWS.get(key)
    row = render_row(title, f'{len(names)} labels', names, lib, dict(zip(names, cols)),
                     dict(zip(names, shell)), SHELL_ALPHA.get(key, a.alpha_shell), 'region', groups, views,
                     legend_title=f'{title} labels')
    fn = os.path.join(a.out, f'doc_{key}.png')
    row.save(fn)
    print('PLANCHE', fn)


os.makedirs(a.out, exist_ok=True)
bc.write_provenance(a.out, [os.path.abspath(__file__), bc.__file__, rc.__file__])
for key in sets:
    do_set(key)
