#!/usr/bin/env python
"""doc_explore.py : vues 3D etiquetees des labels SIAM pour la documentation, une serie par region.

Pour chaque ligne (GM_global, GM_frontal, ..., WM, Cereb, Thal, deep_nuclei, CSF, Skull, Head) :
  <out>/<ligne>/<ligne>_v<k>_az<angle>.png / .svg   n vues (azimut regulier entre 0 et 180 deg ;
                                                     0 = face, 90 = gauche, 180 = arriere)
  <out>/<ligne>/<ligne>_legend.png / .svg           legende 'num : nom'
Hemisphere gauche (labels L_*), numeros = ceux des dataset.json des modeles de region SIAM.
Le SVG contient le rendu 3D (image PNG integree) + les etiquettes et la legende en vectoriel.

Etapes (un seul executable) : 1) meshes des sous-regions depuis le volume de labels (python du venv,
torchio + marching cubes, mis en cache dans <out>/meshes) ; 2) rendu Blender (EEVEE), le script se
relance lui-meme dans Blender.

Exemple (dans ~/synthgen) :
  env -u PYTHONPATH .venv/bin/python video/doc_explore.py \
      -i test_data_synth/data/labels_full_r025/Svas_03_label_full_r025.nii.gz \
      -reg all -nbview 3 -extension 0.2 -o video/doc_explore/Svas_03
Options : -reg GM (toutes les lignes GM) | GM_frontal | WM | ... | all ; -nbview n ; -extension e ;
  -i volume de labels (training full label, ou volume fusionne d'une prediction SIAM) ; --csv table SIAM
  correspondant aux valeurs du volume (vascular par defaut, allen pour un volume allen) ; --res resolution
  des meshes (0.5 mm par defaut) ; --elev elevation des vues ; voir --help.
"""
import argparse, json, math, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import bpy  # noqa: F401
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False

GM_LOBES = ['frontal', 'parietal', 'temporal', 'occipital']
# ligne -> dict(tissues, groups (None = tous), shells, nolabel (groupes non etiquetes), mode, ext (multiplicateur),
#               hide (regions masquees), only (regions etiquetees seules), title)
ROWS = {'GM_global': dict(tissues=['GM'], mode='group', ext=0.0, title='GM')}
for lb in GM_LOBES:
    ROWS['GM_' + lb] = dict(tissues=['GM'], groups=[lb], title=lb.capitalize())
ROWS['GM_limbic_insula'] = dict(tissues=['GM'], groups=['limbic', 'insula', 'hippo', 'amygdala'],
                                nolabel=['hippo', 'amygdala'], title='Limbic / Insula')
ROWS['GM_hippo_amyg'] = dict(tissues=['GM'], groups=['hippo', 'amygdala'], ext=2.5, title='Hippocampus / Amygdala')
ROWS['WM_global'] = dict(tissues=['WM'], shells=['L_WM'], only=['L_WM'], ext=0.0, title='WM')
ROWS['WM'] = dict(tissues=['WM'], hide=['L_WM'], title='WM (without 18)')
ROWS['Cereb'] = dict(tissues=['Cereb'], title='Cerebellum')
ROWS['Thal'] = dict(tissues=['Thal'], shells=['L_thalamus'], title='Thalamus')
ROWS['deep_nuclei'] = dict(tissues=['deep_nuclei'], title='Deep nuclei')
ROWS['CSF'] = dict(tissues=['CSF'], shells=['L_CSF', 'L_Dura'], title='CSF')
ROWS['Skull'] = dict(tissues=['Skull'], title='Skull')
ROWS['Head'] = dict(tissues=['Head'], shells=['L_skin_epidermis', 'L_FAT_SKIN', 'L_BodyOther', 'L_BodyFat',
                                               'L_Muscles_Superior'], title='Head')
SHELL_ALPHA = {'CSF': 0.1, 'Thal': 0.15}


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-i', '--input', required=True, help='volume de labels (valeurs = colonne label de --csv)')
    ap.add_argument('-o', '--out', default=None, help='dossier de sortie (defaut video/doc_explore/<nom>)')
    ap.add_argument('-reg', '--reg', nargs='+', default=['all'],
                    help='lignes : all | GM | GM_frontal | WM | Cereb | ... (' + ' '.join(ROWS) + ')')
    ap.add_argument('-nbview', '--nbview', type=int, default=3, help='nombre de vues entre 0 et 180 deg')
    ap.add_argument('-extension', '--extension', type=float, default=0.2,
                    help='ecartement radial des sous-regions (lignes de lobe, regions ; pas les vues globales)')
    ap.add_argument('-elev', '--elev', type=float, default=0.0,
                    help='angle de la camera : 0 = vue sagittale (horizontale), 90 = vue du haut, entre les deux = oblique')
    ap.add_argument('-texture', '--texture', default='none',
                    help='texture de toutes les regions : ' + ' | '.join(['none', 'matte', 'glossy', 'noise_bump', 'cells',
                         'speckle', 'fibers', 'marble', 'skin', 'bone', 'glass', 'velvet']))
    ap.add_argument('--texture-map', default='',
                    help="texture par tissu, ex. 'GM=noise_bump,WM=fibers,Skull=bone' (prioritaire sur -texture)")
    ap.add_argument('--texture-scale', type=float, default=1.0, help='taille du motif (x)')
    ap.add_argument('--texture-strength', type=float, default=1.0)
    ap.add_argument('--az-start', type=float, default=0.0, help='azimut de la premiere vue (0 = face)')
    ap.add_argument('--az-span', type=float, default=180.0, help='tour autour de z parcouru en nbview pas')
    ap.add_argument('--csv', default=os.path.expanduser('~/SIAM/SIAMpred/vascular_All_label_remaps.csv'),
                    help='table SIAM des valeurs du volume (noms, tissus, lobes)')
    ap.add_argument('--siam-regions', default=os.path.expanduser('~/siam_params/siam_model_v04/regions'))
    ap.add_argument('--siam-glob', default=None, help="modeles de region pour les numeros (defaut selon --csv)")
    ap.add_argument('--res', type=float, default=0.5, help='resolution des meshes (mm) ; 0 = celle du volume')
    ap.add_argument('--remesh', action='store_true', help='recalculer les meshes meme s ils existent')
    ap.add_argument('--side', default='L_')
    ap.add_argument('--tile', type=int, nargs=2, default=[1200, 900], help='taille du rendu de chaque vue')
    ap.add_argument('--samples', type=int, default=32)
    ap.add_argument('--engine', default='CYCLES_CPU', choices=['EEVEE', 'CYCLES', 'CYCLES_CPU'],
                    help='CYCLES_CPU (defaut, sans GPU ni session X) ; EEVEE (GPU + DISPLAY) ; CYCLES (GPU CUDA)')
    ap.add_argument('--margin', type=float, default=1.05)
    ap.add_argument('--pad', type=float, default=0.03)
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--alpha-shell', type=float, default=0.25)
    ap.add_argument('--gm-shade-spread', type=float, default=0.14)
    ap.add_argument('--gm-hue-jit', type=float, default=0.035)
    ap.add_argument('--font', type=int, default=0, help='taille des numeros (0 = auto)')
    ap.add_argument('--blender', default='blender')
    ap.add_argument('--display', default=os.environ.get('DISPLAY_BLENDER', ':1'))
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = os.path.join(HERE, 'doc_explore', os.path.basename(a.input).split('.')[0])
    if a.siam_glob is None:
        a.siam_glob = '*GM_allen*' if 'allen' in os.path.basename(a.csv) else '*vascular*'
    return a


def rows_of(regs):
    out = []
    for r in regs:
        if r == 'all':
            out += list(ROWS)
        elif r in ROWS:
            out.append(r)
        else:
            sel = [k for k in ROWS if k.split('_')[0] == r]
            if not sel:
                raise SystemExit(f'region inconnue : {r} (choix : all, GM, {", ".join(ROWS)})')
            out += sel
    return list(dict.fromkeys(out))


# =========================================================== 1) meshes (python)
def make_meshes(a, rows):
    import numpy as np, pandas as pd, torch, torchio as tio
    from scipy import ndimage
    import make_meshes as mm
    mdir = os.path.join(a.out, 'meshes')
    os.makedirs(mdir, exist_ok=True)
    idx_f = os.path.join(mdir, 'index.json')
    index = json.load(open(idx_f)) if os.path.exists(idx_f) and not a.remesh else {}
    tissues = sorted({t for r in rows for t in ROWS[r]['tissues']})
    done = {v.get('tissue') for k, v in index.items() if k != '_meta'}
    todo = [t for t in tissues if t not in done]
    if not todo:
        print('meshes en cache :', mdir); return mdir
    d = pd.read_csv(a.csv)
    subj = tio.Subject(label=tio.LabelMap(a.input))
    if a.res:
        subj = tio.Resample(a.res)(subj)
    aff = subj.label.affine
    mm.VOX = float(np.abs(aff[:3, :3]).sum(0).mean())
    lab = subj.label.data[0].numpy().astype(np.int32)
    nz = np.argwhere(lab > 0)
    c_vox = (nz.min(0) + nz.max(0)) / 2.0
    index.setdefault('_meta', {}).update(input=os.path.abspath(a.input), csv=os.path.abspath(a.csv), res=a.res,
                                        center=(aff[:3, :3] @ c_vox + aff[:3, 3]).tolist())
    objs = ndimage.find_objects(lab)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    for t in todo:
        rows_t = d[(d.targetReg_Name == t) & d.Name.str.startswith(a.side)]
        for l, nm in zip(rows_t.label, rows_t.Name):
            l = int(l)
            if l - 1 >= len(objs) or objs[l - 1] is None:
                continue
            bb = objs[l - 1]
            v, f = mm.smooth_mesh(lab[bb] == l, [s.start for s in bb], aff, 1, 1.0, dev)
            if v is not None and len(f) > 50:
                mm.save(mdir, f'sub_{t}_{nm}', v, f, index, kind='sub', tissue=t, region=nm,
                        color=(0.8, 0.8, 0.8), n_vox=int((lab[bb] == l).sum()), label=l)
        torch.cuda.empty_cache()
    with open(idx_f, 'w') as fh:
        json.dump(index, fh, indent=1)
    return mdir


# =========================================================== 2) rendu (Blender)
def svg_write(path, png_path, W, H, tags, font_size, title=None):
    import base64
    b64 = base64.b64encode(open(png_path, 'rb').read()).decode()
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
         f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         f'<image x="0" y="0" width="{W}" height="{H}" xlink:href="data:image/png;base64,{b64}"/>']
    for (x0, y0, x1, y1), txt, rgb in tags:
        col = '#%02x%02x%02x' % tuple(int(255 * min(1, c)) for c in rgb)
        s.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" rx="6" '
                 f'fill="#46464c" fill-opacity="0.85" stroke="{col}" stroke-width="2"/>')
        s.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{(y0 + y1) / 2:.1f}" fill="#ffffff" font-family="sans-serif" '
                 f'font-size="{font_size}" text-anchor="middle" dominant-baseline="central">{txt}</text>')
    s.append('</svg>')
    open(path, 'w').write('\n'.join(s))


def place_tags(W, H, labs, font_size):
    """position des cartouches (sans chevauchement, decalage en spirale) -> [(box, txt, rgb)]."""
    from PIL import ImageFont, Image, ImageDraw
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()
    dr = ImageDraw.Draw(Image.new('RGB', (4, 4)))
    tags, boxes = [], []
    for x, y, txt, rgb in sorted(labs, key=lambda l: l[1]):
        px, py = x * W, y * H
        bw, bh = dr.textlength(txt, font=font) + 10, font_size + 8
        for k in range(60):
            r = 0 if k == 0 else 6 + 3 * k
            cx, cy = px + r * math.cos(k * 2.4), py + r * math.sin(k * 2.4)
            b = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
            if b[0] >= 0 and b[1] >= 0 and b[2] < W and b[3] < H and \
                    all(b[2] < q[0] or q[2] < b[0] or b[3] < q[1] or q[3] < b[1] for q in boxes):
                boxes.append(b); tags.append((b, txt, rgb)); break
    return tags, font


def draw_tags(im, tags, font):
    from PIL import Image, ImageDraw
    over = Image.new('RGBA', im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(over)
    for b, txt, rgb in tags:
        col = tuple(int(255 * min(1.0, c)) for c in rgb)
        dr.rounded_rectangle(b, radius=6, fill=(70, 70, 76, 215), outline=col + (255,), width=2)
        dr.text(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), txt, fill=(255, 255, 255, 255), font=font, anchor='mm')
    out = im.convert('RGBA'); out.alpha_composite(over)
    return out.convert('RGB')


def legend(path_base, title, ent):
    """legende 'num : nom' (pastille couleur) en PNG et SVG."""
    from PIL import Image, ImageDraw, ImageFont
    step, fs, tfs = 34, 24, 30
    try:
        lf = ImageFont.load_default(size=fs); tf = ImageFont.load_default(size=tfs)
    except TypeError:
        lf = tf = ImageFont.load_default()
    dr0 = ImageDraw.Draw(Image.new('RGB', (4, 4)))
    lines = [f'{n} : {m}' if n != '' else m for n, m, _ in ent]
    W = int(max([dr0.textlength(s, font=lf) for s in lines] + [dr0.textlength(title, font=tf)]) + step + 50)
    H = int(70 + step * len(ent) + 20)
    im = Image.new('RGB', (W, H), (32, 33, 43)); dr = ImageDraw.Draw(im)
    dr.text((16, 18), title, fill=(255, 255, 255), font=tf)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" fill="#20212b"/>',
           f'<text x="16" y="{18 + tfs * 0.8:.0f}" fill="#ffffff" font-family="sans-serif" font-size="{tfs}">{title}</text>']
    y = 70
    for (n, m, c), s in zip(ent, lines):
        col = tuple(int(255 * min(1.0, v)) for v in c)
        dr.rectangle([16, y + 4, 16 + step - 10, y + step - 6], fill=col)
        dr.text((16 + step, y + 2), s, fill=(235, 235, 235), font=lf)
        hexc = '#%02x%02x%02x' % col
        svg.append(f'<rect x="16" y="{y + 4}" width="{step - 10}" height="{step - 10}" fill="{hexc}"/>')
        svg.append(f'<text x="{16 + step}" y="{y + 2 + fs * 0.85:.0f}" fill="#ebebeb" font-family="sans-serif" '
                   f'font-size="{fs}">{s.replace("&", "&amp;")}</text>')
        y += step
    svg.append('</svg>')
    im.save(path_base + '.png')
    open(path_base + '.svg', 'w').write('\n'.join(svg))


def render(a, rows):
    import glob as _glob
    import blender_common as bc  # en premier : ajoute le numpy du venv au python de Blender
    import region_colors as rc
    import numpy as np
    from PIL import Image
    rc.lobes_from_csv(a.csv)
    num = {}
    for f in sorted(_glob.glob(os.path.join(a.siam_regions, a.siam_glob, '*', 'dataset.json'))):
        for k, v in json.load(open(f))['labels'].items():
            num.setdefault(k, int(v))
    mdir = os.path.join(a.out, 'meshes')
    # tour de az_span degres autour de z en nbview pas : az_k = az_start + k * az_span / nbview
    views = [a.az_start + k * a.az_span / a.nbview for k in range(a.nbview)]
    for row in rows:
        spec = dict(groups=None, shells=[], nolabel=[], mode='region', ext=1.0, hide=[], only=None)
        spec.update(ROWS[row])
        s = bc.setup_scene(tuple(a.tile), samples=a.samples, engine=a.engine)
        lib = bc.MeshLib(mdir)
        names = []
        for t in spec['tissues']:
            for n in sorted(lib.names('sub', tissue=t)):
                g = rc.region_group(t, lib.index[n]['region'][2:], (0.8, 0.8, 0.8))[0]
                if spec['groups'] is None or g in spec['groups']:
                    names.append(n)
        if not names:
            print('rien pour', row); continue
        regions = [lib.index[n]['region'] for n in names]
        tis = [lib.index[n]['tissue'] for n in names]
        cs = (np.array([lib.index[n]['centroid'] for n in names]) - lib.center) * bc.SCALE
        w = np.array([lib.index[n]['n_vox'] for n in names], float)
        shell = np.array([r in spec['shells'] for r in regions])
        base = bc.COLORS.get({'GM': 'gm', 'WM': 'wm', 'Cereb': 'cereb', 'Thal': 'thal', 'deep_nuclei': 'deep_nuclei',
                              'CSF': 'ventricles', 'Skull': 'skull', 'Head': 'head'}[tis[0]])
        if tis[0] == 'GM':
            # couleurs calculees sur toute la GM (memes couleurs dans toutes les lignes GM)
            alln = sorted(lib.names('sub', tissue='GM'))
            allc = (np.array([lib.index[n]['centroid'] for n in alln]) - lib.center) * bc.SCALE
            allw = np.array([lib.index[n]['n_vox'] for n in alln], float)
            cols_all, _ = rc.assign_colors(['GM'] * len(alln), [lib.index[n]['region'][2:] for n in alln], allc, allw,
                                           base, None, spread=a.gm_shade_spread, hue_jit=a.gm_hue_jit)
            cmap = dict(zip(alln, cols_all))
            cols = [cmap[n] for n in names]
        else:
            cols, groups_ = rc.assign_colors(tis, [r[2:] for r in regions], cs, w, base, shell)
            gset = set(g for g, sh in zip(groups_, shell) if not sh)
            if len(gset) == 1 and rc.region_group(tis[0], regions[0][2:], base)[2] in ('shade', 'radial'):
                sc = iter(rc.spread_colors(rc.region_group(tis[0], regions[0][2:], base)[1], cs[~shell], w[~shell]))
                cols = [next(sc) if not sh else c for c, sh in zip(cols, shell)]
        groups = [rc.region_group(t, r[2:], base)[0] for t, r in zip(tis, regions)]
        ash = SHELL_ALPHA.get(row, a.alpha_shell)
        obs = [lib.load(n, color=c, alpha=ash if sh else a.alpha) for n, c, sh in zip(names, cols, shell)]
        tmap = dict(kv.split('=') for kv in a.texture_map.split(',') if '=' in kv)
        for o, t_, sh in zip(obs, tis, shell):
            if not sh:
                bc.apply_texture(o, tmap.get(t_, a.texture), a.texture_scale, a.texture_strength)
        ext = a.extension * spec['ext']
        if ext:
            P = np.array([tuple(o.location) for o in obs]); Cr = (P * w[:, None]).sum(0) / w.sum()
            for o, p in zip(obs, P):
                o.location = tuple(p + ext * (p - Cr))
        hid = [o for o, r in zip(obs, regions) if r in spec['hide']]
        for o in hid:
            o.hide_render = o.hide_viewport = True
        vis = [o for o in obs if o not in hid]
        bpy.context.view_layer.update()
        piv, cam = bc.camera_rig()
        shells_obs = [o for o, sh in zip(obs, shell) if sh]
        ign = set(o.name for o in shells_obs)

        def disp(r):
            return r[2:].replace('_', ' ')
        items = [(o, str(num.get(r, '?')), c) for o, r, c, n, g in zip(obs, regions, cols, names, groups)
                 if g not in spec['nolabel'] and r not in spec['hide'] and (not spec['only'] or r in spec['only'])]
        odir = os.path.join(a.out, row); os.makedirs(odir, exist_ok=True)
        tmp = os.path.join(odir, '_tile.png')
        s.render.image_settings.file_format = 'PNG'; s.render.image_settings.color_mode = 'RGBA'
        s.render.film_transparent = True
        W, H = a.tile
        fsize = a.font or max(18, W // 38)
        for k, az in enumerate(views):
            piv.rotation_euler = (0, 0, math.radians(az))
            ctr, dd = bc.fit_visible(s, vis, s.frame_current, cam, margin=a.margin, elev_deg=a.elev)
            piv.location = tuple(ctr)
            e = math.radians(a.elev)
            cam.location = (0, dd * math.cos(e), dd * math.sin(e))
            bpy.context.view_layer.update()
            s.render.filepath = tmp
            bpy.ops.render.render(write_still=True)
            im = Image.open(tmp).convert('RGBA')
            if spec['mode'] == 'group':  # une etiquette par lobe (plus grosse region visible)
                li = []
                for g in dict.fromkeys(groups):
                    idx = sorted([i for i in range(len(names)) if groups[i] == g], key=lambda i: -w[i])
                    for i in idx:
                        p = bc.visible_anchor(s, cam, obs[i], ign, n=24)
                        if p is not None:
                            li.append((tuple(p), {'hippo': 'hippocampus'}.get(g, g),
                                       rc.region_group('GM', regions[i][2:], base)[1])); break
                labs = bc.project_labels(s, cam, li)
            else:
                labs = bc.project_labels(s, cam, items, occlusion_ignore=shells_obs)
            im, labs = autocrop(im, labs, a.pad, H)
            flat = bc.flatten(im)
            tags, font = place_tags(flat.width, flat.height, labs, fsize)
            stem = os.path.join(odir, f'{row}_v{k + 1}_az{int(round(az)):03d}')
            raw = stem + '_render.png'
            flat.save(raw)
            draw_tags(flat, tags, font).save(stem + '.png')
            svg_write(stem + '.svg', raw, flat.width, flat.height, tags, fsize)
            os.remove(raw)
        os.remove(tmp)
        for o in hid:
            o.hide_render = o.hide_viewport = False
        side = 'Left' if a.side == 'L_' else 'Right'
        if spec['mode'] == 'group':
            ent = [('', {'hippo': 'hippocampus'}.get(g, g), rc.region_group('GM', regions[groups.index(g)][2:], base)[1])
                   for g in dict.fromkeys(groups)]
        else:
            ent = sorted([(num.get(r, 9999), disp(r), c) for r, c, g in zip(regions, cols, groups)
                          if g not in spec['nolabel'] and r not in spec['hide'] and (not spec['only'] or r in spec['only'])])
        legend(os.path.join(odir, f'{row}_legend'), f'{side} {spec["title"]} labels', ent)
        print('LIGNE', row, len(names), 'regions ->', odir)


def autocrop(im, labs, pad, H):
    """recadrage sur la silhouette, hauteur H, largeur selon la forme ; coordonnees d'etiquettes transformees."""
    import numpy as np
    from PIL import Image
    W0, H0 = im.size
    al = np.asarray(im)[:, :, 3] > 8
    ys, xs = np.nonzero(al)
    if len(xs) == 0:
        return im, labs
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = (x1 - x0) * (1 + 2 * pad) + 4, (y1 - y0) * (1 + 2 * pad) + 4
    Wn = int(np.clip(bw / bh * H, 0.35 * H, 2.2 * H))
    sc = max(bw / Wn, bh / H)
    cw, ch = Wn * sc, H * sc
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
    out = im.transform((Wn, H), Image.EXTENT, box, resample=Image.BICUBIC)
    return out, [(((x * W0) - box[0]) / cw, ((y * H0) - box[1]) / ch, t, c) for x, y, t, c in labs]


# =========================================================== main
if __name__ == '__main__':
    if IN_BLENDER:
        import bpy  # noqa: F811
        argv = sys.argv[sys.argv.index('--') + 1:]
        a = parse(argv)
        render(a, rows_of(a.reg))
    else:
        a = parse(sys.argv[1:])
        rows = rows_of(a.reg)
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, 'command.sh'), 'w') as fh:
            fh.write('#!/bin/bash\n# commande qui a produit ce dossier (lancer depuis ~/synthgen)\n')
            fh.write(f'cd {os.getcwd()}\nenv -u PYTHONPATH {sys.executable} ' +
                     ' '.join(repr(x) if ' ' in x else x for x in sys.argv) + '\n')
        make_meshes(a, rows)
        env = dict(os.environ, DISPLAY=a.display)
        env.pop('PYTHONPATH', None)
        cmd = [a.blender, '-b', '--factory-startup', '-P', os.path.abspath(__file__), '--'] + sys.argv[1:]
        if '-o' not in sys.argv and '--out' not in sys.argv:
            cmd += ['-o', a.out]
        r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in r.stdout.splitlines():
            if line.startswith(('LIGNE', 'rien', 'Traceback', 'Error')) or 'Error' in line:
                print(line)
        if r.returncode:
            print(r.stdout[-3000:]); sys.exit(r.returncode)
        print('sorties :', a.out)
