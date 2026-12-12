"""Fonctions communes pour les videos Blender (a importer depuis un script lance par
`blender -b --factory-startup -P video/video_xxx.py -- ...`).

Unites : les meshes sont en mm (RAS monde), charges avec SCALE=0.01 (1 unite = 10 cm),
recentres sur le centre de la tete. Axe Z Blender = S, Y = A, X = R.
"""
import bpy, json, math, os, shutil, sys, glob
# le blender Debian utilise le python systeme sans numpy : on prend celui du venv synthgen (py3.12)
_VENV = os.environ.get('SYNTHGEN_SITE', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       '..', '.venv', 'lib', 'python3.12', 'site-packages'))
try:
    import numpy as np
except ImportError:
    sys.path.append(os.path.abspath(_VENV))
    import numpy as np
from mathutils import Vector

SCALE = 0.01

# couleurs des couches (remplacent celles de index.json) : WM jaune pale, crane legerement vert
COLORS = {
    'head': (0.85, 0.66, 0.55), 'vessels_head': (0.75, 0.05, 0.05), 'skull': (0.86, 0.91, 0.78),
    'dura': (0.55, 0.65, 0.95), 'vessels_brain': (0.80, 0.08, 0.08), 'gm': (0.80, 0.55, 0.55),
    'wm': (0.97, 0.93, 0.72), 'cereb': (0.85, 0.65, 0.35), 'thal': (0.30, 0.70, 0.40),
    'deep_nuclei': (0.35, 0.55, 0.90), 'ventricles': (0.40, 0.85, 0.95),
}


def parse_args(parser):
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    return parser.parse_args(argv)


def srgb2lin(c):
    return tuple(float(x) ** 2.2 for x in c)


# ---------------------------------------------------------------- scene -----
def setup_scene(res=(1920, 1080), fps=30, engine='EEVEE', samples=64, bg=(0.02, 0.02, 0.03), soft_shadows=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.resolution_x, s.render.resolution_y = res
    s.render.resolution_percentage = 100
    s.render.fps = fps
    s.view_settings.view_transform = 'Standard'
    if engine in ('CYCLES', 'CYCLES_CPU'):
        s.render.engine = 'CYCLES'
        if engine == 'CYCLES':
            p = bpy.context.preferences.addons['cycles'].preferences
            p.compute_device_type = 'CUDA'; p.get_devices()
            for d in p.devices:
                d.use = d.type == 'CUDA'
            s.cycles.device = 'GPU'
        else:  # sans GPU / sans contexte OpenGL (ex. pilote NVIDIA en cours de mise a jour)
            s.cycles.device = 'CPU'
        s.cycles.samples = samples
        s.cycles.use_denoising = False
        s.cycles.transparent_max_bounces = 64
    else:
        s.render.engine = 'BLENDER_EEVEE'
        s.eevee.taa_render_samples = samples
        s.eevee.use_gtao = True
        s.eevee.gtao_distance = 0.3
        s.eevee.use_soft_shadows = soft_shadows
    w = bpy.data.worlds.new('world'); s.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs[0].default_value = (*bg, 1)
    w.node_tree.nodes['Background'].inputs[1].default_value = 1.0
    return s


def set_output(s, out_dir, name, frame_end):
    s.frame_start, s.frame_end = 1, frame_end
    s.render.image_settings.file_format = 'FFMPEG'
    s.render.ffmpeg.format = 'MPEG4'
    s.render.ffmpeg.codec = 'H264'
    s.render.ffmpeg.constant_rate_factor = 'HIGH'
    s.render.ffmpeg.ffmpeg_preset = 'GOOD'
    s.render.filepath = os.path.join(out_dir, name + '_')


def render(s, out_dir, name, save_blend=True, preview_frames=None):
    """Rend l'animation (mp4) ; si preview_frames, rend seulement ces frames en png."""
    os.makedirs(out_dir, exist_ok=True)
    if save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, name + '.blend'))
    if preview_frames:
        fmt = s.render.image_settings.file_format
        s.render.image_settings.file_format = 'PNG'
        for f in preview_frames:
            s.frame_set(f)
            s.render.filepath = os.path.join(out_dir, f'preview_{name}_{f:04d}.png')
            bpy.ops.render.render(write_still=True)
        s.render.image_settings.file_format = fmt
        return
    bpy.ops.render.render(animation=True)
    for f in glob.glob(os.path.join(out_dir, name + '_*.mp4')):
        os.replace(f, os.path.join(out_dir, name + '.mp4'))


def write_provenance(out_dir, scripts):
    """Copie les scripts et la commande exacte dans le dossier de la video."""
    os.makedirs(out_dir, exist_ok=True)
    for sc in scripts:
        shutil.copy(sc, out_dir)
    blender_args = ' '.join(a if ' ' not in a else repr(a) for a in sys.argv)
    with open(os.path.join(out_dir, 'command.sh'), 'w') as fh:
        fh.write('#!/bin/bash\n# commande qui a produit cette video (lancer depuis ~/synthgen)\n')
        fh.write('# DISPLAY=:1 : EEVEE a besoin d\'un contexte OpenGL (session X de la machine)\n')
        fh.write(f'cd {os.getcwd()}\nDISPLAY=${{DISPLAY_BLENDER:-:1}} {blender_args}\n')


# ---------------------------------------------------------------- meshes ----
class MeshLib:
    def __init__(self, mesh_dir):
        self.dir = mesh_dir
        self.index = json.load(open(os.path.join(mesh_dir, 'index.json')))
        if 'center' in self.index.get('_meta', {}):  # meshes de doc_explore.py
            self.center = np.asarray(self.index['_meta']['center'], float)
        else:
            z = np.load(os.path.join(mesh_dir, 'layer_head.npz'))['verts']
            self.center = (z.min(0) + z.max(0)) / 2.0  # centre bbox tete (mm)
        self.coll = bpy.context.scene.collection
        self.bbox = {}

    def names(self, kind=None, **filt):
        out = []
        for k, v in self.index.items():
            if k.startswith('_') or (kind and v.get('kind') != kind):
                continue
            if all(v.get(a) == b for a, b in filt.items()):
                out.append(k)
        return out

    def load(self, name, color=None, alpha=1.0, roughness=0.45, parent=None, zcut=None,
             obj_name=None):
        """zcut (unites blender) : supprime les faces ayant un sommet sous ce z (coupe du cou)."""
        z = np.load(os.path.join(self.dir, name + '.npz'))
        v = (z['verts'] - self.center) * SCALE
        f = z['faces']
        if zcut is not None:
            f = f[(v[f, 2] >= zcut).all(1)]
            used = np.unique(f)
            remap = np.full(len(v), -1, np.int64); remap[used] = np.arange(len(used))
            v, f = v[used], remap[f]
            if len(f) == 0:
                return None
        c = v.mean(0)
        v = v - c
        self.bbox[name] = (v.min(0) + c, v.max(0) + c)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(v)); me.vertices.foreach_set('co', v.astype(np.float32).ravel())
        me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.astype(np.int32).ravel())
        me.polygons.add(len(f))
        me.polygons.foreach_set('loop_start', np.arange(0, f.size, 3, dtype=np.int32))
        me.update(calc_edges=True)
        me.polygons.foreach_set('use_smooth', np.ones(len(f), dtype=bool))
        ob = bpy.data.objects.new(obj_name or name, me)
        self.bbox[ob.name] = self.bbox[name]
        self.coll.objects.link(ob)
        ob.location = Vector(c)
        if parent is not None:
            ob.parent = parent
            ob.matrix_parent_inverse = parent.matrix_world.inverted()
        info = self.index[name]
        col = color if color is not None else COLORS.get(info.get('layer'), info.get('color', (0.8, 0.8, 0.8)))
        ob.data.materials.append(make_material(name, col, alpha, roughness))
        return ob


def make_material(name, color, alpha=1.0, roughness=0.45):
    m = bpy.data.materials.new('mat_' + name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*srgb2lin(color), 1)
    b.inputs['Roughness'].default_value = roughness
    b.inputs['Alpha'].default_value = alpha
    # HASHED : transparence dithered, pas de probleme de tri entre objets (converge avec les samples)
    m.blend_method = 'HASHED'
    m.shadow_method = 'HASHED'
    return m


def alpha_socket(ob):
    return ob.active_material.node_tree.nodes['Principled BSDF'].inputs['Alpha']


def key_alpha(ob, frame, value):
    a = alpha_socket(ob)
    a.default_value = value
    a.keyframe_insert('default_value', frame=frame)


def key_hide(ob, frame, hidden):
    ob.hide_render = hidden
    ob.keyframe_insert('hide_render', frame=frame)
    ob.hide_viewport = hidden
    ob.keyframe_insert('hide_viewport', frame=frame)


def fade(ob, f0, f1, a0, a1):
    key_alpha(ob, f0, a0)
    key_alpha(ob, f1, a1)
    if a1 <= 0.0:
        key_hide(ob, 1, False)
        key_hide(ob, f1 + 1, True)


def set_linear(ob_or_data, path=None):
    ad = ob_or_data.animation_data
    if ad and ad.action:
        for fc in ad.action.fcurves:
            if path and fc.data_path != path:
                continue
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'


# ---------------------------------------------------------------- camera ----
def camera_rig(target=(0, 0, 0), lens=50):
    """Pivot (empty) au centre + camera enfant qui le vise ; lumieres attachees a la camera."""
    piv = bpy.data.objects.new('cam_pivot', None)
    bpy.context.scene.collection.objects.link(piv)
    piv.location = Vector(target)
    cd = bpy.data.cameras.new('cam'); cd.lens = lens; cd.clip_start = 0.05; cd.clip_end = 200
    cam = bpy.data.objects.new('cam', cd)
    bpy.context.scene.collection.objects.link(cam)
    cam.parent = piv
    tr = cam.constraints.new('TRACK_TO'); tr.target = piv
    tr.track_axis = 'TRACK_NEGATIVE_Z'; tr.up_axis = 'UP_Y'
    bpy.context.scene.camera = cam
    # lumieres : key (haut gauche), fill (droite), rim (derriere) - suivent la camera
    for nm, loc, energy, size in (('key', (-3, 4, 2), 550, 4), ('fill', (4, 1, 0), 180, 6),
                                  ('rim', (0, 5, -6), 300, 4)):
        ld = bpy.data.lights.new(nm, 'AREA'); ld.energy = energy; ld.size = size
        lo = bpy.data.objects.new(nm, ld); bpy.context.scene.collection.objects.link(lo)
        lo.parent = cam; lo.location = loc
        t = lo.constraints.new('TRACK_TO'); t.target = piv
        t.track_axis = 'TRACK_NEGATIVE_Z'; t.up_axis = 'UP_Y'
    return piv, cam


def key_orbit(piv, f0, f1, turns=1.0, start_deg=0.0):
    """Rotation lineaire du pivot autour de Z (0 deg = camera devant le visage, cote +Y)."""
    piv.rotation_euler = (0, 0, math.radians(start_deg))
    piv.keyframe_insert('rotation_euler', index=2, frame=f0)
    piv.rotation_euler = (0, 0, math.radians(start_deg + 360 * turns))
    piv.keyframe_insert('rotation_euler', index=2, frame=f1)
    set_linear(piv, 'rotation_euler')


def key_cam(cam, frame, dist, elev_deg):
    """Camera a distance `dist` du pivot, elevation elev_deg, cote +Y (anterieur) du pivot."""
    e = math.radians(elev_deg)
    cam.location = (0, dist * math.cos(e), dist * math.sin(e))
    cam.keyframe_insert('location', frame=frame)


def fit_distance(radius, cam, margin=1.1):
    s = bpy.context.scene
    aspect = s.render.resolution_x / s.render.resolution_y
    sensor = cam.data.sensor_width
    hfov = 2 * math.atan(sensor / 2 / cam.data.lens)
    vfov = 2 * math.atan(math.tan(hfov / 2) / aspect)
    return margin * radius / math.sin(min(hfov, vfov) / 2)


def fit_visible(s, objs, frame, cam, margin=1.05, elev_deg=20.0):
    """Centre et distance camera pour cadrer serre les objets visibles a `frame`, quel que soit
    l'angle d'orbite (rayon horizontal max autour du centre, hauteur)."""
    s.frame_set(frame)
    pts = []
    for o in objs:
        if o is None or o.hide_render:
            continue
        mw = o.matrix_world
        pts += [tuple(mw @ Vector(c)) for c in o.bound_box]
    pts = np.array(pts)
    lo, hi = pts.min(0), pts.max(0)
    c = (lo + hi) / 2
    rh = float(np.sqrt(((pts[:, :2] - c[:2]) ** 2).sum(1)).max())
    rv = float(hi[2] - lo[2]) / 2
    aspect = s.render.resolution_x / s.render.resolution_y
    hfov = 2 * math.atan(cam.data.sensor_width / 2 / cam.data.lens)
    vfov = 2 * math.atan(math.tan(hfov / 2) / aspect)
    e = math.radians(elev_deg)
    # hauteur apparente ~ rv*cos(e) + rh*sin(e)
    d = max(rh / math.tan(hfov / 2), (rv * math.cos(e) + rh * abs(math.sin(e))) / math.tan(vfov / 2))
    return c, margin * d + rh * 0.25


def bbox_union(lib, names):
    lo = np.min([lib.bbox[n][0] for n in names], 0)
    hi = np.max([lib.bbox[n][1] for n in names], 0)
    return lo, hi


# ---------------------------------------------------------------- etiquettes --
def visible_anchor(s, cam, ob, ignore_names, n=48):
    """Point visible de l'objet depuis la camera (lancer de rayons vers des sommets echantillonnes,
    en traversant les objets ignores = contexte transparent) ; None si l'objet est cache."""
    dg = bpy.context.evaluated_depsgraph_get()
    mw = ob.matrix_world
    nv = len(ob.data.vertices)
    co = np.empty(nv * 3, np.float32); ob.data.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)[np.linspace(0, nv - 1, min(n, nv)).astype(int)]
    cen = co.mean(0)
    co = co[np.argsort(((co - cen) ** 2).sum(1))]  # d'abord les sommets proches du centre
    origin = cam.matrix_world.translation.copy()
    for v in co:
        wv = mw @ Vector(v)
        dvec = wv - origin
        dirn = dvec.normalized()
        o, remaining = origin.copy(), dvec.length + 1e-3
        for _ in range(30):
            hit, loc, nrm, idx, hobj, _m = s.ray_cast(dg, o, dirn, distance=remaining)
            if not hit:
                return wv
            name = hobj.original.name if hobj.original else hobj.name
            if name == ob.name:
                return loc
            if name in ignore_names:
                step = (loc - o).length + 1e-4
                o = o + dirn * step
                remaining -= step
                continue
            break  # un autre objet cible est devant
    return None


def project_labels(s, cam, items, occlusion_ignore=None):
    """items : liste (objet, texte, rgb). Renvoie [(x, y, texte, rgb)] en coordonnees image
    normalisees (0..1, origine en haut a gauche) pour les objets visibles devant la camera.
    Avec occlusion_ignore (liste d'objets traverses), les objets caches sont omis et la fleche
    pointe sur une partie visible."""
    from bpy_extras.object_utils import world_to_camera_view
    bpy.context.view_layer.update()
    ign = set(o.name for o in (occlusion_ignore or []))
    out = []
    for ob, txt, rgb in items:
        if isinstance(ob, (tuple, list)):  # point 3D (etiquette de groupe)
            pos = Vector(ob)
        else:
            if ob.hide_render:
                continue
            pos = ob.matrix_world.translation
            if occlusion_ignore is not None:
                pos = visible_anchor(s, cam, ob, ign)
                if pos is None:
                    continue
        co = world_to_camera_view(s, cam, pos)
        if co.z > 0 and 0 <= co.x <= 1 and 0 <= co.y <= 1:
            out.append((co.x, 1 - co.y, txt, rgb))
    return out


def draw_labels(im, labs, font_size=11):
    """Etiquettes en colonnes sur les bords gauche / droit (selon le cote de l'objet), triees en y et
    espacees regulierement (pas de chevauchement), trait de rappel jusqu'au centre de la region."""
    from PIL import ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()
    W, H = im.size
    dr = ImageDraw.Draw(im)
    step = font_size + 2
    for side in ('L', 'R'):
        lab = sorted([l for l in labs if (l[0] < 0.5) == (side == 'L')], key=lambda l: l[1])
        if not lab:
            continue
        ys = []
        for x, y, txt, rgb in lab:
            yy = max(y * H - font_size / 2, (ys[-1] + step) if ys else 2)
            ys.append(yy)
        over = ys[-1] - (H - step)
        if over > 0:  # tasse vers le haut, puis repartit si necessaire
            ys = [yy - over for yy in ys]
            for k in range(len(ys)):
                ys[k] = max(ys[k], 2 + k * step)
        if ys[-1] > H - step:
            ys = list(np.linspace(2, H - step, len(ys)))
        for (x, y, txt, rgb), ly in zip(lab, ys):
            px, py = x * W, y * H
            tw = dr.textlength(txt, font=font)
            lx = 4 if side == 'L' else W - 4 - tw
            ax = lx + tw + 3 if side == 'L' else lx - 3
            col = tuple(int(255 * min(1.0, c * 1.1)) for c in rgb)
            dr.line([(ax, ly + font_size / 2), (px, py)], fill=col, width=1)
            dr.ellipse([px - 2, py - 2, px + 2, py + 2], fill=col)
            dr.text((lx, ly), txt, fill=(235, 235, 235), font=font)
    return im


def flatten(im_rgba, bg=(32, 33, 43)):
    from PIL import Image
    out = Image.new('RGB', im_rgba.size, bg)
    out.paste(im_rgba, (0, 0), im_rgba)
    return out


def draw_labels_on(im_rgba, labs, font_size=20, bg=(32, 33, 43)):
    """Etiquettes posees directement sur la structure (sans fleche) : numero en gros, cartouche gris
    semi-transparent ; en cas de chevauchement, decalage en spirale autour du point."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()
    W, H = im_rgba.size
    base = Image.new('RGBA', (W, H), bg + (255,))
    base.alpha_composite(im_rgba)
    over = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(over)
    boxes = []
    for x, y, txt, rgb in sorted(labs, key=lambda l: l[1]):
        px, py = x * W, y * H
        tw = dr.textlength(txt, font=font); th = font_size
        bw, bh = tw + 10, th + 8
        placed = None
        for k in range(60):
            r = 0 if k == 0 else 6 + 3 * k
            ang = k * 2.4
            cx, cy = px + r * math.cos(ang), py + r * math.sin(ang)
            b = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
            if b[0] >= 0 and b[1] >= 0 and b[2] < W and b[3] < H and \
                    all(b[2] < q[0] or q[2] < b[0] or b[3] < q[1] or q[3] < b[1] for q in boxes):
                placed = b; break
        if placed is None:
            continue
        boxes.append(placed)
        col = tuple(int(255 * min(1.0, c)) for c in rgb)
        dr.rounded_rectangle(placed, radius=6, fill=(70, 70, 76, 215), outline=col + (255,), width=2)
        dr.text((placed[0] + 5, placed[1] + 3), txt, fill=(255, 255, 255, 255), font=font)
    base.alpha_composite(over)
    return base.convert('RGB')


def draw_labels_near(im_rgba, labs, font_size=14, bg=(32, 33, 43), gap=10):
    """Etiquettes courtes posees juste a la sortie de la silhouette (alpha du rendu) dans la direction
    centre-de-l'objet -> ancre, traits courts, sans chevauchement (essais en tournant). Renvoie RGB."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()
    W, H = im_rgba.size
    alpha = np.asarray(im_rgba)[:, :, 3] > 8
    ys, xs = np.nonzero(alpha)
    cx, cy = (xs.mean(), ys.mean()) if len(xs) else (W / 2, H / 2)
    out = Image.new('RGB', (W, H), bg)
    out.paste(im_rgba, (0, 0), im_rgba)
    dr = ImageDraw.Draw(out)
    boxes = []

    def free(b):
        return all(b[2] < q[0] or q[2] < b[0] or b[3] < q[1] or q[3] < b[1] for q in boxes) and \
            0 <= b[0] and b[2] < W and 0 <= b[1] and b[3] < H

    for x, y, txt, rgb in sorted(labs, key=lambda l: l[1]):
        px, py = x * W, y * H
        tw = dr.textlength(txt, font=font); th = font_size
        d0 = np.array([px - cx, py - cy]); n0 = np.linalg.norm(d0)
        d0 = d0 / n0 if n0 > 1e-3 else np.array([1.0, 0.0])
        placed = None
        for k in range(24):  # angle 0, +15, -15, +30, ...
            ang = math.radians(15 * ((k + 1) // 2) * (1 if k % 2 else -1))
            d = np.array([d0[0] * math.cos(ang) - d0[1] * math.sin(ang), d0[0] * math.sin(ang) + d0[1] * math.cos(ang)])
            qx, qy, outside = px, py, 0
            for _ in range(int(max(W, H))):  # sortie de la silhouette
                qx += d[0]; qy += d[1]
                ix, iy = int(qx), int(qy)
                if not (0 <= ix < W and 0 <= iy < H):
                    break
                outside = outside + 1 if not alpha[iy, ix] else 0
                if outside >= 3:
                    break
            tx = qx + d[0] * gap + (0 if d[0] >= 0 else -tw)
            ty = qy + d[1] * gap - th / 2
            b = (tx - 2, ty - 1, tx + tw + 2, ty + th + 2)
            if free(b):
                placed = (tx, ty, b, d); break
        if placed is None:
            continue
        tx, ty, b, d = placed
        boxes.append(b)
        col = tuple(int(255 * min(1.0, c * 1.1)) for c in rgb)
        ex = b[0] if d[0] >= 0 else b[2]
        dr.line([(px, py), (ex, ty + th / 2)], fill=col, width=2)
        dr.ellipse([px - 3, py - 3, px + 3, py + 3], fill=col, outline=(0, 0, 0))
        dr.text((tx, ty), txt, fill=(245, 245, 245), font=font, stroke_width=2, stroke_fill=(20, 20, 26))
    return out


# ---------------------------------------------------------------- planches --
def planche(s, piv, rows, out_dir, name, n_angles=6, start_deg=0.0, tile=(640, 360),
            labels=None, label_cols=(), only_label_cols=False, title_on_tiles=False):
    """Planche PNG : une ligne par scene (label, frame), n_angles colonnes sur le tour.
    L'orbite animee du pivot est remplacee par des angles fixes."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=26)
    except TypeError:
        font = ImageFont.load_default()
    os.makedirs(out_dir, exist_ok=True)
    ad = piv.animation_data
    if ad and ad.action:
        for fc in list(ad.action.fcurves):
            if fc.data_path == 'rotation_euler':
                ad.action.fcurves.remove(fc)
    s.render.resolution_x, s.render.resolution_y = tile
    s.render.image_settings.file_format = 'PNG'
    tmp = os.path.join(out_dir, '_tile.png')
    W, H = tile
    lab_w = 300
    cols = [c for c in range(n_angles) if c in label_cols] if only_label_cols else list(range(n_angles))
    sheet = Image.new('RGB', (lab_w + W * len(cols), H * len(rows)), (20, 20, 26))
    dr = ImageDraw.Draw(sheet)
    for r, (label, frame) in enumerate(rows):
        dr.text((10, r * H + H // 2 - 6), label if callable(frame) else f'{label}\n(frame {frame})', fill=(230, 230, 230), font=font)
        for k, c in enumerate(cols):
            ang = start_deg + 360.0 * c / n_angles
            if callable(frame):
                frame()  # met la scene dans l'etat voulu (planche sans animation)
            else:
                s.frame_set(frame)
            piv.rotation_euler = (0, 0, math.radians(ang))
            s.render.filepath = tmp
            bpy.ops.render.render(write_still=True)
            im = Image.open(tmp).convert('RGB')
            if labels is not None and c in label_cols:
                im = draw_labels(im, labels(), font_size=max(11, W // 64))
            sheet.paste(im, (lab_w + k * W, r * H))
            if title_on_tiles and k == len(cols) // 2:
                ttl = label.replace('\n', ' ')
                try:
                    tf = ImageFont.load_default(size=max(24, W // 28))
                except TypeError:
                    tf = font
                tw = dr.textlength(ttl, font=tf)
                dr.text((lab_w + k * W + W / 2 - tw / 2, r * H + 8), ttl, fill=(255, 255, 255), font=tf)
            if r == 0:
                dr.text((lab_w + k * W + 8, 6), f'{ang:.0f} deg', fill=(200, 200, 200), font=font)
    os.remove(tmp)
    fn = os.path.join(out_dir, name + '.png')
    sheet.save(fn)
    print('PLANCHE', fn)
    return fn


# ---------------------------------------------------------------- textures --
TEXTURES = ['none', 'matte', 'glossy', 'noise_bump', 'cells', 'cells_fine', 'cells_large', 'speckle', 'fibers', 'marble',
            'skin', 'skin_strong', 'skin_wrinkle', 'bone', 'porous', 'ivory',
            'glass', 'velvet']


def _inp(node, *names):
    for n in names:
        if n in node.inputs:
            return node.inputs[n]
    return None


def apply_texture(ob, kind, scale=1.0, strength=1.0):
    """Texture procedurale sur le materiau Principled de l'objet (Cycles / EEVEE).
    kind : voir TEXTURES. scale : taille du motif (1 = ~ quelques mm), strength : intensite du relief/couleur."""
    if kind in (None, '', 'none'):
        return
    m = ob.active_material
    nt = m.node_tree
    b = nt.nodes['Principled BSDF']
    base = tuple(b.inputs['Base Color'].default_value)
    rough = b.inputs['Roughness']
    tc = nt.nodes.new('ShaderNodeTexCoord')
    mp = nt.nodes.new('ShaderNodeMapping')
    nt.links.new(tc.outputs['Object'], mp.inputs['Vector'])
    s = 1.0 / max(scale, 1e-3)
    mp.inputs['Scale'].default_value = (s, s, s)

    def bump(height_socket, dist=0.004, st=0.6):
        bp = nt.nodes.new('ShaderNodeBump')
        bp.inputs['Strength'].default_value = min(1.0, st * strength)
        bp.inputs['Distance'].default_value = dist
        nt.links.new(height_socket, bp.inputs['Height'])
        nt.links.new(bp.outputs['Normal'], b.inputs['Normal'])

    def tint(fac_socket, k_dark=0.7, k_light=1.15):
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].color = tuple(min(1, c * k_dark) for c in base[:3]) + (1,)
        ramp.color_ramp.elements[1].color = tuple(min(1, c * k_light) for c in base[:3]) + (1,)
        nt.links.new(fac_socket, ramp.inputs['Fac'])
        nt.links.new(ramp.outputs['Color'], b.inputs['Base Color'])

    if kind == 'matte':
        rough.default_value = 0.9
    elif kind == 'glossy':
        rough.default_value = 0.18
        sp = _inp(b, 'Specular IOR Level', 'Specular')
        if sp is not None:
            sp.default_value = 0.8
    elif kind == 'noise_bump':  # relief irregulier doux (cortex)
        nz = nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 60.0
        nz.inputs['Detail'].default_value = 6.0
        nt.links.new(mp.outputs['Vector'], nz.inputs['Vector'])
        bump(nz.outputs['Fac'], st=0.5); tint(nz.outputs['Fac'], 0.85, 1.08)
    elif kind in ('cells', 'cells_fine', 'cells_large'):  # cellules (voronoi) en couleur + relief
        sc_, st_, dk, lt = {'cells': (80.0, 0.4, 0.8, 1.12), 'cells_fine': (200.0, 0.3, 0.86, 1.08),
                            'cells_large': (35.0, 0.6, 0.68, 1.2)}[kind]
        vo = nt.nodes.new('ShaderNodeTexVoronoi'); vo.inputs['Scale'].default_value = sc_
        nt.links.new(mp.outputs['Vector'], vo.inputs['Vector'])
        bump(vo.outputs['Distance'], st=st_); tint(vo.outputs['Distance'], dk, lt)
    elif kind == 'speckle':  # mouchetures fines
        nz = nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 400.0
        nz.inputs['Detail'].default_value = 2.0
        nt.links.new(mp.outputs['Vector'], nz.inputs['Vector'])
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].position = 0.55; ramp.color_ramp.elements[1].position = 0.62
        ramp.color_ramp.elements[0].color = base
        ramp.color_ramp.elements[1].color = tuple(c * 0.55 for c in base[:3]) + (1,)
        nt.links.new(nz.outputs['Fac'], ramp.inputs['Fac'])
        nt.links.new(ramp.outputs['Color'], b.inputs['Base Color'])
    elif kind == 'fibers':  # stries (faisceaux de fibres, lobules)
        wv = nt.nodes.new('ShaderNodeTexWave'); wv.inputs['Scale'].default_value = 40.0
        wv.inputs['Distortion'].default_value = 4.0; wv.inputs['Detail'].default_value = 3.0
        nt.links.new(mp.outputs['Vector'], wv.inputs['Vector'])
        bump(wv.outputs['Fac'], st=0.35); tint(wv.outputs['Fac'], 0.82, 1.1)
    elif kind == 'marble':
        nz = nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 8.0
        nz.inputs['Detail'].default_value = 12.0; nz.inputs['Distortion'].default_value = 6.0
        nt.links.new(mp.outputs['Vector'], nz.inputs['Vector'])
        tint(nz.outputs['Fac'], 0.5, 1.35); rough.default_value = 0.25
    elif kind in ('skin', 'skin_strong', 'skin_wrinkle'):  # pores fins + subsurface (+ variantes renforcees)
        nz = nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 300.0
        nt.links.new(mp.outputs['Vector'], nz.inputs['Vector'])
        if kind == 'skin':
            bump(nz.outputs['Fac'], dist=0.002, st=0.3)
        elif kind == 'skin_strong':  # pores marques + marbrures rosees
            bump(nz.outputs['Fac'], dist=0.003, st=0.8)
            nz2 = nt.nodes.new('ShaderNodeTexNoise'); nz2.inputs['Scale'].default_value = 20.0
            nt.links.new(mp.outputs['Vector'], nz2.inputs['Vector'])
            ramp = nt.nodes.new('ShaderNodeValToRGB')
            ramp.color_ramp.elements[0].color = base
            ramp.color_ramp.elements[1].color = (min(1, base[0] * 1.15), base[1] * 0.8, base[2] * 0.8, 1)
            nt.links.new(nz2.outputs['Fac'], ramp.inputs['Fac'])
            nt.links.new(ramp.outputs['Color'], b.inputs['Base Color'])
        else:  # rides : relief basse frequence + pores
            nz2 = nt.nodes.new('ShaderNodeTexWave'); nz2.inputs['Scale'].default_value = 25.0
            nz2.inputs['Distortion'].default_value = 8.0
            nt.links.new(mp.outputs['Vector'], nz2.inputs['Vector'])
            mx = nt.nodes.new('ShaderNodeMath'); mx.operation = 'ADD'
            nt.links.new(nz.outputs['Fac'], mx.inputs[0]); nt.links.new(nz2.outputs['Fac'], mx.inputs[1])
            bump(mx.outputs[0], dist=0.003, st=0.5)
        ss = _inp(b, 'Subsurface Weight', 'Subsurface')
        if ss is not None:
            ss.default_value = 0.3 if kind == 'skin' else 0.5
        rough.default_value = 0.55
    elif kind == 'bone':  # os : porosite + relief voronoi
        vo = nt.nodes.new('ShaderNodeTexVoronoi'); vo.inputs['Scale'].default_value = 250.0
        nt.links.new(mp.outputs['Vector'], vo.inputs['Vector'])
        bump(vo.outputs['Distance'], dist=0.004, st=1.0); tint(vo.outputs['Distance'], 0.72, 1.08)
        rough.default_value = 0.75
    elif kind == 'glass':  # liquide / transparent (CSF) ; strength = niveau de transmission (0-1, defaut 0.85)
        tr = _inp(b, 'Transmission Weight', 'Transmission')
        if tr is not None:
            tr.default_value = 0.85 if strength == 1.0 else max(0.0, min(1.0, strength))
        rough.default_value = 0.05
    elif kind == 'porous':  # os spongieux : petits trous sombres (voronoi F1 seuille) + relief
        vo = nt.nodes.new('ShaderNodeTexVoronoi'); vo.inputs['Scale'].default_value = 150.0
        nt.links.new(mp.outputs['Vector'], vo.inputs['Vector'])
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].position = 0.08; ramp.color_ramp.elements[1].position = 0.2
        ramp.color_ramp.elements[0].color = tuple(c * 0.45 for c in base[:3]) + (1,)
        ramp.color_ramp.elements[1].color = base
        nt.links.new(vo.outputs['Distance'], ramp.inputs['Fac'])
        nt.links.new(ramp.outputs['Color'], b.inputs['Base Color'])
        bump(vo.outputs['Distance'], dist=0.004, st=0.8)
        rough.default_value = 0.8
    elif kind == 'ivory':  # os poli : subsurface, satine, veines tres fines
        nz = nt.nodes.new('ShaderNodeTexWave'); nz.inputs['Scale'].default_value = 12.0
        nz.inputs['Distortion'].default_value = 10.0; nz.inputs['Detail'].default_value = 6.0
        nt.links.new(mp.outputs['Vector'], nz.inputs['Vector'])
        tint(nz.outputs['Fac'], 0.88, 1.06)
        ss = _inp(b, 'Subsurface Weight', 'Subsurface')
        if ss is not None:
            ss.default_value = 0.4
        rough.default_value = 0.3
    elif kind == 'velvet':  # aspect velours (sheen)
        sh = _inp(b, 'Sheen Weight', 'Sheen')
        if sh is not None:
            sh.default_value = 1.0
        rough.default_value = 0.8
