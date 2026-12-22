"""Photorealistic (Cycles path-traced) dataset: a pedestrian walks along a sidewalk toward a sign.

Two labelled classes:
  stop          - standard US R1-1 stop sign (30" octagon) on a galvanized pole
  intersection  - the junction footprint of a 4-way crossing: a ground-plane rectangle from the outer edge of the near
                  crosswalk to the outer edge of the far crosswalk, and from the outer edge of one sidewalk to the other
                  (the road crossing, four crosswalks and the corner pads). Label = its image box (clipped to the frame);
                  distance = forward distance (camera z) to the nearest point of its NEAR edge, i.e. how far ahead along the
                  walking direction the crossing starts. Mid-block (stop-only) clips have no junction.
Pedestrian signal heads (white walking person / orange raised hand, with countdown) are still built as scene dressing
at signalled intersections but are no longer labelled.

Scenes:
  block         plain street, stop sign beside a crosswalk (stop clips only)
  neighborhood  US residential 4-way stop (stop clips only): narrow street with no centre line, grass parkways,
                sidewalks set back from the kerb, houses with lawns / driveways / mailboxes, hydrants, green street-name
                blades on the stop posts, ALL WAY plaques.
  intersection  4-way crossing with four marked crosswalks (US style: two parallel white lines), stop lines and arms.
                walk_signal clips are always set here: the pedestrian head stands on the far corner and faces the
                pedestrian crossing, a red/green vehicle head for the cross street is mounted PERPENDICULAR to it
                (signal phase is consistent: WALK = parallel green + cross red). Stop clips get the 4-way-stop
                look (ALL WAY plaques, a sign on every approach).

Run with Blender (not plain python):
  "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b -P blender_sign_dataset.py -- \
      --out walk_signs --train-clips 40 --val-clips 8 --frames 24

Output layout matches train_distance.py (KITTI-360 style paths):
  <out>/data_2d_raw/synth_walk_train/image_00/data_rect/0000000000.png ...
  <out>/data_2d_raw/synth_walk_val/...
  <out>/labels.csv, <out>/synth_walk_{train,val}_kitti_style.txt, <out>/camera.json

distance_m = ground-plane range sqrt(x^2 + z^2) from camera to the sign centre (camera frame,
x right / z forward), same target as train_distance.py. euclid_m is the full 3D distance.
"""
import argparse, csv, json, math, os, sys
try:
    import bpy, bmesh
except ModuleNotFoundError:
    sys.exit("This script must run inside Blender, not plain python:\n"
             '  "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b -P blender_sign_dataset.py -- --out walk_signs')
import numpy as np
from mathutils import Matrix, Vector
from bpy_extras.object_utils import world_to_camera_view

CLASSES = ["stop", "intersection"]
REAL = {}          # realism options set from the command line / per clip (worn asphalt, winter trees)


# ------------------------------------------------------------------ small helpers
def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="walk_signs")
    ap.add_argument("--train-clips", type=int, default=20)
    ap.add_argument("--val-clips", type=int, default=4)
    ap.add_argument("--frames", type=int, default=24, help="frames per clip, spread over the distance range")
    ap.add_argument("--min-dist", type=float, default=2.5, help="closest forward distance to the sign (m)")
    ap.add_argument("--max-dist", type=float, default=35.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--focal-mm", type=float, default=25.0,
                    help="on a 36 mm-wide sensor. 25 mm ~ 71.5 deg horizontal FOV = iPhone 15 1x camera in 16:9 (see README_IPHONE15.md)")
    ap.add_argument("--no-phone-look", action="store_true", help="skip the sensor-noise / over-sharpening post-process")
    ap.add_argument("--glare-prob", type=float, default=0.4, help="share of frames given sun veiling glare + highlight bloom (backlit look)")
    ap.add_argument("--no-jpeg", action="store_true", help="skip the simulated JPEG compression artifacts")
    ap.add_argument("--pitch-mean", type=float, default=0.0, help="camera pitch above level, degrees (phone held roughly level)")
    ap.add_argument("--pitch-sigma", type=float, default=0.7, help="frame-to-frame pitch spread, degrees. The junction's distance cue is the box bottom's "
                    "height below the horizon, so it is the main error source for the intersection class: keep it small (iPhone Level overlay)")
    ap.add_argument("--approach-dists", default="", help="demo mode: comma-separated forward distances (m) from the camera to the near crosswalk edge; "
                    "renders one image per distance per intersection clip (demo_<clip>_<dist>m.png), no labels")
    ap.add_argument("--approach-dataset", action="store_true",
                    help="approach mode: no boxes. Each frame is labelled with the walker's forward distance to the CORNER where the sidewalk meets "
                         "the cross street (the cross street's kerb line) and a state: none / approaching / within_5ft / past. Writes approach.csv")
    ap.add_argument("--near-ft", type=float, default=5.0, help="'within' threshold for approach mode, feet")
    ap.add_argument("--max-occlusion", type=float, default=0.4)
    ap.add_argument("--intersection-clip-frac", type=float, default=0.35,
                    help="share of clips that are signalled downtown intersections labelled 'intersection' (no stop target)")
    ap.add_argument("--intersection-frac", type=float, default=0.5,
                    help="share of the remaining stop-sign clips set at a 4-way intersection (the rest are mid-block: no junction in view)")
    ap.add_argument("--hood-exposure", type=float, default=-2.5, help="extra exposure (stops) for open-sky neighbourhood scenes")
    ap.add_argument("--dont-walk-frac", type=float, default=0.5,
                    help="share of signalled intersections whose pedestrian heads show the red/orange DON'T WALK hand (rest WALK); scene dressing only")
    ap.add_argument("--neighborhood-frac", type=float, default=0.5,
                    help="share of those 4-way stop clips that are US residential neighborhoods instead of downtown")
    ap.add_argument("--ladder-prob", type=float, default=0.0, help="share of junction clips with continental 'ladder' crosswalks (bars) instead of two parallel lines")
    ap.add_argument("--ramp-prob", type=float, default=0.0, help="share of residential junction clips with dropped-kerb ramps (often a red tactile pad) at the crosswalks")
    ap.add_argument("--worn-asphalt", action="store_true", help="grey, cracked, patched asphalt like the real roads (default: smooth dark asphalt)")
    ap.add_argument("--bare-prob", type=float, default=0.0, help="share of clips in winter state: leafless trees, dry lawns")
    ap.add_argument("--overcast-prob", type=float, default=0.3, help="share of clips under a flat overcast sky")
    ap.add_argument("--far-none-frac", type=float, default=0.0,
                    help="approach mode: share of clips set in a residential street whose first junction is 35-80 m ahead (state 'none')")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    a.out = os.path.abspath(a.out)   # Blender resolves relative render paths against the drive root
    return a


_QL = np.array([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55], [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
                [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92], [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], np.float32)
_QC = np.full((8, 8), 99, np.float32)
_QC[:4, :4] = [[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]]
_DCT = np.array([[math.sqrt((1 if k == 0 else 2) / 8) * math.cos((2 * n + 1) * k * math.pi / 16) for n in range(8)] for k in range(8)], np.float32)


def box_blur(a, r):
    """separable box blur of an (h, w[, c]) array, radius r px (edge-padded)"""
    for ax in (0, 1):
        pad = [(0, 0)] * a.ndim; pad[ax] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad, mode="edge"), axis=ax)
        hi = np.take(c, np.arange(2 * r + 1, c.shape[ax]), axis=ax); lo = np.take(c, np.arange(0, c.shape[ax] - 2 * r - 1), axis=ax)
        a = (hi - lo) / (2 * r + 1)
    return a


def jpeg_artifacts(rgb_, quality):
    """8x8-DCT quantisation of luma + 2x-subsampled chroma with the standard JPEG tables: block and ringing artifacts like a phone JPEG."""
    h, w, _ = rgb_.shape
    H8, W8 = h // 16 * 16, w // 16 * 16
    x = np.clip(rgb_[:H8, :W8], 0, 1) * 255
    Y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    Cb = -0.168736 * x[..., 0] - 0.331264 * x[..., 1] + 0.5 * x[..., 2] + 128
    Cr = 0.5 * x[..., 0] - 0.418688 * x[..., 1] - 0.081312 * x[..., 2] + 128
    sc = 5000 / quality if quality < 50 else 200 - 2 * quality
    ql, qc = np.clip(np.floor((_QL * sc + 50) / 100), 1, 255), np.clip(np.floor((_QC * sc + 50) / 100), 1, 255)

    def code(ch, q):
        bh, bw = ch.shape[0] // 8, ch.shape[1] // 8
        b = ch.reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3) - 128
        c = _DCT @ b @ _DCT.T
        r_ = _DCT.T @ (np.round(c / q) * q) @ _DCT + 128
        return r_.transpose(0, 2, 1, 3).reshape(ch.shape)
    sub = lambda c: c.reshape(H8 // 2, 2, W8 // 2, 2).mean((1, 3))
    Yq = code(Y, ql)
    Cbq = np.repeat(np.repeat(code(sub(Cb), qc), 2, 0), 2, 1) - 128
    Crq = np.repeat(np.repeat(code(sub(Cr), qc), 2, 0), 2, 1) - 128
    out = rgb_.copy()
    out[:H8, :W8, 0] = (Yq + 1.402 * Crq) / 255
    out[:H8, :W8, 1] = (Yq - 0.344136 * Cbq - 0.714136 * Crq) / 255
    out[:H8, :W8, 2] = (Yq + 1.772 * Cbq) / 255
    return np.clip(out, 0, 1)


def phone_look(path, rng, glare_prob=0.4, jpeg=True):
    """Make a clean path-traced frame look like a phone photo: sun veiling glare + highlight bloom (some frames),
    shadow-weighted luminance + chroma noise, the mild over-sharpening phone ISPs apply, and JPEG block artifacts.
    Works in the saved (display-referred) 8-bit space."""
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    rgb_ = px[..., :3]
    if rng.random() < glare_prob:       # backlit look: bloom around bright areas + a hazy veil from the top (sun side)
        lum0 = rgb_.mean(-1, keepdims=True)
        bloom = box_blur(box_blur(np.clip(lum0 - 0.7, 0, None), 18), 18) * rng.uniform(0.8, 2.0)
        veil = rng.uniform(0.03, 0.11) * (1 - np.linspace(0, 1, h)) ** 2
        warm = np.array([1.0, 0.96, 0.88], np.float32)
        rgb_ = rgb_ * (1 - 0.5 * veil[:, None, None]) + (bloom * 0.6 + veil[:, None, None]) * warm
    lum = rgb_.mean(-1, keepdims=True)
    sig = rng.uniform(0.004, 0.012)
    noise = rng.normal(0, 1, (h, w, 1)) * sig * (1.3 - 0.7 * lum) + rng.normal(0, 1, (h, w, 3)) * sig * 0.35
    pad = np.pad(rgb_, ((1, 1), (1, 1), (0, 0)), mode="edge")        # 3x3 binomial blur for the unsharp mask
    blur = (pad[:-2, :-2] + 2 * pad[:-2, 1:-1] + pad[:-2, 2:] + 2 * pad[1:-1, :-2] + 4 * pad[1:-1, 1:-1] + 2 * pad[1:-1, 2:]
            + pad[2:, :-2] + 2 * pad[2:, 1:-1] + pad[2:, 2:]) / 16.0
    out = np.clip(rgb_ + rng.uniform(0.3, 0.8) * (rgb_ - blur) + noise, 0, 1)
    if jpeg:
        out = jpeg_artifacts(out, rng.uniform(55, 90))
    px[..., :3] = np.clip(out, 0, 1)
    img.pixels.foreach_set(px.ravel())
    img.filepath_raw = path; img.file_format = "PNG"; img.save()
    bpy.data.images.remove(img)


def rgb(h):  # 0xRRGGBB (sRGB) -> linear
    c = [((h >> s) & 255) / 255 for s in (16, 8, 0)]
    return tuple(((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c) + (1,)


class Mats:
    def __init__(self, rng):
        self.rng, self.cache = rng, {}

    def principled(self, name, color, rough=0.6, metal=0.0, coat=0.0, noise=0.0, bump=0.0, scale=40.0):
        if name in self.cache:
            return self.cache[name]
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
        b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        b.inputs["Coat Weight"].default_value = coat
        col = nt.nodes.new("ShaderNodeRGB"); col.outputs[0].default_value = color
        if noise or bump:
            tc = nt.nodes.new("ShaderNodeTexCoord")
            nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = scale
            nz.inputs["Detail"].default_value = 8
            nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
            ramp = nt.nodes.new("ShaderNodeMapRange")
            ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 0.6, 1.1
            nt.links.new(nz.outputs["Fac"], ramp.inputs["Value"])
            mul = nt.nodes.new("ShaderNodeVectorMath"); mul.operation = "SCALE"
            nt.links.new(col.outputs[0], mul.inputs[0]); nt.links.new(ramp.outputs["Result"], mul.inputs["Scale"])
            mixc = nt.nodes.new("ShaderNodeMix"); mixc.data_type = "RGBA"
            mixc.inputs[0].default_value = noise
            nt.links.new(col.outputs[0], mixc.inputs[6]); nt.links.new(mul.outputs[0], mixc.inputs[7])
            nt.links.new(mixc.outputs[2], b.inputs["Base Color"])
            if bump:
                bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump
                nt.links.new(nz.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        else:
            b.inputs["Base Color"].default_value = color
        self.cache[name] = m
        return m

    def concrete_slabs(self, name, slab=1.5, shade=0.5):
        """Sidewalk: concrete with expansion joints every `slab` metres plus grain and dirt."""
        if name in self.cache:
            return self.cache[name]
        m = bpy.data.materials.new(name); m.use_nodes = True
        nt, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
        tc = nt.nodes.new("ShaderNodeTexCoord")
        br = nt.nodes.new("ShaderNodeTexBrick")
        br.inputs["Scale"].default_value = 1.0 / slab
        br.inputs["Brick Width"].default_value, br.inputs["Row Height"].default_value = 1.0, 1.0
        br.offset = 0.0
        br.inputs["Mortar Size"].default_value, br.inputs["Mortar Smooth"].default_value = 0.006, 0.4
        base = self.rng.uniform(0.28, 0.45)
        br.inputs["Color1"].default_value = (base, base, base * 0.98, 1)
        br.inputs["Color2"].default_value = (base * 0.88, base * 0.88, base * 0.86, 1)
        br.inputs["Mortar"].default_value = (0.04, 0.04, 0.04, 1)
        nt.links.new(tc.outputs["Object"], br.inputs["Vector"])
        nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 90; nz.inputs["Detail"].default_value = 10
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        dirt = nt.nodes.new("ShaderNodeTexNoise"); dirt.inputs["Scale"].default_value = 1.2; dirt.inputs["Detail"].default_value = 6
        nt.links.new(tc.outputs["Object"], dirt.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 0.55, 1.1
        nt.links.new(dirt.outputs["Fac"], mr.inputs["Value"])
        sc = nt.nodes.new("ShaderNodeVectorMath"); sc.operation = "SCALE"
        nt.links.new(br.outputs["Color"], sc.inputs[0]); nt.links.new(mr.outputs["Result"], sc.inputs["Scale"])
        nt.links.new(sc.outputs[0], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.85
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.5
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        self.cache[name] = m
        return m

    def glass(self, name):
        if name in self.cache:
            return self.cache[name]
        m = self.principled(name, (0.02, 0.03, 0.04, 1), 0.12, 0.0)
        m.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.25
        return m

    def bricks(self, name, color):
        if name in self.cache:
            return self.cache[name]
        m = bpy.data.materials.new(name); m.use_nodes = True
        nt, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["Object"], sep.inputs[0])
        mp = nt.nodes.new("ShaderNodeCombineXYZ")           # wall plane = (x + y, z): right on front AND end faces
        add = nt.nodes.new("ShaderNodeMath"); add.operation = "ADD"
        nt.links.new(sep.outputs["X"], add.inputs[0]); nt.links.new(sep.outputs["Y"], add.inputs[1])
        nt.links.new(add.outputs[0], mp.inputs["X"]); nt.links.new(sep.outputs["Z"], mp.inputs["Y"])
        br = nt.nodes.new("ShaderNodeTexBrick"); br.offset = 0.5
        br.inputs["Scale"].default_value = 4.0
        br.inputs["Brick Width"].default_value, br.inputs["Row Height"].default_value = 0.5, 0.25
        br.inputs["Mortar Size"].default_value, br.inputs["Mortar Smooth"].default_value = 0.02, 0.1
        br.inputs["Bias"].default_value = 0.0
        c = color
        br.inputs["Color1"].default_value = c
        br.inputs["Color2"].default_value = (c[0] * 0.7, c[1] * 0.7, c[2] * 0.7, 1)
        br.inputs["Mortar"].default_value = (0.35, 0.34, 0.32, 1)
        nt.links.new(mp.outputs[0], br.inputs["Vector"])
        nt.links.new(br.outputs["Color"], b.inputs["Base Color"])
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.8
        nt.links.new(br.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        b.inputs["Roughness"].default_value = 0.9
        self.cache[name] = m
        return m

    def worn_asphalt(self):
        if "asphalt_w" in self.cache:
            return self.cache["asphalt_w"]
        m = bpy.data.materials.new("asphalt_w"); m.use_nodes = True
        nt, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
        tc = nt.nodes.new("ShaderNodeTexCoord")
        def noise(scale, detail, rough=0.55):
            n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail
            n.inputs["Roughness"].default_value = rough
            nt.links.new(tc.outputs["Object"], n.inputs["Vector"]); return n
        def maprange(src, lo, hi, out_lo, out_hi):
            r = nt.nodes.new("ShaderNodeMapRange"); r.clamp = True
            r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = lo, hi
            r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = out_lo, out_hi
            nt.links.new(src, r.inputs["Value"]); return r.outputs["Result"]
        base = self.rng.uniform(0.07, 0.16)                       # linear grey: worn asphalt, lighter than fresh
        patch = maprange(noise(0.35, 3).outputs["Fac"], 0.35, 0.65, 0.55, 1.35)     # big oxidised / re-patched areas
        grain = maprange(noise(220, 6).outputs["Fac"], 0.3, 0.7, 0.8, 1.15)
        vor = nt.nodes.new("ShaderNodeTexVoronoi"); vor.feature = "DISTANCE_TO_EDGE"; vor.inputs["Scale"].default_value = self.rng.uniform(0.5, 1.1)
        nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
        warp = noise(2.0, 2)                                       # wobble the cell edges so cracks are not straight
        crack_f = maprange(vor.outputs["Distance"], 0.0, 0.035, 0.35, 1.0)
        mask = maprange(noise(0.5, 2).outputs["Fac"], 0.5, 0.62, 0.0, 1.0)         # only some areas are cracked
        crack = nt.nodes.new("ShaderNodeMath"); crack.operation = "ADD"
        inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
        nt.links.new(crack_f, inv.inputs[1])
        mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; nt.links.new(inv.outputs[0], mul.inputs[0]); nt.links.new(mask, mul.inputs[1])
        fin = nt.nodes.new("ShaderNodeMath"); fin.operation = "SUBTRACT"; fin.inputs[0].default_value = 1.0
        nt.links.new(mul.outputs[0], fin.inputs[1])                # 1 - crack*mask
        m1 = nt.nodes.new("ShaderNodeMath"); m1.operation = "MULTIPLY"; nt.links.new(patch, m1.inputs[0]); nt.links.new(grain, m1.inputs[1])
        m2 = nt.nodes.new("ShaderNodeMath"); m2.operation = "MULTIPLY"; nt.links.new(m1.outputs[0], m2.inputs[0]); nt.links.new(fin.outputs[0], m2.inputs[1])
        m3 = nt.nodes.new("ShaderNodeMath"); m3.operation = "MULTIPLY"; m3.inputs[1].default_value = base; nt.links.new(m2.outputs[0], m3.inputs[0])
        comb = nt.nodes.new("ShaderNodeCombineColor"); 
        for ch in ("Red", "Green", "Blue"):
            nt.links.new(m3.outputs[0], comb.inputs[ch])
        nt.links.new(comb.outputs[0], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.92
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.5
        nt.links.new(noise(250, 6).outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        self.cache["asphalt_w"] = m
        return m

    def asphalt(self):
        if REAL.get("worn"):
            return self.worn_asphalt()
        return self.principled("asphalt", rgb(0x2b2b2d) if self.rng.random() < .5 else rgb(0x3a3a3c), 0.9, noise=0.9, bump=0.6, scale=250)

    def emissive_icon(self, name, img, strength):
        m = bpy.data.materials.new(name); m.use_nodes = True
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = strength
        tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img; tex.interpolation = "Linear"
        nt.links.new(tex.outputs["Color"], em.inputs["Color"]); nt.links.new(em.outputs[0], out.inputs["Surface"])
        return m

    def emissive_flat(self, name, color, strength):
        if name in self.cache:
            return self.cache[name]
        m = bpy.data.materials.new(name); m.use_nodes = True
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = color; em.inputs["Strength"].default_value = strength
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        self.cache[name] = m
        return m

    def signal_pole(self, rng):
        return self.principled("signal_pole", rgb(0x1d1d1d) if rng.random() < .5 else rgb(0x7d8186), 0.5, 0.6, noise=0.3, bump=0.1, scale=40)


def mk(name, bm_or_mesh, mat, col, loc=(0, 0, 0), rot=(0, 0, 0), parent=None):
    if isinstance(bm_or_mesh, bmesh.types.BMesh):
        me = bpy.data.meshes.new(name); bm_or_mesh.to_mesh(me); bm_or_mesh.free()
    else:
        me = bm_or_mesh
    o = bpy.data.objects.new(name, me)
    o.data.materials.append(mat)
    o.location, o.rotation_euler = loc, rot
    col.objects.link(o)
    if parent is not None:
        o.parent = parent
    return o


def box(sx, sy, sz, center=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    bmesh.ops.translate(bm, vec=center, verts=bm.verts)
    return bm


def cylinder(r, h, base=(0, 0, 0), seg=24, axis="z"):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r, depth=h)
    bmesh.ops.translate(bm, vec=(0, 0, h / 2), verts=bm.verts)
    if axis == "x":
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Y"), verts=bm.verts)
    elif axis == "y":      # extends from `base` towards -y (the direction signal faces point)
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "X"), verts=bm.verts)
    bmesh.ops.translate(bm, vec=base, verts=bm.verts)
    return bm


def prism_xz(poly, thick, y0=0.0):
    """Extrude a polygon given in (x, z) along +y: front face at y0 faces the camera (-y)."""
    bm = bmesh.new()
    f = [bm.verts.new((x, y0, z)) for x, z in poly]
    b = [bm.verts.new((x, y0 + thick, z)) for x, z in poly]
    bm.faces.new(f); bm.faces.new(b[::-1])
    n = len(poly)
    for i in range(n):
        bm.faces.new((f[i], f[(i + 1) % n], b[(i + 1) % n], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def wedge(xa, xb, yk, yf, zt=0.15, zb=-0.25, zk=0.004):
    """dropped-kerb ramp: extruded along x, top slopes from height zt at y=yf (landing) down to zk at y=yk (road)."""
    bm = bmesh.new()
    prof = [(yf, zt), (yk, zk), (yk, zb), (yf, zb)]
    A = [bm.verts.new((xa, y, z)) for y, z in prof]; B = [bm.verts.new((xb, y, z)) for y, z in prof]
    bm.faces.new(A); bm.faces.new(B[::-1])
    for i in range(4):
        bm.faces.new((A[i], A[(i + 1) % 4], B[(i + 1) % 4], B[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def octagon(R):
    return [(R * math.sin(math.radians(22.5 + 45 * i)), R * math.cos(math.radians(22.5 + 45 * i))) for i in range(8)]


def visor_mesh(r, depth, loc):
    """Open top half of a tube along y: the 'tunnel visor' over a signal lamp."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=False, segments=24, radius1=r, radius2=r, depth=depth)
    bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "X"), verts=bm.verts)
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, 0), plane_no=(0, 0, 1), clear_inner=True)
    bmesh.ops.translate(bm, vec=loc, verts=bm.verts)
    return bm


def add_text(col, M, parent, body, size, loc, hexcol):
    cu = bpy.data.curves.new("txt", "FONT"); cu.body = body; cu.size = size; cu.align_x = "CENTER"; cu.align_y = "CENTER"
    cu.extrude = 0.0008; cu.offset = 0.0035 * size / 0.215; cu.space_character = 1.12
    try:
        cu.font = bpy.data.fonts.load(os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "arialbd.ttf"))
    except Exception:
        pass
    return mk("txt", cu, M.principled(f"txt_{hexcol:06x}", rgb(hexcol), 0.35, 0.0, coat=0.2), col, loc, (math.pi / 2, 0, 0), parent=parent)


def bevel(o, w=0.01, seg=2):
    m = o.modifiers.new("bevel", "BEVEL"); m.width = w; m.segments = seg
    return o


# ------------------------------------------------------------------ pedestrian signal icons
def icon_image(kind, rng=None):
    """512x512 RGBA, drawn like a real LED pedestrian signal: a white walking person or an orange raised hand (fingers
    separated by dark gaps) built from a dot-matrix of LEDs, with uneven brightness and a few dead LEDs, on black."""
    r_ = rng if rng is not None else np.random.default_rng(0)
    n = 512
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    xx, yy = xx / n, yy / n              # x right, y up (Blender image row 0 is the bottom)

    def capsule(a, b, r):
        a, b = np.array(a, np.float32), np.array(b, np.float32)
        p = np.stack([xx, yy], -1) - a
        ab = b - a
        t = np.clip((p @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        d = np.linalg.norm(p - t[..., None] * ab, axis=-1)
        return np.clip((r - d) * n * 1.0 + 0.5, 0, 1)

    m = np.zeros((n, n), np.float32)
    up = lambda *a: np.maximum(m, capsule(*a))
    if kind == "walk":   # walking person, ~ MUTCD symbol
        m = up((0.52, 0.80), (0.52, 0.80), 0.065)                        # head
        m = up((0.49, 0.66), (0.44, 0.42), 0.055)                        # torso
        m = up((0.49, 0.64), (0.64, 0.52), 0.035); m = up((0.64, 0.52), (0.70, 0.40), 0.032)   # front arm
        m = up((0.49, 0.64), (0.36, 0.52), 0.035); m = up((0.36, 0.52), (0.31, 0.42), 0.032)   # back arm
        m = up((0.44, 0.42), (0.58, 0.28), 0.045); m = up((0.58, 0.28), (0.60, 0.10), 0.042)   # front leg
        m = up((0.44, 0.42), (0.38, 0.26), 0.045); m = up((0.38, 0.26), (0.28, 0.12), 0.042)   # back leg
        color = np.array([1.0, 1.0, 0.96])
    else:                # raised hand (don't walk): narrow fingers with visible gaps, thumb out
        m = up((0.5, 0.20), (0.5, 0.50), 0.15)                           # palm
        for fx, top in ((0.385, 0.74), (0.465, 0.85), (0.545, 0.85), (0.625, 0.75)):
            m = up((fx, 0.50), (fx, top), 0.028)
        m = up((0.35, 0.38), (0.23, 0.56), 0.036)                        # thumb
        m = m[:, ::-1].copy()                                            # mirrored: thumb on the viewer's right, as on the real heads
        color = np.array([1.0, r_.uniform(0.25, 0.36), 0.02])            # orange-red LED, slightly different per unit
    cells = int(r_.integers(44, 80))                                     # LED matrix: dots with a faint glow between them
    gx, gy = (xx * cells) % 1.0 - 0.5, (yy * cells) % 1.0 - 0.5
    dots = np.clip((0.42 - np.sqrt(gx * gx + gy * gy)) / 0.12 + 0.5, 0, 1)
    dead = (r_.random((cells, cells)) < 0.03)[np.minimum((yy * cells).astype(int), cells - 1), np.minimum((xx * cells).astype(int), cells - 1)]
    k = 4
    g = r_.uniform(0.75, 1.0, (k, k)); t = np.linspace(0, k - 1, n); i0 = np.floor(t).astype(int); i1 = np.minimum(i0 + 1, k - 1); f = (t - i0).astype(np.float32)
    rows = g[i0] * (1 - f)[:, None] + g[i1] * f[:, None]
    uneven = rows[:, i0] * (1 - f)[None, :] + rows[:, i1] * f[None, :]   # slow brightness variation across the panel
    lit = m * (0.28 + 0.72 * dots * (~dead)) * uneven
    px = np.zeros((n, n, 4), np.float32)
    px[..., :3] = lit[..., None] * color + (1 - lit[..., None]) * 0.01
    px[..., 3] = 1
    img = bpy.data.images.new(f"icon_{kind}", n, n, alpha=True)
    img.pixels = px.ravel()
    return img


# ------------------------------------------------------------------ signs
def build_stop(col, M, rng, x, y, yaw, plaque=False, blade=None):
    height = rng.uniform(2.1, 2.5)        # plate centre height
    R = 0.381 / math.cos(math.radians(22.5))   # 30 in flat-to-flat
    root = bpy.data.objects.new("stop_root", None); col.objects.link(root)
    root.location, root.rotation_euler = (x, y, 0), (0, 0, yaw)
    pole = mk("stop_pole", cylinder(0.03, height + (0.75 if blade else 0.4), (0, 0.03, 0), 16), M.principled("galv", rgb(0x9a9ea3), 0.35, 1.0, noise=0.4, bump=0.1, scale=60), col, parent=root)
    back = mk("stop_back", prism_xz(octagon(R), 0.003, 0.0), M.principled("sign_back", rgb(0x888c90), 0.45, 1.0), col, (0, 0.003, height), parent=root)
    white_mat = M.principled("sign_white", rgb(0xe9e9e6), 0.35, 0.0, coat=0.2, noise=0.25, bump=0.05, scale=30)
    white = mk("stop_plate", prism_xz(octagon(R * 0.998), 0.004, -0.004), white_mat, col, (0, 0, height), parent=root)
    red = mk("stop_red", prism_xz(octagon(R * 0.925), 0.002, -0.0062), M.principled("sign_red", rgb(0xc4161c), 0.35, 0.0, coat=0.3, noise=0.25, bump=0.05, scale=30), col, (0, 0, height), parent=root)
    cu = bpy.data.curves.new("stoptxt", "FONT"); cu.body = "STOP"; cu.size = 0.215; cu.align_x = "CENTER"; cu.align_y = "CENTER"
    cu.extrude = 0.0008; cu.offset = 0.0035; cu.space_character = 1.12
    try:
        cu.font = bpy.data.fonts.load(os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "arialbd.ttf"))
    except Exception:
        pass
    t = mk("stop_text", cu, M.principled("sign_text", rgb(0xf2f2f2), 0.35, 0.0, coat=0.2), col, (0, -0.0085, height), (math.pi / 2, 0, 0), parent=root)
    parts = [pole, back, white, red, t]
    if plaque:                            # R1-3P "ALL WAY" supplemental plaque under the octagon
        zc = height - 0.381 - 0.02 - 0.1
        pl = mk("allway", box(0.61, 0.004, 0.2), white_mat, col, (0, -0.002, zc), parent=root)
        parts += [pl, add_text(col, M, root, "ALL WAY", 0.085, (0, -0.0045, zc), 0x141414)]
    if blade:                             # green street-name blade above the octagon
        zb = height + 0.381 + 0.14
        bl = mk("blade", box(0.9, 0.006, 0.2), M.principled("blade_green", rgb(0x0b6a3b), 0.4, 0.0, coat=0.2), col, (0, -0.003, zb), parent=root)
        parts += [bl, add_text(col, M, root, blade, 0.085, (0, -0.0065, zb), 0xf2f2f2)]
    return root, white, parts, height, (0.762, 0.762, 0.012)


def build_walk(col, M, rng, x, y, yaw, state, with_pole=True, pole_h=None):
    """US pedestrian signal head with countdown, modelled on real Illinois heads: a wide two-compartment black
    housing (symbol compartment + countdown compartment, ~1.75:1 overall) hung on a pole, with a hood over the top.
    The symbol compartment (0.38 m square) is the labelled object; the countdown side is dark, or shows orange digits
    on some DON'T WALK frames. Faces local -y; yaw turns it."""
    height = rng.uniform(2.35, 2.8)       # head centre height
    root = bpy.data.objects.new("walk_root", None); col.objects.link(root)
    root.location, root.rotation_euler = (x, y, 0), (0, 0, yaw)
    black = M.principled("signal_black", rgb(0x161616), 0.45, 0.2, coat=0.2)
    parts = []
    if with_pole:
        parts.append(mk("walk_pole", cylinder(0.065, pole_h or height + 0.5, (0, 0.08, 0), 20), M.signal_pole(rng), col, parent=root))
    sw, cw, hh, dep, seam = 0.38, 0.29, 0.38, 0.17, 0.01
    T = sw + cw + seam
    side = 1                                                # symbol compartment on the viewer's right, countdown on the left
    xs, xc = side * (T / 2 - sw / 2), -side * (T / 2 - cw / 2)
    housing = bevel(mk("walk_housing", box(sw, dep, hh, (0, 0, 0)), black, col, (xs, 0.03, height), parent=root), 0.012, 3)
    cd_box = bevel(mk("walk_cd_housing", box(cw, dep, hh, (0, 0, 0)), black, col, (xc, 0.03, height), parent=root), 0.012, 3)
    visor = mk("walk_visor", box(T + 0.02, 0.10, 0.03, (0, 0, 0)), black, col, (0, -0.085, height + hh / 2 + 0.012), parent=root)
    lens_mat = M.principled("lens", rgb(0x050505), 0.15, 0.0, coat=0.8)
    lens = mk("walk_lens", box(sw - 0.04, 0.01, hh - 0.04, (0, 0, 0)), lens_mat, col, (xs, -0.058, height), parent=root)
    cd_lens = mk("walk_cd_lens", box(cw - 0.04, 0.01, hh - 0.04, (0, 0, 0)), M.principled("lens_cd", rgb(0x0b0b0b), 0.65, 0.0, coat=0.0), col, (xc, -0.058, height), parent=root)
    img = icon_image("walk" if state == "walk" else "hand", rng)
    ds = 0.30
    disp = mk("walk_display", box(ds, 0.002, ds, (0, 0, 0)), M.emissive_icon(f"disp_{state}", img, rng.uniform(5, 12) if state == "walk" else rng.uniform(4.0, 7.0)), col, (xs, -0.0645, height), parent=root)
    me = disp.data                         # UV so the icon fills the display plane
    uv = me.uv_layers.new(name="UV")
    for poly in me.polygons:
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = (v.x / ds + 0.5, v.z / ds + 0.5)
    parts += [housing, cd_box, visor, lens, cd_lens, disp]
    if state == "hand" and rng.random() < 0.35:            # flashing DON'T WALK: countdown digits lit
        t = add_text(col, M, root, str(int(rng.integers(3, 20))), 0.2, (xc, -0.0645, height), 0xff4a0a)
        t.data.materials[0] = M.emissive_flat("cd_digits", rgb(0xff4a0a), rng.uniform(4.0, 7.0))
        parts.append(t)
    if with_pole:
        parts.append(mk("walk_button", box(0.11, 0.05, 0.16, (0, 0, 0)), M.principled("btn", rgb(0xc7c9cc), 0.4, 0.8), col, (0, -0.03, 1.05), parent=root))
    return root, housing, parts, height, (sw, hh, dep)


LAMP_ON = {"red": 0xff2418, "yellow": 0xffb200, "green": 0x14ff70}
LAMP_OFF = {"red": 0x2b0606, "yellow": 0x2b2106, "green": 0x062b12}


def build_vehicle_head(col, M, rng, parent, loc, yaw, lit):
    """3-section vehicle signal (red / yellow / green) with tunnel visors and a retroreflective backplate.
    Faces local -y; `lit` names the lamp that is on."""
    root = bpy.data.objects.new("veh_head", None); col.objects.link(root)
    root.location, root.rotation_euler = loc, (0, 0, yaw)
    if parent is not None:
        root.parent = parent
    black = M.principled("signal_black", rgb(0x161616), 0.45, 0.2, coat=0.2)
    pitch, bw, bd = 0.355, 0.40, 0.28
    bevel(mk("veh_body", box(bw, bd, 3 * pitch + 0.05), black, col, parent=root), 0.012, 3)
    mk("veh_bp_y", box(0.74, 0.012, 1.44), M.principled("retro_y", rgb(0xd9b300), 0.4, 0.0, coat=0.3), col, (0, -bd / 2 + 0.02, 0), parent=root)
    mk("veh_bp", box(0.68, 0.012, 1.38), black, col, (0, -bd / 2 + 0.016, 0), parent=root)
    for name, dz in (("red", pitch), ("yellow", 0.0), ("green", -pitch)):
        if name == lit:
            mat = M.emissive_flat(f"lamp_on_{name}", rgb(LAMP_ON[name]), 4.5)
        else:
            mat = M.principled(f"lamp_off_{name}", rgb(LAMP_OFF[name]), 0.12, 0.0, coat=0.8)
        mk(f"lamp_{name}", cylinder(0.145, 0.012, (0, -bd / 2 - 0.005, dz), 28, axis="y"), mat, col, parent=root)
        mk(f"visor_{name}", visor_mesh(0.175, 0.27, (0, -bd / 2 - 0.135, dz)), black, col, parent=root)
    return root


def build_signal_pole(col, M, rng, x, y, height, heads):
    """Vehicle-signal pole; heads = [(yaw, z, lit)], each head sits in front of the pole on its own facing."""
    root = bpy.data.objects.new("sig_root", None); col.objects.link(root)
    root.location = (x, y, 0)
    mk("sig_pole", cylinder(0.075, height, (0, 0, 0), 20), M.signal_pole(rng), col, parent=root)
    for yaw, z, lit in heads:
        build_vehicle_head(col, M, rng, root, (0.24 * math.sin(yaw), -0.24 * math.cos(yaw), z), yaw, lit)
    return root


# ------------------------------------------------------------------ scene
def seg(a, b, gaps):
    """[a, b] minus the (g0, g1) gaps, as a list of (s0, s1) pieces."""
    out, cur = [], a
    for g0, g1 in sorted(gaps):
        if g0 > cur:
            out.append((cur, min(g0, b)))
        cur = max(cur, g1)
    if cur < b:
        out.append((cur, b))
    return [(s0, s1) for s0, s1 in out if s1 - s0 > 1e-3]


def slab(col, name, mat, x0, x1, y0, y1, z0, z1, parent=None):
    return mk(name, box(x1 - x0, y1 - y0, z1 - z0, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)), mat, col, parent=parent)


def add_windows(gl, base, along, normal, wd, hgt):
    """Window grid on a vertical face: `base` = left end of the face at z=0, `along` unit vector, `normal` outward."""
    nw = max(2, int(wd / 2.6))
    for fl in range(max(1, int(hgt // 3.2))):
        zc = 0.9 + fl * 3.2 + (1.2 if fl == 0 else 0.6)
        zh = 2.4 if fl == 0 else 1.5
        for k in range(nw):
            c = base + along * ((k + 0.5) * wd / nw) + normal * 0.01
            hw_ = wd / nw * 0.62 / 2
            a_, b_ = c - along * hw_, c + along * hw_
            gl.faces.new([gl.verts.new((a_.x, a_.y, zc - zh / 2)), gl.verts.new((b_.x, b_.y, zc - zh / 2)),
                          gl.verts.new((b_.x, b_.y, zc + zh / 2)), gl.verts.new((a_.x, a_.y, zc + zh / 2))])


def add_frontage(col, M, rng, parent, edge, side, s0, s1, gaps=(), depth=12.0):
    """Row of buildings along local +y from s0 to s1; facade plane at local x=edge, bodies extend to x=edge+side*depth.
    Buildings stop at the (g0, g1) gaps (a cross street) and get windows on that end face as well."""
    y = s0
    while y < s1:
        wd = rng.uniform(8, 22)
        skip = False
        for g0, g1 in gaps:
            if y < g1 and y + wd > g0 - 3.0:
                if g0 - y > 3.0:
                    wd = g0 - y
                else:
                    y, skip = g1, True
                break
        if skip:
            continue
        hgt = rng.choice([6, 9, 12, 15, 21, 30]) + rng.uniform(-1, 1)
        wall_style = rng.integers(0, 3)
        if rng.random() < 0.45:
            wm = M.bricks(f"brick_{y:.0f}", rgb(rng.choice([0x8e3b2c, 0x9c4a35, 0x7a3a2e, 0xa65c3f])))
        else:
            wm = M.principled(f"wall{wall_style}_{y:.0f}", rgb(rng.choice([0xa8957a, 0xb8a98c, 0xcfc4ad, 0x8b8d90, 0x6e7378, 0xc9bfae, 0x9a8f80])), 0.85, noise=0.6, bump=0.8, scale=rng.uniform(15, 45))
        mk("bldg", box(depth, wd - 0.2, hgt, (edge + side * depth / 2, y + wd / 2, hgt / 2)), wm, col, parent=parent)
        gl = bmesh.new()
        add_windows(gl, Vector((edge, y, 0)), Vector((0, 1, 0)), Vector((-side, 0, 0)), wd, hgt)
        if any(abs(y + wd - g0) < 1e-6 for g0, _ in gaps):     # end face looking up the cross street
            add_windows(gl, Vector((edge, y + wd - 0.1, 0)), Vector((side, 0, 0)), Vector((0, 1, 0)), depth, hgt)
        if any(abs(y - g1) < 1e-6 for _, g1 in gaps):
            add_windows(gl, Vector((edge, y + 0.1, 0)), Vector((side, 0, 0)), Vector((0, -1, 0)), depth, hgt)
        mk("glass", gl, M.glass(f"glass{y:.0f}"), col, parent=parent)
        y += wd


STREETS = ["OAK ST", "MAPLE AVE", "ELM ST", "CEDAR LN", "PARK AVE", "2ND ST", "LINCOLN AVE", "BIRCH DR", "MAIN ST", "5TH AVE"]
HOUSE_WALLS = [0xe8e2d0, 0xcfd8dc, 0xb9c9a8, 0xd9c7a0, 0xf2f2ee, 0x9fb3c8, 0xc9b79c, 0xd8c3b8]
DOOR_COLS = [0x8b1e1e, 0x1f3a5f, 0x234f2e, 0xf2f2ee, 0x3b2a20]


def add_hydrant(col, M, rng, x, y):
    red = M.principled("hydrant", rgb(rng.choice([0xb01c1c, 0xb01c1c, 0xc9a400])), 0.4, 0.3, coat=0.4)
    mk("hyd_body", cylinder(0.11, 0.6, (x, y, 0.1), 16), red, col)
    mk("hyd_cap", cylinder(0.13, 0.1, (x, y, 0.7), 16), red, col)
    mk("hyd_noz", cylinder(0.05, 0.36, (x - 0.18, y, 0.45), 12, axis="x"), red, col)


def add_houses(col, M, rng, tf, parent, edge, side, s0, s1, curb, lot, gaps=()):
    """US suburban houses along local +y. Front walls at local x = edge (a lawn lies between sidewalk and house),
    bodies extend away from the street to edge + side*depth. curb = local x of the kerb, lot = (parkway, sidewalk)
    widths, tf(x, y) -> world (x, y) for trees. Houses keep out of the (g0, g1) gaps."""
    pw, swn = lot
    conc = M.concrete_slabs("sidewalk", 1.5)
    shingle = M.principled("shingle", rgb(rng.choice([0x3b3b3d, 0x4a4540, 0x2c3036, 0x5a3d33])), 0.9, noise=0.8, bump=0.8, scale=220)
    y, n = s0 + rng.uniform(0, 3), 0
    while y < s1:
        w = rng.uniform(10, 16)
        hit = [g for g in gaps if y < g[1] and y + w > g[0]]
        if hit:
            y = hit[0][1] + rng.uniform(0, 2)
            continue
        n += 1
        floors = 1 if rng.random() < 0.45 else 2
        depth, wallh = rng.uniform(8.5, 11.0), 3.0 * floors + 0.2
        fx = edge + side * rng.uniform(-0.8, 0.8)           # front wall
        toward = -side                                       # outward normal of the front wall (to the street)
        if rng.random() < 0.2:
            wm = M.bricks(f"hbrick{n}_{y:.0f}", rgb(rng.choice([0x8e3b2c, 0x9c4a35, 0x7a3a2e, 0xa65c3f])))
        else:
            wm = M.principled(f"hwall{n}_{y:.0f}", rgb(rng.choice(HOUSE_WALLS)), 0.85, noise=0.3, bump=0.25, scale=120)
        mk("house", box(depth, w, wallh, (fx + side * depth / 2, y + w / 2, wallh / 2)), wm, col, parent=parent)
        # gabled roof, ridge parallel to the street
        rise = (depth + 1.0) / 2 * rng.uniform(0.35, 0.5)
        xa, xb, xm = fx - side * 0.5, fx + side * (depth + 0.5), fx + side * depth / 2
        ya, yb = y - 0.4, y + w + 0.4
        rb, gb = bmesh.new(), bmesh.new()
        v = [rb.verts.new(q) for q in ((xa, ya, wallh), (xb, ya, wallh), (xm, ya, wallh + rise),
                                       (xa, yb, wallh), (xb, yb, wallh), (xm, yb, wallh + rise))]
        for f_ in ((0, 2, 5, 3), (1, 4, 5, 2), (0, 3, 4, 1)):
            rb.faces.new([v[i] for i in f_])
        g = [gb.verts.new(q) for q in ((xa, ya, wallh), (xb, ya, wallh), (xm, ya, wallh + rise),
                                       (xa, yb, wallh), (xb, yb, wallh), (xm, yb, wallh + rise))]
        gb.faces.new([g[0], g[1], g[2]]); gb.faces.new([g[3], g[5], g[4]])
        mk("roof", rb, shingle, col, parent=parent); mk("gable", gb, wm, col, parent=parent)
        # door, porch, garage
        garage = rng.random() < 0.75
        gw = float(rng.choice([2.7, 4.9])) if garage else 0.0
        if rng.random() < 0.5:
            dy, gy = y + 1.5, y + w - 0.4 - gw / 2
        else:
            dy, gy = y + w - 1.5, y + 0.4 + gw / 2
        fxs = fx + toward * 0.03
        mk("door", box(0.06, 0.95, 2.1), M.principled(f"door{n}", rgb(rng.choice(DOOR_COLS)), 0.4, 0.0, coat=0.3), col, (fxs, dy, 1.05), parent=parent)
        mk("porch", box(1.6, 1.8, 0.18), conc, col, (fx + toward * 0.8, dy, 0.09), parent=parent)
        if garage:
            mk("garage", box(0.06, gw, 2.1), M.principled(f"gar{n}", rgb(rng.choice([0xf2f2ee, 0xd8d2c0, 0xb8bcc0])), 0.5, noise=0.2, bump=0.4, scale=60),
               col, (fxs, gy, 1.05), parent=parent)
            dwid = gw + 0.4                                   # driveway: parkway apron + lawn run (the sidewalk is continuous)
            for a_, b_ in ((curb + side * 0.02, curb + side * pw), (curb + side * (pw + swn), fx)):
                slab(col, "drive", conc, min(a_, b_), max(a_, b_), gy - dwid / 2, gy + dwid / 2, -0.1, 0.13, parent=parent)
        gl = bmesh.new()                                      # front windows
        xp = fx + toward * 0.012
        for fl in range(floors):
            zc = 1.6 + 3.0 * fl
            for yc in np.arange(y + 1.2, y + w - 0.9, 2.9):
                if fl == 0 and (abs(yc - dy) < 1.5 or (garage and abs(yc - gy) < gw / 2 + 0.8)):
                    continue
                gl.faces.new([gl.verts.new((xp, yc - 0.55, zc - 0.65)), gl.verts.new((xp, yc + 0.55, zc - 0.65)),
                              gl.verts.new((xp, yc + 0.55, zc + 0.65)), gl.verts.new((xp, yc - 0.55, zc + 0.65))])
        mk("hglass", gl, M.glass("hglass"), col, parent=parent)
        if rng.random() < 0.6:                                # mailbox on a post at the kerb
            my = y + rng.uniform(1.0, w - 1.0)
            mx = curb + side * (pw * 0.5)
            mk("mb_post", box(0.08, 0.08, 0.95), M.principled("mbpost", rgb(0x5a4a3a), 0.8), col, (mx, my, 0.5), parent=parent)
            mk("mb", box(0.22, 0.45, 0.22), M.principled("mbox", rgb(0x1a1a1a), 0.4, 0.5), col, (mx, my, 1.05), parent=parent)
        if rng.random() < 0.35:                               # lawn tree (never in front of the driveway)
            ty = y + rng.uniform(1.0, w - 1.0)
            if not (garage and abs(ty - gy) < gw / 2 + 1.5):
                add_tree(col, M, rng, *tf(fx - side * rng.uniform(1.8, 3.2), ty))
        y += w + rng.uniform(4.5, 8.0)                        # side yard


def seg(a, b, gaps):
    """[a, b] minus the (g0, g1) gaps, as a list of (s0, s1) pieces."""
    out, cur = [], a
    for g0, g1 in sorted(gaps):
        if g0 > cur:
            out.append((cur, min(g0, b)))
        cur = max(cur, g1)
    if cur < b:
        out.append((cur, b))
    return [(s0, s1) for s0, s1 in out if s1 - s0 > 1e-3]


def slab(col, name, mat, x0, x1, y0, y1, z0, z1, parent=None):
    return mk(name, box(x1 - x0, y1 - y0, z1 - z0, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)), mat, col, parent=parent)


def add_windows(gl, base, along, normal, wd, hgt):
    """Window grid on a vertical face: `base` = left end of the face at z=0, `along` unit vector, `normal` outward."""
    nw = max(2, int(wd / 2.6))
    for fl in range(max(1, int(hgt // 3.2))):
        zc = 0.9 + fl * 3.2 + (1.2 if fl == 0 else 0.6)
        zh = 2.4 if fl == 0 else 1.5
        for k in range(nw):
            c = base + along * ((k + 0.5) * wd / nw) + normal * 0.01
            hw_ = wd / nw * 0.62 / 2
            a_, b_ = c - along * hw_, c + along * hw_
            gl.faces.new([gl.verts.new((a_.x, a_.y, zc - zh / 2)), gl.verts.new((b_.x, b_.y, zc - zh / 2)),
                          gl.verts.new((b_.x, b_.y, zc + zh / 2)), gl.verts.new((a_.x, a_.y, zc + zh / 2))])


def add_frontage(col, M, rng, parent, edge, side, s0, s1, gaps=(), depth=12.0):
    """Row of buildings along local +y from s0 to s1; facade plane at local x=edge, bodies extend to x=edge+side*depth.
    Buildings stop at the (g0, g1) gaps (a cross street) and get windows on that end face as well."""
    y = s0
    while y < s1:
        wd = rng.uniform(8, 22)
        skip = False
        for g0, g1 in gaps:
            if y < g1 and y + wd > g0 - 3.0:
                if g0 - y > 3.0:
                    wd = g0 - y
                else:
                    y, skip = g1, True
                break
        if skip:
            continue
        hgt = rng.choice([6, 9, 12, 15, 21, 30]) + rng.uniform(-1, 1)
        wall_style = rng.integers(0, 3)
        if rng.random() < 0.45:
            wm = M.bricks(f"brick_{y:.0f}", rgb(rng.choice([0x8e3b2c, 0x9c4a35, 0x7a3a2e, 0xa65c3f])))
        else:
            wm = M.principled(f"wall{wall_style}_{y:.0f}", rgb(rng.choice([0xa8957a, 0xb8a98c, 0xcfc4ad, 0x8b8d90, 0x6e7378, 0xc9bfae, 0x9a8f80])), 0.85, noise=0.6, bump=0.8, scale=rng.uniform(15, 45))
        mk("bldg", box(depth, wd - 0.2, hgt, (edge + side * depth / 2, y + wd / 2, hgt / 2)), wm, col, parent=parent)
        gl = bmesh.new()
        add_windows(gl, Vector((edge, y, 0)), Vector((0, 1, 0)), Vector((-side, 0, 0)), wd, hgt)
        if any(abs(y + wd - g0) < 1e-6 for g0, _ in gaps):     # end face looking up the cross street
            add_windows(gl, Vector((edge, y + wd - 0.1, 0)), Vector((side, 0, 0)), Vector((0, 1, 0)), depth, hgt)
        if any(abs(y - g1) < 1e-6 for _, g1 in gaps):
            add_windows(gl, Vector((edge, y + 0.1, 0)), Vector((side, 0, 0)), Vector((0, -1, 0)), depth, hgt)
        mk("glass", gl, M.glass(f"glass{y:.0f}"), col, parent=parent)
        y += wd


def build_world(col, M, rng, p):
    """Street along +y (road at x in [-road, 0]). With p["x"] a cross street is cut in at y = yi (4-way intersection);
    with p["hood"] as well, the surroundings are a US residential neighbourhood instead of downtown. Ground pieces never
    overlap (no z-fighting): the cross carriageway owns the junction, the main road is split around it.
    Markings are US style: crosswalk = two parallel white lines, 24 in stop lines 1.2 m short of the crosswalk."""
    y0, y1 = -20.0, 190.0
    sw, road, sw2 = p["sw_w"], p["road_w"], p["sw2_w"]
    X, H = p.get("x"), p.get("hood")
    conc = M.concrete_slabs("sidewalk", rng.choice([1.2, 1.5, 1.8]))
    asp = M.asphalt()
    curb_m = M.principled("curb_m", rgb(0x8a8a88), 0.8, noise=0.5, bump=0.3, scale=80)
    yel, wht = M.principled("paint_y", rgb(0xd9a400), 0.7), M.principled("paint_w", rgb(0xdedede), 0.7, noise=0.3, bump=0.2, scale=120)
    FOOT = (-0.25, 0.15)          # footway slab z-range (top at 0.15)
    LW, SLW = 0.3, 0.6            # crosswalk line / stop line width (12 in / 24 in)
    if X:
        cs, csw, yi, cw_w = X["cs"], X["csw"], X["yi"], X["cw_w"]
        xcR, xcL, slR, slL = X["xcR"], X["xcL"], X["slR"], X["slL"]
        r0, r1 = yi - cs / 2, yi + cs / 2
        g0, g1 = r0 - csw, r1 + csw
        armR, armL = (60.0, road + 60.0) if H else (sw + 12.0 + 45.0, road + sw2 + 12.0 + 45.0)
        road_gaps, foot_gaps = [(r0, r1)], [(g0, g1)]
    else:
        road_gaps = foot_gaps = []
    for a_, b_ in seg(y0, y1, road_gaps):
        slab(col, "road", asp, -road, 0.1, a_, b_, -0.4, 0.0)
        slab(col, "curb", curb_m, -0.16, 0.02, a_, b_, -0.005, 0.155)
        slab(col, "curb2", curb_m, -road - 0.02, -road + 0.16, a_, b_, -0.005, 0.155)
    if not H:
        for a_, b_ in seg(y0, y1, foot_gaps):
            slab(col, "sidewalk", conc, 0.0, sw, a_, b_, *FOOT)
            slab(col, "sidewalk2", conc, -road - sw2, -road, a_, b_, *FOOT)
            if p["verge"] > 0.05:
                slab(col, "verge", M.principled("grass", rgb(0x3d5a2a), 0.95, noise=0.8, bump=1.0, scale=300), sw, sw + p["verge"], a_, b_, -0.28, 0.12)
    if X:
        slab(col, "xroad", asp, -armL, armR, r0, r1, -0.4, 0.0)
        for xa, xb in ((-armL, -road), (0.0, armR)):
            if not H:                                         # footways of the cross street incl. the four corners
                slab(col, "xwalkS", conc, xa, xb, g0, r0, *FOOT)
                slab(col, "xwalkN", conc, xa, xb, r1, g1, *FOOT)
            kgap = [(xcR - cw_w / 2 - 0.15, xcR + cw_w / 2 + 0.15)] if (H and p.get("ramp") and xa == 0.0) else \
                   [(xcL - cw_w / 2 - 0.15, xcL + cw_w / 2 + 0.15)] if (H and p.get("ramp")) else []
            for ka, kb in seg(xa, xb, kgap):
                slab(col, "xcurbS", curb_m, ka, kb, r0 - 0.02, r0 + 0.16, -0.005, 0.155)
                slab(col, "xcurbN", curb_m, ka, kb, r1 - 0.16, r1 + 0.02, -0.005, 0.155)
        if not H:                                             # residential streets: no centre line
            for a_, b_ in seg(y0, y1, [(r0 - cw_w - 2.6, r1 + cw_w + 2.6)]):
                for dx in (-0.07, 0.07):
                    slab(col, "cl", yel, -road / 2 + dx - 0.05, -road / 2 + dx + 0.05, a_, b_, 0, 0.004)
            for a_, b_ in seg(-armL, armR, [(slL - 0.9, slR + 0.9)]):
                for dy in (-0.07, 0.07):
                    slab(col, "cl", yel, a_, b_, yi + dy - 0.05, yi + dy + 0.05, 0, 0.004)
        # four marked crosswalks: two parallel lines along the walking direction, cw_w apart
        if p.get("ladder"):        # continental crosswalk: bars parallel to the traffic they stop, spaced along the walking direction
            bw, pitch = rng.uniform(0.4, 0.6), rng.uniform(0.9, 1.25)
            for xc in (xcR, xcL):                                  # across the cross street: bars along x
                for yb in np.arange(r0 + 0.45, r1 - 0.3, pitch):
                    slab(col, "cw", wht, xc - cw_w / 2, xc + cw_w / 2, yb - bw / 2, yb + bw / 2, 0, 0.004)
            for ya, yb_ in ((r0 - cw_w - 0.2, r0 - 0.2), (r1 + 0.2, r1 + cw_w + 0.2)):     # across the main road: bars along y
                for xb in np.arange(-road + 0.45, -0.3, pitch):
                    slab(col, "cw", wht, xb - bw / 2, xb + bw / 2, ya, yb_, 0, 0.004)
        else:
            for yb in (r0 - 0.2 - LW / 2, r0 - cw_w - 0.2 + LW / 2, r1 + 0.2 + LW / 2, r1 + cw_w + 0.2 - LW / 2):
                slab(col, "cw", wht, -road, 0.0, yb - LW / 2, yb + LW / 2, 0, 0.004)
            for xc in (xcR, xcL):
                for xb in (xc - cw_w / 2 + LW / 2, xc + cw_w / 2 - LW / 2):
                    slab(col, "cw", wht, xb - LW / 2, xb + LW / 2, r0, r1, 0, 0.004)
        # 24 in stop lines, one per approach (right-hand traffic)
        ysn, ysf = r0 - cw_w - 1.7, r1 + cw_w + 1.7
        slab(col, "stopline", wht, -road / 2 - 0.05, -0.05, ysn - SLW / 2, ysn + SLW / 2, 0, 0.004)
        slab(col, "stopline", wht, -road + 0.05, -road / 2 + 0.05, ysf - SLW / 2, ysf + SLW / 2, 0, 0.004)
        slab(col, "stopline", wht, slR - SLW / 2, slR + SLW / 2, yi + 0.1, r1 - 0.1, 0, 0.004)
        slab(col, "stopline", wht, slL - SLW / 2, slL + SLW / 2, r0 + 0.1, yi - 0.1, 0, 0.004)
    else:
        for dx in (-0.07, 0.07):
            mk("cl", box(0.1, y1 - y0, 0.004, (-road / 2 + dx, (y0 + y1) / 2, 0.002)), yel, col)
        cy = p["sign_y"] + p["cw_off"]          # crosswalk (two lines) + stop line, at the sign
        for yb in (cy + 0.1 + LW / 2, cy + 3.1 - LW / 2):
            slab(col, "cw", wht, -road, 0.0, yb - LW / 2, yb + LW / 2, 0, 0.004)
        slab(col, "stopline", wht, -road / 2 - 0.05, -0.05, cy - 1.7, cy - 1.7 + SLW, 0, 0.004)
    if H:
        pw, swn = H["pw"], H["swn"]
        U_ = pw + swn                              # kerb to outer edge of the sidewalk
        grass = M.principled("grass", rgb(rng.choice([0x5a6532, 0x6a6c38, 0x50602d]) if p.get("bare") else rng.choice([0x3d5a2a, 0x4a6b2f, 0x56752f])), 0.95, noise=0.8, bump=1.0, scale=300)
        tact = M.principled("tactile", rgb(0x8f4033), 0.85, noise=0.5, bump=0.8, scale=150) if rng.random() < 0.6 else conc
        uc, hw = pw + swn / 2, cw_w / 2 + 0.15
        for xs in (+1, -1):                        # four blocks: lawn everywhere, concrete corner pad + sidewalks on top
            for ys in (+1, -1):
                wx = lambda u0, u1, xs=xs: (u0, u1) if xs > 0 else (-road - u1, -road - u0)
                wy = lambda v0, v1, ys=ys: (r1 + v0, r1 + v1) if ys > 0 else (r0 - v1, r0 - v0)
                Vmax = (y1 - r1) if ys > 0 else (r0 - y0)
                slab(col, "lawn", grass, *wx(0.02, 60.0), *wy(0.0, Vmax), -0.4, 0.10)
                if p.get("ramp"):        # dropped kerb at the crosswalk: flat landing + a 1.2 m wedge down to the road (tactile pad)
                    for u0, u1 in seg(0.0, U_, [(uc - hw, uc + hw)]):
                        slab(col, "corner", conc, *wx(u0, u1), *wy(0.0, U_), *FOOT)
                    slab(col, "ramp_flat", conc, *wx(uc - hw, uc + hw), *wy(1.2, U_), *FOOT)
                    xa_, xb_ = wx(uc - hw, uc + hw)
                    ya_, yb_ = wy(0.0, 1.2)
                    mk("ramp", wedge(xa_, xb_, ya_ if ys > 0 else yb_, yb_ if ys > 0 else ya_), tact, col)
                else:
                    slab(col, "corner", conc, *wx(0.0, U_), *wy(0.0, U_), *FOOT)
                slab(col, "walk_m", conc, *wx(pw, U_), *wy(U_, Vmax), *FOOT)
                slab(col, "walk_x", conc, *wx(U_, 60.0), *wy(pw, U_), *FOOT)
        lawn = H["lawn"]
        edgeR_h, edgeL_h = U_ + lawn, -road - U_ - lawn
        hgap = [(r0 - U_ - 3.0, r1 + U_ + 3.0)]
        ident = lambda x, y: (x, y)
        add_houses(col, M, rng, ident, None, edgeR_h, +1, y0, y1, 0.0, (pw, swn), hgap)
        add_houses(col, M, rng, ident, None, edgeL_h, -1, y0, y1, -road, (pw, swn), hgap)
        rootc = bpy.data.objects.new("xroot", None); col.objects.link(rootc)
        rootc.location, rootc.rotation_euler = (0, yi, 0), (0, 0, -math.pi / 2)
        tfc = lambda x, y: (y, yi - x)             # cross-street frame -> world
        for side in (+1, -1):
            e = side * (cs / 2 + U_ + lawn)
            add_houses(col, M, rng, tfc, rootc, e, side, edgeR_h + 14.0, armR - 4.0, side * cs / 2, (pw, swn))
            add_houses(col, M, rng, tfc, rootc, e, side, -armL + 4.0, edgeL_h - 14.0, side * cs / 2, (pw, swn))
        tree_line = M.principled("endleaf", rgb(0x2f5a28), 0.9, noise=1.0, bump=1.0, scale=40)
        for xe in (armR + 3, -armL - 3):
            mk("xendwall", box(6, cs + 2 * U_ + 24, 11, (xe, yi, 5.5)), tree_line, col)
        mk("endwall", box(60, 6, 11, (-5, y1 + 3, 5.5)), tree_line, col)
        return
    # building frontage on both sides (windows are one dark glossy mesh per building)
    edgeR, edgeL = sw + p["verge"], -road - sw2
    add_frontage(col, M, rng, None, edgeR, +1, y0, y1, foot_gaps)
    add_frontage(col, M, rng, None, edgeL, -1, y0, y1, foot_gaps)
    if X:                         # rows along the cross street, in a frame rotated so local +y = world +x
        rootc = bpy.data.objects.new("xroot", None); col.objects.link(rootc)
        rootc.location, rootc.rotation_euler = (0, yi, 0), (0, 0, -math.pi / 2)
        for side in (+1, -1):                                  # local +x = world -y (south), -x = north
            add_frontage(col, M, rng, rootc, side * (cs / 2 + csw), side, edgeR + 12.0, armR)
            add_frontage(col, M, rng, rootc, side * (cs / 2 + csw), side, -armL, edgeL - 12.0)
        wall = M.principled("endw", rgb(0x9a8f80), 0.85, noise=0.5, bump=0.5, scale=25)
        for xe in (armR + 3, -armL - 3):
            mk("xendwall", box(6, cs + 2 * csw + 24, 28, (xe, yi, 14)), wall, col)
    # closing building at the end of the street
    mk("endwall", box(60, 6, 28, (-5, y1 + 3, 14)), M.principled("endw", rgb(0x9a8f80), 0.85, noise=0.5, bump=0.5, scale=25), col)


def add_bare_tree(col, M, rng, x, y):
    """leafless winter tree: trunk + four generations of thinning branches (about 100 thin cylinders)."""
    bark = M.principled("bark_bare", rgb(rng.choice([0x3b342d, 0x4a4238, 0x2f2a26])), 0.95, noise=0.7, bump=1.0, scale=30)
    def branch(p0, d, L, r, depth):
        mk("br", cylinder(r, L, (0, 0, 0), 5), bark, col, loc=tuple(p0), rot=tuple(d.to_track_quat("Z", "Y").to_euler()))
        if depth == 0:
            return
        for _ in range(int(rng.integers(2, 4))):
            nd = (d * 0.6 + Vector((rng.normal(0, 0.55), rng.normal(0, 0.55), rng.uniform(0.15, 0.7)))).normalized()
            branch(p0 + d * L * rng.uniform(0.35, 1.0), nd, L * rng.uniform(0.6, 0.85), max(r * 0.58, 0.008), depth - 1)
    H0 = rng.uniform(2.5, 4.0)
    branch(Vector((x, y, 0.15)), Vector((rng.normal(0, 0.06), rng.normal(0, 0.06), 1.0)).normalized(), H0, rng.uniform(0.10, 0.17), 4)


def add_tree(col, M, rng, x, y):
    if REAL.get("bare"):
        return add_bare_tree(col, M, rng, x, y)
    h = rng.uniform(3.0, 3.6)
    mk("trunk", cylinder(rng.uniform(0.09, 0.14), h, (x, y, 0.15), 12), M.principled("bark", rgb(0x4a3a2c), 0.9, noise=0.7, bump=1.0, scale=30), col)
    leaf = M.principled(f"leaf{rng.integers(4)}", rgb(rng.choice([0x2a5522, 0x335f25, 0x3d6a28, 0x2c4f1f])), 0.65, noise=1.0, bump=1.0, scale=40)
    tex = bpy.data.textures.new("tc", "CLOUDS"); tex.noise_scale = 0.35
    for _ in range(int(rng.integers(4, 8))):
        bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=4, radius=rng.uniform(0.7, 1.1))
        bmesh.ops.translate(bm, vec=(x + rng.uniform(-1.0, 1.0), y + rng.uniform(-1.0, 1.0), 0.15 + h + rng.uniform(0.3, 1.8)), verts=bm.verts)
        o = mk("canopy", bm, leaf, col)
        for poly in o.data.polygons:
            poly.use_smooth = True
        d = o.modifiers.new("disp", "DISPLACE"); d.texture = tex; d.strength = 0.45; d.mid_level = 0.4


def add_lamp(col, M, rng, x, y):
    m = M.principled("lamp", rgb(0x2c2f33), 0.5, 0.5)
    mk("lamp_pole", cylinder(0.07, 7.5, (x, y, 0.15), 14), m, col)
    mk("lamp_arm", cylinder(0.04, 2.0, (x, y, 7.4), 10, axis="x"), m, col)


def add_car(col, M, rng, x, y, yaw=0.0):
    paint = M.principled(f"car{rng.integers(1e9)}", rgb(rng.choice([0xc8c8c8, 0x1a1a1a, 0x7a1717, 0x1c3d6e, 0x5b5e62, 0xd8d0b8])), 0.3, 0.3, coat=0.6)
    L, Wd = rng.uniform(4.3, 4.8), 1.8
    root = bpy.data.objects.new("car", None); col.objects.link(root)
    root.location, root.rotation_euler = (x, y, 0), (0, 0, yaw)
    bevel(mk("car_body", box(Wd, L, 0.62, (0, 0, 0.62)), paint, col, parent=root), 0.16, 5)
    bevel(mk("car_cab", box(Wd * 0.9, L * 0.5, 0.55, (0, -0.15, 1.18)), paint, col, parent=root), 0.2, 5)
    glass = M.glass("carglass")
    bevel(mk("car_glass", box(Wd * 0.91, L * 0.47, 0.36, (0, -0.15, 1.2)), glass, col, parent=root), 0.1, 4)
    if rng.random() < 0.55:               # red tail / brake lamps on the end facing the camera (red-lamp look-alikes)
        tail = M.emissive_flat("tail_lamp", rgb(0xff1010), 3.0)
        for sx in (-1, 1):
            mk("tail", box(0.30, 0.03, 0.12, (0, 0, 0)), tail, col, (sx * (Wd / 2 - 0.3), -L / 2 - 0.01, 0.82), parent=root)
    tire = M.principled("tire", rgb(0x101010), 0.9)
    for sx in (-1, 1):
        for sy in (-1, 1):
            mk("wheel", cylinder(0.33, 0.22, (sx * (Wd / 2 - 0.05), sy * L * 0.32, 0.33), 20, axis="x"), tire, col, parent=root)


def setup_render(scn, a):
    scn.render.engine = "CYCLES"
    cy = scn.cycles
    cy.samples = a.samples; cy.use_adaptive_sampling = True; cy.adaptive_threshold = 0.02
    cy.use_denoising = True
    try:
        cy.denoiser = "OPTIX"
    except Exception:
        pass
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"; prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    cy.device = "GPU"
    cy.max_bounces = 6; cy.glossy_bounces = 4; cy.transmission_bounces = 4
    scn.render.resolution_x, scn.render.resolution_y, scn.render.resolution_percentage = a.width, a.height, 100
    scn.render.image_settings.file_format = "PNG"; scn.render.image_settings.color_mode = "RGB"
    try:
        scn.view_settings.view_transform = "AgX"
    except Exception:
        pass


def setup_sky(scn, rng, overcast_p=0.3):
    w = bpy.data.worlds.new("sky"); scn.world = w; w.use_nodes = True
    nt = w.node_tree
    sky = nt.nodes.new("ShaderNodeTexSky"); sky.sky_type = "MULTIPLE_SCATTERING"
    overcast = rng.random() < overcast_p
    elev = math.radians(rng.uniform(12, 70))
    sky.sun_elevation, sky.sun_rotation = elev, math.radians(rng.uniform(0, 360))
    sky.air_density, sky.aerosol_density = rng.uniform(0.8, 1.6), (rng.uniform(5, 14) if overcast else rng.uniform(0.5, 3))
    sky.sun_intensity = 0.25 if overcast else 1.0
    sky.sun_disc = not overcast
    bg = nt.nodes["Background"]; bg.inputs["Strength"].default_value = rng.uniform(0.7, 1.1)
    vs = scn.view_settings
    vs.exposure = rng.uniform(-1.3, -0.6)
    for look in ("AgX - Medium High Contrast", "Medium High Contrast", "AgX - High Contrast", "High Contrast"):
        try:
            vs.look = look; break
        except Exception:
            pass
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    return dict(sun_elev=math.degrees(elev), overcast=int(overcast))


def make_camera(scn, a):
    cam = bpy.data.cameras.new("cam"); cam.lens, cam.sensor_width = a.focal_mm, 36.0
    cam.clip_start, cam.clip_end = 0.05, 400
    co = bpy.data.objects.new("cam", cam); bpy.context.scene.collection.objects.link(co); scn.camera = co
    return co


def depth_visible(scn, cam_pos, targets, own):
    """fraction of sample points on the sign not blocked by something else."""
    dg = bpy.context.evaluated_depsgraph_get()
    vis = 0
    for t in targets:
        d = t - cam_pos; dist = d.length
        hit, loc, _, _, obj, _ = scn.ray_cast(dg, cam_pos, d / dist, distance=dist - 0.02)
        vis += (not hit) or (obj in own)
    return vis / len(targets)


def sign_corners(obj):
    return [obj.matrix_world @ Vector(c) for c in obj.bound_box]


def stop_label(scn, cam, a, root, bbox_obj, parts, h, pos, max_occ):
    """label for the stop sign this frame: camera-frame centre (x right, y down, z forward), clipped image box, truncation, occlusion; None if unusable"""
    centre = root.matrix_world @ Vector((0, 0, h))
    local = cam.matrix_world.inverted() @ centre            # blender cam: x right, y up, -z forward
    X, Y, Z = local.x, -local.y, -local.z
    if Z < 0.5:
        return None
    ndc = [world_to_camera_view(scn, cam, c) for c in sign_corners(bbox_obj)]
    if any(n.z <= 0 for n in ndc):
        return None
    us = [n.x * a.width for n in ndc]; vs = [(1 - n.y) * a.height for n in ndc]
    x0, x1, y0, y1 = min(us), max(us), min(vs), max(vs)
    full = max((x1 - x0) * (y1 - y0), 1e-6)
    cx0_, cx1_, cy0_, cy1_ = max(x0, 0), min(x1, a.width - 1), max(y0, 0), min(y1, a.height - 1)
    if cx1_ <= cx0_ or cy1_ <= cy0_:
        return None
    trunc = 1 - (cx1_ - cx0_) * (cy1_ - cy0_) / full
    if trunc > 0.5 or (cy1_ - cy0_) < 6 or (cx1_ - cx0_) < 6:
        return None
    # occlusion: 3x3 sample points across the front of the sign
    bb = [Vector(c) for c in bbox_obj.bound_box]
    lo = Vector((min(c.x for c in bb), min(c.y for c in bb), min(c.z for c in bb)))
    hi = Vector((max(c.x for c in bb), max(c.y for c in bb), max(c.z for c in bb)))
    pts = [bbox_obj.matrix_world @ Vector((lo.x + (hi.x - lo.x) * u, lo.y - 0.002, lo.z + (hi.z - lo.z) * v))
           for u in (0.15, 0.5, 0.85) for v in (0.15, 0.5, 0.85)]
    occ = 1 - depth_visible(scn, pos, pts, set(parts))
    if occ > max_occ:
        return None
    return dict(X=X, Y=Y, Z=Z, box=(cx0_, cy0_, cx1_, cy1_), trunc=trunc, occ=occ)


def junction_label(cam, a, jx, jy):
    """label for the junction footprint jx=(x0,x1) by jy=(y0,y1) on the ground (world metres): its image box clipped to the frame,
    and the camera-frame position (x right, y down, z forward) of the NEARER end of the NEAR edge (y = jy[0]): its forward depth z is the
    distance target, and it is the point that sets the bottom row of the box. None when it is not visible (behind the camera, or below
    the bottom of the frame) or the box is tiny."""
    inv = cam.matrix_world.inverted()

    def cf(x, y):
        l = inv @ Vector((x, y, 0.0))
        return Vector((l.x, -l.y, -l.z))
    n0, n1 = cf(jx[0], jy[0]), cf(jx[1], jy[0])
    mid = n0 if n0.z <= n1.z else n1
    fx = a.focal_mm / 36.0 * a.width; cx, cy = a.width / 2, a.height / 2
    if mid.z < 1.0 or cy + fx * mid.y / mid.z > a.height - 2:
        return None
    corners = [cf(jx[0], jy[0]), cf(jx[1], jy[0]), cf(jx[1], jy[1]), cf(jx[0], jy[1])]
    zn, poly = 0.3, []                                      # clip the footprint against the near plane z >= zn
    for i in range(4):
        p_, q_ = corners[i], corners[(i + 1) % 4]
        pin, qin = p_.z >= zn, q_.z >= zn
        if pin:
            poly.append(p_)
        if pin != qin:
            poly.append(p_ + (q_ - p_) * ((zn - p_.z) / (q_.z - p_.z)))
    if len(poly) < 3:
        return None
    uv = [(cx + fx * p_.x / p_.z, cy + fx * p_.y / p_.z) for p_ in poly]
    u0, u1, v0, v1 = min(u for u, _ in uv), max(u for u, _ in uv), min(v for _, v in uv), max(v for _, v in uv)
    full = max((u1 - u0) * (v1 - v0), 1e-6)
    bx0, bx1, by0, by1 = max(u0, 0), min(u1, a.width - 1), max(v0, 0), min(v1, a.height - 1)
    if bx1 - bx0 < 12 or by1 - by0 < 6:
        return None
    return dict(X=mid.x, Y=mid.y, Z=mid.z, box=(bx0, by0, bx1, by1), trunc=1 - (bx1 - bx0) * (by1 - by0) / full, occ=0.0)


# ------------------------------------------------------------------ main
def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    setup_render(scn, a)
    cam = make_camera(scn, a)
    fx = a.focal_mm / 36.0 * a.width
    json.dump(dict(width=a.width, height=a.height, fx=fx, fy=fx, cx=a.width / 2, cy=a.height / 2, camera_height_m=1.6,
                   note="camera frame: x right, y down, z forward"), open(os.path.join(a.out, "camera.json"), "w"), indent=1)
    cf = open(os.path.join(a.out, "labels.csv"), "w", newline=""); cw = csv.writer(cf)
    cw.writerow("split seq clip frame image sign_type distance_m X_m Y_m Z_m xmin ymin xmax ymax truncation occlusion euclid_m sign_state sun_elev overcast scene cross_light".split())
    af = ac = None
    if a.approach_dataset:
        af = open(os.path.join(a.out, "approach.csv"), "w", newline=""); ac = csv.writer(af)
        ac.writerow("split seq clip frame image scene state corner_dist_m cam_height_m pitch_deg heading_deg sun_elev overcast".split())
    for split, n_clips in (("train", a.train_clips), ("val", a.val_clips)):
        seq = f"synth_walk_{split}"
        imgdir = os.path.join(a.out, "data_2d_raw", seq, "image_00", "data_rect"); os.makedirs(imgdir, exist_ok=True)
        kf = open(os.path.join(a.out, f"{seq}_kitti_style.txt"), "w")
        frame = 0
        for clip in range(n_clips):
            rng = np.random.default_rng([a.seed, 0 if split == "train" else 1, clip])
            # ---- fresh scene
            for o in list(bpy.data.objects):
                if o != cam:
                    bpy.data.objects.remove(o)
            for blk in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.images):
                for b in list(blk):
                    if b.users == 0:
                        blk.remove(b)
            col = scn.collection
            M = Mats(rng)
            far = a.far_none_frac > 0 and rng.random() < a.far_none_frac    # residential street, first junction 35-80 m ahead
            kind = "intersection" if rng.random() < a.intersection_clip_frac else "stop"
            inter = kind == "intersection" or rng.random() < a.intersection_frac   # signalled clips are always at a crossing
            if far:
                kind, inter = "stop", True
            hood = kind == "stop" and inter and (far or rng.random() < a.neighborhood_frac)  # US residential 4-way stop
            REAL["worn"] = a.worn_asphalt
            REAL["bare"] = a.bare_prob > 0 and rng.random() < a.bare_prob
            road = rng.uniform(6.0, 7.5) if hood else rng.uniform(6.5, 9.0)
            p = dict(sw_w=rng.uniform(2.6, 4.2), road_w=road, sw2_w=rng.uniform(2.5, 4.0),
                     verge=0.0 if inter else rng.choice([0.0, 0.0, rng.uniform(0.8, 2.5)]),
                     sign_y=a.max_dist + rng.uniform(2, 8) + (70.0 if far else 0.0), cw_off=rng.uniform(0.6, 2.0),
                     bare=REAL["bare"], ladder=a.ladder_prob > 0 and rng.random() < a.ladder_prob,
                     ramp=hood and a.ramp_prob > 0 and rng.random() < a.ramp_prob)
            state = "hand" if rng.random() < a.dont_walk_frac else "walk"
            cross_light = ""
            tx = 0.55                                                              # x of street trees / lamps
            if inter:
                cw_w = 2.4 if hood else 3.0                                        # crosswalk width
                cs = rng.uniform(6.0, 7.5) if hood else rng.uniform(6.5, 10.0)     # cross street width
                if hood:
                    pw_, swn_ = rng.uniform(1.6, 2.4), rng.uniform(1.4, 1.8)       # grass parkway, sidewalk
                    foot = pw_ + swn_
                    p.update(sw_w=foot, sw2_w=foot, cam_x=pw_ + swn_ / 2 + rng.uniform(-0.3, 0.3),
                             hood=dict(pw=pw_, swn=swn_, lawn=rng.uniform(5.5, 8.5)))
                    csw, xcR, xcL, tx = foot, pw_ + swn_ / 2, -road - (pw_ + swn_ / 2), pw_ / 2
                else:
                    csw = rng.uniform(2.5, 3.5)
                    xcR, xcL = p["sw_w"] / 2, -road - p["sw2_w"] / 2
                slR, slL, yo = xcR + cw_w / 2 + 1.5, xcL - cw_w / 2 - 1.5, cw_w + 1.7   # stop lines; kerb-to-stop-line distance
                if kind == "stop":    # sign stands 0-1.5 m short of the stop line
                    yi = p["sign_y"] + cs / 2 + yo + rng.uniform(0, 1.5)
                else:                 # intersection clip: p["sign_y"] is the outer edge of the near crosswalk (distance reference)
                    yi = p["sign_y"] + cw_w + 0.2 + cs / 2
                p["x"] = dict(cs=cs, csw=csw, yi=yi, cw_w=cw_w, xcR=xcR, xcL=xcL, slR=slR, slL=slL)
            scene_name = "neighborhood" if hood else ("intersection" if inter else "block")
            build_world(col, M, rng, p)
            if os.environ.get("KERB_MARKER") and inter:          # debug: a thin red wall on the corner line (y = cross street kerb) to check the labels
                slab(col, "kerb_marker", M.emissive_flat("kerb_marker", (1.0, 0.0, 0.0, 1.0), 6.0), -road, p["sw_w"], yi - cs / 2 - 0.03, yi - cs / 2 + 0.03, 0.0, 0.2)
            yaw = 0.0
            root = bbox_obj = parts = h = size = None
            if not inter:
                yaw = math.radians(rng.uniform(-30, 30)) + math.radians(rng.uniform(-25, 25))
                root, bbox_obj, parts, h, size = build_stop(col, M, rng, rng.uniform(0.35, 0.8), p["sign_y"], yaw)
            elif kind == "stop":
                yaw = math.radians(rng.uniform(-8, 8))
                off = (lambda: rng.uniform(0.6, 1.4)) if hood else (lambda: rng.uniform(0.4, 0.8))
                blade = lambda: rng.choice(STREETS) if hood else None
                root, bbox_obj, parts, h, size = build_stop(col, M, rng, off() if hood else rng.uniform(0.35, 0.8), p["sign_y"], yaw, plaque=True, blade=blade())
                sl = lambda: rng.uniform(0, 1.5)
                for sxp, syp, yw in ((-road - off(), yi + cs / 2 + yo + sl(), math.pi),             # south-bound
                                     (slL - sl(), yi - cs / 2 - off(), -math.pi / 2),               # east-bound
                                     (slR + sl(), yi + cs / 2 + off(), math.pi / 2)):               # west-bound
                    build_stop(col, M, rng, sxp, syp, yw + math.radians(rng.uniform(-8, 8)), plaque=True, blade=blade())
                if hood:
                    add_hydrant(col, M, rng, tx if rng.random() < 0.5 else -road - tx, yi + (cs / 2 + 1.2 if rng.random() < 0.5 else -cs / 2 - 1.2))
            else:
                par_light, cross_light = ("green", "red") if state == "walk" else rng.choice([("yellow", "red"), ("red", "green")])
                yaw = math.radians(float(np.clip(rng.normal(0, 4), -8, 8)))
                # far-right corner pole (dressing), head faces the pedestrian crossing the cross street (-y)
                root, _, _, _, _ = build_walk(col, M, rng, rng.uniform(0.35, 0.8), yi + cs / 2 + rng.uniform(0.6, 1.3), yaw, state, pole_h=5.6)
                build_vehicle_head(col, M, rng, root, (0.0, 0.08 - 0.24, 4.7), 0.0, par_light)          # parallel vehicle head, same pole
                other = "walk" if cross_light == "green" else "hand"
                # near-right corner: head for the OTHER crossing, faces -x (seen from behind / edge-on)
                build_walk(col, M, rng, rng.uniform(0.35, 0.8), yi - cs / 2 - rng.uniform(0.6, 1.3), -math.pi / 2, other)
                # far-left corner: vehicle heads; the cross-street head faces +x = PERPENDICULAR to the walk head
                build_signal_pole(col, M, rng, -road - rng.uniform(0.4, 0.8), yi + cs / 2 + rng.uniform(0.6, 1.3), 5.8,
                                  [(0.0, 5.0, par_light), (math.pi / 2, 3.7, cross_light)])
                # clutter that can pass for a red pedestrian lamp: near-left corner pole with 1-2 more camera-facing vehicle heads
                build_signal_pole(col, M, rng, -road - rng.uniform(0.4, 0.8), yi - cs / 2 - rng.uniform(0.6, 1.3), rng.uniform(5.0, 6.0),
                                  [(0.0, rng.uniform(4.2, 5.2), par_light)] + ([(0.0, rng.uniform(3.0, 3.8), par_light)] if rng.random() < 0.5 else []))
            # distractors: trees, lamps, parked cars (never on the camera's path or in front of the sign)
            zone = (cs / 2 + csw + 3.0) if inter else 0.0
            free = lambda yy: (not inter) or abs(yy - yi) > zone
            y = rng.uniform(-10, 4)
            while y < p["sign_y"] + 60:
                if abs(y - p["sign_y"]) > 4.0 and free(y) and rng.random() < 0.6:
                    add_tree(col, M, rng, tx, y)
                y += rng.uniform(7, 13)
            for yl in np.arange(rng.uniform(-8, 4), p["sign_y"] + 60, rng.uniform(22, 32)):
                if abs(yl - p["sign_y"]) > 2.5 and free(yl):
                    add_lamp(col, M, rng, tx if hood else 0.35, yl)
            pk = 1.2 if hood else 1.4
            for xx, n in ((-pk, int(rng.integers(0, 4))), (-road + pk, int(rng.integers(0, 3)))):
                for _ in range(n):
                    yc = rng.uniform(-5, p["sign_y"] + 40)
                    if not inter or abs(yc - yi) > cs / 2 + 9:
                        add_car(col, M, rng, xx, yc)
            if inter:                 # cross traffic waiting at its stop lines
                for k in rng.choice(3, size=int(rng.integers(0, 3)), replace=False):
                    add_car(col, M, rng, slR + 1.5 + 6.5 * k + rng.uniform(0, 1.5), yi + cs / 4, math.pi / 2)
                for k in rng.choice(3, size=int(rng.integers(0, 3)), replace=False):
                    add_car(col, M, rng, slL - 1.5 - 6.5 * k - rng.uniform(0, 1.5), yi - cs / 4, math.pi / 2)
            sky = setup_sky(scn, rng, a.overcast_prob)
            if hood:                  # no tall buildings to shade the street: the open sky over-exposes, so pull it down
                scn.view_settings.exposure += a.hood_exposure
            # ---- walk: camera path, one stratified forward distance per frame, far -> near
            jx = jy = None
            if inter:                 # junction footprint: sidewalk outer edge to sidewalk outer edge, near to far crosswalk outer edge
                jy = (yi - cs / 2 - cw_w - 0.2, yi + cs / 2 + cw_w + 0.2)
                jx = (-road - p["sw2_w"], p["sw_w"])
            cx0 = p.get("cam_x") or rng.uniform(1.0, max(1.2, p["sw_w"] - 0.8))
            cam_h0 = rng.uniform(1.45, 1.75)
            edges = np.linspace(a.max_dist, a.min_dist, a.frames + 1)
            fwd = rng.uniform(edges[1:], edges[:-1])
            heading = math.radians(rng.normal(0, 4))
            if a.approach_dists:
                if not inter:
                    continue
                fwd = np.array([float(v) for v in a.approach_dists.split(",")])
            ref_y = jy[0] if a.approach_dists else p["sign_y"]
            if a.approach_dataset:
                if inter:             # distance ahead to the corner (cross street kerb line), dense near it; <0 = already past the kerb
                    nf = a.near_ft * 0.3048                    # dense around the threshold: 35% inside it, 15% just past the kerb
                    lo = np.array([0.0, -3.0, nf, 6.0]); hi = np.array([nf, 0.0, 6.0, 25.0])
                    k_ = rng.choice(4, size=a.frames, p=[0.35, 0.15, 0.20, 0.30])
                    fwd = np.sort(rng.uniform(lo[k_], hi[k_]))[::-1]
                    ref_y = yi - cs / 2
                    if far:
                        fwd = np.sort(rng.uniform(35.0, 80.0, size=a.frames))[::-1]
                # mid-block clips keep the usual distance-to-sign spacing: no junction anywhere in view -> state "none"
            kept = 0
            for i, dy in enumerate(fwd):
                cy_ = ref_y - dy
                phase = cy_ / 0.75 * 2 * math.pi
                pos = Vector((cx0 + 0.04 * math.sin(phase / 2) + rng.normal(0, 0.02), cy_, cam_h0 + 0.025 * abs(math.sin(phase)) + rng.normal(0, 0.01)))
                cam.location = pos
                pitch_deg = rng.normal(a.pitch_mean, a.pitch_sigma)
                cam.rotation_euler = (math.pi / 2 + math.radians(pitch_deg), math.radians(rng.normal(0, 0.8)),
                                      heading + math.radians(2.0 * math.sin(phase / 2)) + math.radians(rng.normal(0, 1.0)))
                bpy.context.view_layer.update()
                if a.approach_dataset:
                    state_ = "none" if (not inter or far) else ("past" if dy < 0 else ("within_5ft" if dy <= a.near_ft * 0.3048 else "approaching"))
                    name = f"{frame:010d}.png"
                    scn.render.filepath = os.path.join(imgdir, name)
                    bpy.ops.render.render(write_still=True)
                    if not a.no_phone_look:
                        phone_look(scn.render.filepath, np.random.default_rng([a.seed, 7, frame]), a.glare_prob, not a.no_jpeg)
                    ac.writerow([split, seq, clip, frame, f"data_2d_raw/{seq}/image_00/data_rect/{name}", scene_name, state_,
                                 f"{dy:.3f}" if (inter and not far) else "", f"{pos.z:.3f}", f"{pitch_deg:.2f}", f"{math.degrees(cam.rotation_euler[2]):.2f}",
                                 f"{sky['sun_elev']:.1f}", sky["overcast"]])
                    frame += 1; kept += 1
                    continue
                if a.approach_dists:
                    scn.render.filepath = os.path.join(imgdir, f"demo_{clip}_{dy:05.1f}m.png")
                    bpy.ops.render.render(write_still=True)
                    if not a.no_phone_look:
                        phone_look(scn.render.filepath, np.random.default_rng([a.seed, 7, clip, i]), a.glare_prob, not a.no_jpeg)
                    continue
                rows = []
                if kind == "stop":
                    sl_ = stop_label(scn, cam, a, root, bbox_obj, parts, h, pos, a.max_occlusion)
                    if sl_ is None:
                        continue
                    rows.append(("stop", sl_))
                if inter:
                    jl = junction_label(cam, a, jx, jy)
                    if jl is not None:
                        rows.append(("intersection", jl))
                    elif kind == "intersection":
                        continue
                if not rows:
                    continue
                name = f"{frame:010d}.png"
                scn.render.filepath = os.path.join(imgdir, name)
                bpy.ops.render.render(write_still=True)
                if not a.no_phone_look:
                    phone_look(scn.render.filepath, np.random.default_rng([a.seed, 7, frame]), a.glare_prob, not a.no_jpeg)   # own rng: scene sampling unchanged
                rel = f"data_2d_raw/{seq}/image_00/data_rect/{name}"
                for cls_name, L in rows:
                    X, Y, Z = L["X"], L["Y"], L["Z"]
                    x0_, y0_, x1_, y1_ = L["box"]
                    dist = Z if cls_name == "intersection" else math.hypot(X, Z)     # intersection: forward depth to its near edge; sign: ground range
                    cw.writerow([split, seq, clip, frame, rel, cls_name, f"{dist:.3f}", f"{X:.3f}", f"{Y:.3f}", f"{Z:.3f}",
                                 f"{x0_:.1f}", f"{y0_:.1f}", f"{x1_:.1f}", f"{y1_:.1f}", f"{L['trunc']:.3f}", f"{L['occ']:.3f}",
                                 f"{math.sqrt(X * X + Y * Y + Z * Z):.3f}", "", f"{sky['sun_elev']:.1f}", sky["overcast"],
                                 scene_name, cross_light])
                    if cls_name == "stop":
                        kf.write(f"{frame} {clip} {L['trunc']:.3f} {int(round(L['occ'] * 3))} 0 {x0_:.1f} {y0_:.1f} {x1_:.1f} {y1_:.1f} "
                                 f"{size[1]:.3f} {size[0]:.3f} {size[2]:.3f} {X:.3f} {Y:.3f} {Z:.3f} {yaw:.3f}\n")
                frame += 1; kept += 1
            cf.flush(); kf.flush()
            if af:
                af.flush()
            print(f"[{split}] clip {clip + 1}/{n_clips} {kind}: {kept} frames (total {frame})", flush=True)
        kf.close()
    cf.close()
    if af:
        af.close()
    print("done ->", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
