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
sys.modules.setdefault("render_dataset", sys.modules[__name__])      # scenery.py imports the mesh helpers from here
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import bpy, bmesh
except ModuleNotFoundError:
    sys.exit("This script must run inside Blender, not plain python:\n"
             '  "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b -P blender_sign_dataset.py -- --out walk_signs')
import numpy as np
from mathutils import Matrix, Vector
from bpy_extras.object_utils import world_to_camera_view

CLASSES = ["stop", "intersection"]
import scenery as SC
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
    ap.add_argument("--approach-dists", default="", help="demo mode: comma-separated forward distances (m) from the camera to the corner (cross-street kerb line); "
                    "renders one image per distance per intersection clip (demo_<clip>_<dist>m.png), no labels")
    ap.add_argument("--approach-dataset", action="store_true",
                    help="approach mode: no boxes. Each frame is labelled with the walker's forward distance to the CORNER where the sidewalk meets "
                         "the cross street (the cross street's kerb line) and a state: none / approaching / near / past. Writes approach.csv")
    ap.add_argument("--near-ft", type=float, default=10.0, help="'within' threshold for approach mode, feet")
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
    ap.add_argument("--photo-assets", default="", help="folder made by tools/fetch_assets.py: use photographic PBR textures (asphalt, concrete, grass, "
                    "siding, brick, roofs, bark) and real overcast HDRI skies instead of procedural noise")
    ap.add_argument("--hdri-exposure-lo", type=float, default=-0.75, help="photo mode: exposure range (stops) for HDRI-lit frames; calibrate against real photos")
    ap.add_argument("--hdri-exposure-hi", type=float, default=-0.05)
    ap.add_argument("--sign-prob", type=float, default=1.0, help="share of junction clips with stop signs at the corners (real corners often have none; a sign on every "
                    "corner is a shortcut for the model). Layout rng is unaffected")
    ap.add_argument("--street-width", type=float, nargs=2, default=(6.0, 13.0), help="cross-street width range, kerb to kerb (m), residential")
    ap.add_argument("--signal-street-width", type=float, nargs=2, default=(8.0, 15.0), help="same for junctions with traffic lights")
    ap.add_argument("--cam-height", type=float, nargs=2, default=(1.2, 1.8), help="phone height range (m), one value per clip")
    ap.add_argument("--pitch-clip-sigma", type=float, default=1.6, help="spread of the walker's habitual phone tilt, one value per clip (deg); --pitch-sigma is added per frame")
    ap.add_argument("--traffic-prob", type=float, default=0.0, help="share of junction clips with cars driving along the cross street")
    ap.add_argument("--close-traffic-prob", type=float, default=0.0, help="share of the --traffic-prob clips where a car passes in the nearest lane, right in front of the walker")
    ap.add_argument("--slant-prob", type=float, default=0.0, help="share of residential-geometry junctions whose cross-street kerb runs diagonally across the walker's path")
    ap.add_argument("--slant", type=float, nargs=2, default=(12.0, 30.0), help="kerb slant range for those (deg)")
    ap.add_argument("--gutter", type=float, nargs=2, default=(0.4, 0.4), help="width range of the concrete gutter between kerb and asphalt (m)")
    ap.add_argument("--landing-prob", type=float, default=0.0, help="share of residential-geometry junctions where the walker's path opens into a wide concrete landing before the kerb: "
                    "joint across the path 2.5-5 m early, side kerbs, set-back tactile tiles, utility paint")
    ap.add_argument("--unmarked-prob", type=float, default=0.0, help="share of residential-geometry junctions without crosswalk paint on the walker's crossing")
    ap.add_argument("--min-ground", type=float, default=0.0, help="render a frame again with more exposure if the lower half of the picture is darker than this (mean 0-255)")
    ap.add_argument("--roll-sigma", type=float, default=0.8, help="frame-to-frame sideways tilt of the phone (deg)")
    ap.add_argument("--signal-prob", type=float, default=0.0, help="share of residential-geometry junctions with traffic lights (mast arms, pedestrian heads) instead of stop signs")
    ap.add_argument("--lighting", default="overcast:1", help="photo mode: weights, e.g. overcast:.35,sunny:.25,lowsun:.12,dusk:.12,night:.16")
    ap.add_argument("--wet-prob", type=float, default=0.0, help="photo mode: share of overcast / dusk / night clips with wet asphalt")
    ap.add_argument("--tactile-prob", type=float, default=0.6, help="share of ramped residential junctions with ADA truncated-dome tiles (red / yellow / dark grey)")
    ap.add_argument("--cam-override", default="", help="debug: 'x,dy,z,pitch_deg,yaw_deg' -> camera at world x, dy metres before the cross-street kerb, height z (inspect geometry)")
    ap.add_argument("--patch-prob", type=float, default=0.6, help="photo mode: share of clips whose road has rectangular darker repair patches")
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


def load_ground(path):
    """mean brightness (0-255) of the lower half of a saved picture"""
    im = bpy.data.images.load(path, check_existing=False); w, h = im.size; px = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(px); bpy.data.images.remove(im)
    return float(px.reshape(h, w, 4)[:h // 2, :, :3].mean() * 255)     # Blender rows start at the bottom


def phone_look(path, rng, glare_prob=0.4, jpeg=True):
    dark = REAL.get("light") in ("dusk", "night")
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
    sig = rng.uniform(0.004, 0.012) * (1.8 if dark else 1.0)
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


IMGCACHE = {}
HDRI_MEAN = {}      # mean sky luminance per HDRI, to equalise brightness across skies


def load_img(path, noncolor=False):
    im = IMGCACHE.get(path)
    if im is None:
        im = bpy.data.images.load(path); im.use_fake_user = True       # fake user: survives the per-clip orphan purge
        im.colorspace_settings.name = "Non-Color" if noncolor else "sRGB"
        IMGCACHE[path] = im
    return im


# colour grading per texture role (Poly Haven diffuse maps are warm/brown): saturation, value, tint. Matched to the real-street video.
ROLE_STYLE = {"asphalt": (0.30, 1.25, (1, 1, 1)), "concrete": (0.50, 0.95, (1.0, 0.96, 0.88)), "grass": (1.35, 0.8, (1, 1, 1)),
              "brick": (0.85, 0.9, (1, 1, 1)), "siding": (0.9, 1.0, (1, 1, 1)), "roof": (0.35, 0.8, (1, 1, 1)),
              "bark": (0.4, 0.7, (1, 1, 1)), "tactile": (0.9, 1.0, (1, 1, 1))}


class Mats:
    def __init__(self, rng, arng=None):
        self.rng, self.cache = rng, {}
        self.arng = arng if arng is not None else np.random.default_rng(0)     # asset choices: separate stream, layout rng untouched
        self.pick = {}

    def has_photo(self):
        return bool(REAL.get("assets"))

    def photo(self, role, tile, tag="", tint=None, joints=0.0, rough_mul=1.0, bump=0.3, patches=0.0, aid=None, hue=None, sat=None, val=None, island=False):
        """Photographic PBR material (Poly Haven, CC0): box-projected in object space so every face of a slab/curb/wall is textured, two
        rotated samples at different scales blended by noise (hides the repeat), low-frequency dirt, optional expansion joints / repair patches."""
        ids = REAL["assets"]["manifest"]["textures"][role]
        if aid is None:
            aid = self.pick.setdefault(role + tag, ids[int(self.arng.integers(len(ids)))])
        key = f"ph_{role}{tag}_{aid}_{tile}_{joints}_{patches}_{tint}_{hue}_{sat}_{val}_{island}"
        if key in self.cache:
            return self.cache[key]
        root = REAL["assets"]["dir"]
        m = bpy.data.materials.new(key); m.use_nodes = True
        nt, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
        tc = nt.nodes.new("ShaderNodeTexCoord")

        def img(kind, scale, rot, off):
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (1 / scale,) * 3
            mp.inputs["Rotation"].default_value = (0, 0, rot); mp.inputs["Location"].default_value = off
            nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
            t = nt.nodes.new("ShaderNodeTexImage")
            t.image = load_img(f"{root}/tex/{role}/{aid}/{kind}.jpg", noncolor=(kind != "diff"))
            t.projection, t.projection_blend, t.interpolation = "BOX", 0.2, "Linear"
            nt.links.new(mp.outputs[0], t.inputs["Vector"])
            return t
        ar = self.arng
        rot, off = float(ar.uniform(0.3, 1.2)), tuple(float(v) for v in ar.uniform(0, 5, 3))
        d1, d2 = img("diff", tile, 0.0, (0, 0, 0)), img("diff", tile * 1.37, rot, off)
        r1, r2 = img("rough", tile, 0.0, (0, 0, 0)), img("rough", tile * 1.37, rot, off)
        nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 0.6 / tile * 4; nz.inputs["Detail"].default_value = 2
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.4, 0.6
        nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])

        def mix(a_, b_, blend="MIX", fac=None, dtype="RGBA"):
            x = nt.nodes.new("ShaderNodeMix"); x.data_type = dtype; x.blend_type = blend
            if fac is None:
                x.inputs[0].default_value = 1.0
            elif isinstance(fac, (int, float)):
                x.inputs[0].default_value = fac
            else:
                nt.links.new(fac, x.inputs[0])
            ia, ib = (6, 7) if dtype == "RGBA" else (2, 3)
            for slot, src in ((ia, a_), (ib, b_)):
                if isinstance(src, (tuple, list)):
                    x.inputs[slot].default_value = src
                else:
                    nt.links.new(src, x.inputs[slot])
            return x.outputs[2] if dtype == "RGBA" else x.outputs[0]
        col = mix(d1.outputs["Color"], d2.outputs["Color"], fac=mr.outputs["Result"])
        rgh = mix(r1.outputs["Color"], r2.outputs["Color"], fac=mr.outputs["Result"])
        dirt = nt.nodes.new("ShaderNodeTexNoise"); dirt.inputs["Scale"].default_value = 0.9; dirt.inputs["Detail"].default_value = 5
        nt.links.new(tc.outputs["Object"], dirt.inputs["Vector"])
        dm = nt.nodes.new("ShaderNodeMapRange"); dm.inputs["To Min"].default_value, dm.inputs["To Max"].default_value = 0.78, 1.12
        nt.links.new(dirt.outputs["Fac"], dm.inputs["Value"])
        sc = nt.nodes.new("ShaderNodeVectorMath"); sc.operation = "SCALE"
        nt.links.new(col, sc.inputs[0]); nt.links.new(dm.outputs["Result"], sc.inputs["Scale"])
        col = sc.outputs[0]
        rsat, rval, rtint = ROLE_STYLE[role]
        sat, val = (rsat if sat is None else sat), (rval if val is None else val)
        if hue is None:                                   # olive/brown Poly Haven grass -> lawn green (hue 0.5 = unchanged)
            hue = 0.62 if role == "grass" else 0.5
        hs = nt.nodes.new("ShaderNodeHueSaturation")
        hs.inputs["Hue"].default_value = hue
        hs.inputs["Saturation"].default_value, hs.inputs["Value"].default_value = sat, val
        nt.links.new(col, hs.inputs["Color"]); col = hs.outputs["Color"]
        tint = tuple(a_ * b_ for a_, b_ in zip(rtint, tint)) if tint is not None else (rtint if rtint != (1, 1, 1) else None)
        if tint is not None:
            col = mix(col, tuple(tint) + (1,), "MULTIPLY")
        if joints:
            br = nt.nodes.new("ShaderNodeTexBrick"); br.offset = 0.0
            br.inputs["Scale"].default_value = 1.0 / joints
            br.inputs["Brick Width"].default_value, br.inputs["Row Height"].default_value = 1.0, 1.0
            br.inputs["Mortar Size"].default_value, br.inputs["Mortar Smooth"].default_value = 0.008, 0.4
            br.inputs["Color1"].default_value = br.inputs["Color2"].default_value = (1, 1, 1, 1)
            br.inputs["Mortar"].default_value = (0.22, 0.22, 0.22, 1)
            nt.links.new(tc.outputs["Object"], br.inputs["Vector"])
            col = mix(col, br.outputs["Color"], "MULTIPLY")
        if island:                                        # every sidewalk panel (mesh island) gets its own tone
            ge = nt.nodes.new("ShaderNodeNewGeometry"); im_ = nt.nodes.new("ShaderNodeMapRange")
            im_.inputs["To Min"].default_value, im_.inputs["To Max"].default_value = 0.78, 1.12
            nt.links.new(ge.outputs["Random Per Island"], im_.inputs["Value"])
            sv = nt.nodes.new("ShaderNodeVectorMath"); sv.operation = "SCALE"
            nt.links.new(col, sv.inputs[0]); nt.links.new(im_.outputs["Result"], sv.inputs["Scale"]); col = sv.outputs[0]
        if patches:                                       # axis-aligned rectangles: 1-D noise in x AND in y, thresholded, ANDed
            sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["Object"], sep.inputs[0])
            masks = []
            for ax, w in (("X", float(ar.uniform(0, 50))), ("Y", float(ar.uniform(0, 50)))):
                n1 = nt.nodes.new("ShaderNodeTexNoise"); n1.noise_dimensions = "1D"
                n1.inputs["Scale"].default_value = float(ar.uniform(0.18, 0.3)); n1.inputs["Detail"].default_value = 0.0
                ad = nt.nodes.new("ShaderNodeMath"); ad.operation = "ADD"; ad.inputs[1].default_value = w
                nt.links.new(sep.outputs[ax], ad.inputs[0]); nt.links.new(ad.outputs[0], n1.inputs["W"])
                mk_ = nt.nodes.new("ShaderNodeMapRange"); mk_.inputs["From Min"].default_value = 0.53 - 0.03 * patches
                mk_.inputs["From Max"].default_value = mk_.inputs["From Min"].default_value + 0.012
                nt.links.new(n1.outputs["Fac"], mk_.inputs["Value"]); masks.append(mk_.outputs["Result"])
            pm = nt.nodes.new("ShaderNodeMath"); pm.operation = "MULTIPLY"
            nt.links.new(masks[0], pm.inputs[0]); nt.links.new(masks[1], pm.inputs[1])
            col = mix(col, (0.45, 0.45, 0.47, 1), "MULTIPLY", fac=pm.outputs[0])
            rgh = mix(rgh, (0.8, 0.8, 0.8, 1), fac=pm.outputs[0])
        nt.links.new(col, b.inputs["Base Color"])
        if rough_mul != 1.0:
            rm = nt.nodes.new("ShaderNodeMath"); rm.operation = "MULTIPLY"; rm.use_clamp = True; rm.inputs[1].default_value = rough_mul
            nt.links.new(rgh, rm.inputs[0]); rgh = rm.outputs[0]
        nt.links.new(rgh, b.inputs["Roughness"])
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump; bp.inputs["Distance"].default_value = 0.01
        nt.links.new(rgh, bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        self.cache[key] = m
        return m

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
        if self.has_photo():
            self.cache[name] = self.photo("concrete", 2.0, "walk", joints=slab, rough_mul=1.0, bump=0.35)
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

    def worn_paint(self, name, color):
        """road paint worn through to the asphalt: noise-driven alpha"""
        if name in self.cache:
            return self.cache[name]
        m = bpy.data.materials.new(name); m.use_nodes = True
        nt, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = color; b.inputs["Roughness"].default_value = 0.85
        tc = nt.nodes.new("ShaderNodeTexCoord"); out = []
        for sc_, lo, hi in ((55.0, 0.24, 0.50), (1.6, 0.22, 0.50)):      # chips; large worn areas
            n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = sc_; n.inputs["Detail"].default_value = 9
            n.inputs["Roughness"].default_value = 0.7
            nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
            r = nt.nodes.new("ShaderNodeMapRange"); w = float(self.arng.uniform(-0.06, 0.05))
            r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = lo + w, hi + w
            r.inputs["To Min"].default_value = 0.0 if sc_ > 5 else 0.55
            nt.links.new(n.outputs["Fac"], r.inputs["Value"]); out.append(r.outputs["Result"])
        mu = nt.nodes.new("ShaderNodeMath"); mu.operation = "MULTIPLY"
        nt.links.new(out[0], mu.inputs[0]); nt.links.new(out[1], mu.inputs[1]); nt.links.new(mu.outputs[0], b.inputs["Alpha"])
        self.cache[name] = m
        return m

    def asphalt(self):
        if self.has_photo() and REAL.get("wet"):
            return self.photo("asphalt", 3.0, "road", patches=REAL.get("patches", 0.0), bump=0.25, rough_mul=0.42, val=0.7)
        if self.has_photo():
            t = self.pick.setdefault("asphalt_warm", float(self.arng.uniform(0.0, 1.0)))
            return self.photo("asphalt", 3.0, "road", patches=REAL.get("patches", 0.0), bump=0.5, tint=(1.0, 1.0 - 0.07 * t, 1.0 - 0.17 * t))
        if REAL.get("worn"):
            return self.worn_asphalt()
        return self.principled("asphalt", rgb(0x2b2b2d) if self.rng.random() < .5 else rgb(0x3a3a3c), 0.9, noise=0.9, bump=0.6, scale=250)

    def ph(self, fallback, role=None, tile=2.0, **kw):
        """photographic material when --photo-assets is on, else the already-built procedural `fallback`"""
        return self.photo(role, tile, **kw) if (role and self.has_photo()) else fallback

    def emissive_icon(self, name, img, strength):
        m = bpy.data.materials.new(name); m.use_nodes = True
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = strength * REAL.get("emit", 1.0)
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
        em.inputs["Color"].default_value = color; em.inputs["Strength"].default_value = strength * REAL.get("emit", 1.0)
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
            mat = M.emissive_flat(f"lamp_on_{name}", rgb(LAMP_ON[name]), 2.2)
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
    if M.has_photo():
        return SC.add_houses(col, M, rng, parent, edge, side, s0, s1, curb, lot, slab, gaps, REAL.get("shops", 0.0), REAL.get("windows", 0.0), REAL["drives"])
    conc = M.concrete_slabs("sidewalk", 1.5)
    shingle = M.principled("shingle", rgb(rng.choice([0x3b3b3d, 0x4a4540, 0x2c3036, 0x5a3d33])), 0.9, noise=0.8, bump=0.8, scale=220)
    shingle = M.ph(shingle, "roof", 2.0, tag="roof", tint=(0.55, 0.55, 0.57), bump=0.6)
    dark_drive = M.has_photo() and M.arng.random() < 0.4   # fresh black asphalt driveways are common in the real streets
    drive_m = M.photo("asphalt", 2.5, "drive", tint=(0.4, 0.4, 0.42), bump=0.4) if dark_drive else conc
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
            if M.has_photo():
                wm = M.photo("brick", 1.6, f"hb{n}_{y:.0f}", bump=0.6)
        else:
            hw_ = rng.choice(HOUSE_WALLS)
            wm = M.principled(f"hwall{n}_{y:.0f}", rgb(hw_), 0.85, noise=0.3, bump=0.25, scale=120)
            if M.has_photo():
                wc = [(((hw_ >> sh) & 255) / 255) * 0.55 + 0.45 for sh in (16, 8, 0)]      # pastel tint toward white, for the smooth render-style walls
                wm = M.photo("siding", 2.0, f"hs{n}_{y:.0f}", tint=tuple(wc), bump=0.5)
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
                slab(col, "drive", drive_m, min(a_, b_), max(a_, b_), gy - dwid / 2, gy + dwid / 2, -0.1, 0.158, parent=parent)
                if parent is None:
                    REAL.setdefault("drives", []).append((min(a_, b_), max(a_, b_), gy - dwid / 2, gy + dwid / 2))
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


def np_mesh(name, V, F, mat, col, smooth=False):
    """mesh object from vertex / face lists already in world coordinates"""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F]); me.update()
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me); col.objects.link(o)
    return o


class Corner:
    """One residential street corner in local coordinates: u = distance from the main-road kerb face, v = distance from the cross-street
    kerb face. ONE height function z(u, v) drives kerb, ramp, sidewalk and grass, so they always meet; the grass mesh has the sidewalks cut
    out, so it can never cover a ramp. Kerb radius R < parkway width: both ramps sit on the straight kerb and the corner label (v = 0) is exact."""
    KW, TOP, LOW, RL, FL = 0.16, 0.15, 0.012, 1.5, 0.55      # kerb width, kerb top, dropped-kerb lip, ramp length, side flare width

    def __init__(self, pw, U, Vmax, ramp, P, slant=0.0, gutter=0.4, landing=None):
        self.land = landing if ramp else None                 # see make_landing; only where the path along v meets the cross street
        self.pw, self.U, self.Vmax, self.ramp, self.P, self.R, self.P0, self.gut = pw, U, Vmax, ramp, P, pw - 0.15, P, gutter
        self.uk = np.linspace(0.0, U + 1.1, 600); self.gk = np.zeros(600)
        if slant:                                             # diagonal kerb: everything between kerb and cross sidewalk shifts together by g(u)
            t = np.interp(self.uk, [0, pw - 1.2, pw - 0.1, U, U + 1.1], [0, 0, 1, 1, 0]) * math.tan(math.radians(slant)); du = self.uk[1]
            self.gk = np.append(np.cumsum(((t[1:] + t[:-1]) / 2 * du)[::-1])[::-1], 0.0)
            self.P = lambda u, v: P(u, v + self.g(u) * np.clip((pw - v) / (pw - self.KW - self.RL - 0.09), 0, 1))

    def g(self, u):                                           # how far the kerb reaches back towards the walker at u (0 = straight kerb)
        return np.interp(u, self.uk, self.gk)

    def _s(self, w):                                          # 0 on the ramp, 1 beyond the flare (w = coordinate across the ramp)
        t = np.clip(np.maximum(self.pw - w, w - self.U) / self.FL, 0, 1)
        return t * t * (3 - 2 * t)

    def outside(self, u, v):                                  # metres sideways from the landing (< 0 on it), 9 beyond its depth
        t = np.clip((v - self.KW) / (self.pw - self.KW), 0, 1); L = self.land
        return np.where(np.asarray(v) < self.pw, np.maximum(self.pw - L["left"] * t - u, u - self.U - L["right"] * t), 9.0)

    def z(self, u, v):
        u, v = np.asarray(u, float), np.asarray(v, float)
        if not self.ramp:
            return np.full(np.broadcast(u, v).shape, self.TOP)
        r = lambda d: self.LOW + (self.TOP - self.LOW) * np.clip((d - self.KW) / self.RL, 0, 1)
        f = lambda across, d: r(d) + (self.TOP - r(d)) * self._s(across)
        if self.land:                                         # the landing slopes over its whole width; its side kerbs hold the lawn up
            t = np.clip(self.outside(u, v) / 0.1, 0, 1); return np.minimum(r(v) + (self.TOP - r(v)) * t, f(v, u))
        return np.minimum(f(u, v), f(v, u))

    def inside(self, u, v, m=0.0):                            # on the block side of the (rounded) kerb, with margin m
        R = self.R
        arc = (u < R) & (v < R)
        return np.where(arc, np.hypot(R - u, R - v) < R - m, (u > m) & (v > m))

    def on_walk(self, u, v, m=0.0):
        return ((u > self.pw - m) & (u < self.U + m)) | ((v > self.pw - m) & (v < self.U + m))

    def mesh(self, name, V, F, mat, col, smooth=False):       # V rows = (u, v, z)
        return np_mesh(name, [(*self.P(q[0], q[1]), q[2]) for q in V], F, mat, col, smooth)

    def grid(self, us, vs, keep, name, mat, col):
        R, r_in = self.R, self.R - self.KW + 0.02
        UU, VV = np.meshgrid(us, vs, indexing="ij")
        d = np.hypot(R - UU, R - VV); out = (UU < R) & (VV < R) & (d > r_in)
        k = np.where(out, r_in / np.maximum(d, 1e-6), 1.0)    # pull vertices beyond the arc back under the kerb top
        U2, V2 = np.where(out, R - (R - UU) * k, UU), np.where(out, R - (R - VV) * k, VV)
        Z = self.z(U2, V2)
        nu, nv = len(us), len(vs); F = []
        for i in range(nu - 1):
            for j in range(nv - 1):
                if out[i, j] and out[i + 1, j] and out[i, j + 1] and out[i + 1, j + 1]:
                    continue
                if keep((us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2):
                    F.append((i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1))
        if F:
            self.mesh(name, np.stack([U2.ravel(), V2.ravel(), Z.ravel()], 1), F, mat, col)

    def lines(self, end):
        fine = np.arange(self.KW - 0.02, self.U + 1.0, 0.12)
        must = [self.pw, self.U, self.pw - self.FL, self.U + self.FL, self.KW + self.RL] + ([self.pw - 0.15, self.U + 0.15] if self.land else [])
        fine = [f for f in fine if min(abs(f - m) for m in must) > 0.04]
        return np.array(sorted(fine + must + list(np.linspace(self.U + 1.5, end, 8))))

    def build(self, col, M, grass, walk, ramp_m, kerb, asp, tact, flare):
        pw, U, R, KW, RL = self.pw, self.U, self.R, self.KW, self.RL
        us, vs = self.lines(60.0), self.lines(self.Vmax)
        wing = lambda u, v: flare and self.ramp and ((v < KW + RL and pw - self.FL < u < U + self.FL) or (u < KW + RL and pw - self.FL < v < U + self.FL))
        walk_at = lambda u, v: pw < u < U or pw < v < U or (self.land and self.outside(u, v) < 0.07)
        if self.land:
            flare = False
        self.grid(us, vs, lambda u, v: not walk_at(u, v) and not wing(u, v), "lawn", grass, col)
        if flare and self.ramp:
            self.grid(us, vs, lambda u, v: wing(u, v) and not walk_at(u, v), "flare", ramp_m, col)
        # sidewalk panels: separate slabs with real joints (each a mesh island); first one on each side is the ramp
        g, start = 0.007, KW + (RL if self.ramp else 0.0)
        PV, PF, base = [], [], []
        def panel(u0, u1, v0, v1):
            n = len(PV); u0, u1, v0, v1 = u0 + g, u1 - g, v0 + g, v1 - g
            z1 = self.TOP + float(M.arng.normal(0, 0.002))
            for zz in (z1, 0.05):
                PV.extend([(u0, v0, zz), (u1, v0, zz), (u1, v1, zz), (u0, v1, zz)])
            PF.append((n, n + 1, n + 2, n + 3)); PF.extend((n + i, n + (i + 1) % 4, n + 4 + (i + 1) % 4, n + 4 + i) for i in range(4))
        def cuts(a_, b_, L):
            k = max(1, int(round((b_ - a_) / L))); return np.linspace(a_, b_, k + 1)
        L = float(M.arng.uniform(1.3, 1.7))
        rows = [c for c in (cuts(start, pw, L) if pw - start > 0.25 else [start, pw])]
        for q0, q1 in zip(rows[:-1], rows[1:]):
            if not self.land:
                panel(pw, U, q0, q1)
            panel(q0, q1, pw, U)
        panel(pw, U, pw, U)
        for end, along_v in ((self.Vmax, True), (60.0, False)):
            c = cuts(U, end, L)
            for q0, q1 in zip(c[:-1], c[1:]):
                panel(pw, U, q0, q1) if along_v else panel(q0, q1, pw, U)
        self.mesh("walk", PV, PF, walk, col)
        dark = M.principled("joint", rgb(0x3a352d), 0.95)      # soil at the bottom of the joints
        for q in ((pw, U, pw if self.land else start, self.Vmax), (start, pw, pw, U), (U, 60.0, pw, U)):
            self.mesh("walk_bed", [(q[0], q[2], .138), (q[1], q[2], .138), (q[1], q[3], .138), (q[0], q[3], .138)], [(0, 1, 2, 3)], dark, col)
        if self.ramp:
            if self.land:
                self.build_landing(col, M, walk, ramp_m, kerb, dark, tact)
            for swap in (True,) if self.land else (False, True):
                sw_ = (lambda a_, d_: (d_, a_)) if swap else (lambda a_, d_: (a_, d_))
                ds = [KW - 0.005, KW + RL]
                V = [(*sw_(a_, d_), float(self.z(*sw_(a_, d_)))) for a_, d_ in ((pw, ds[0]), (U, ds[0]), (U, ds[1]), (pw, ds[1]))]
                self.mesh("ramp", V, [(0, 1, 2, 3)], ramp_m, col)
                if tact is not None:
                    self.tactile(sw_, tact, col)
        # kerb + gutter pan: one profile swept round the corner; the top drops to the road at each ramp
        fine = lambda e: [q for q in self.lines(e) if q > R] + [e]
        path = [(0.0, q, 1.0, 0.0) for q in sorted(set(fine(self.Vmax)), reverse=True)]                 # (u, v, inward normal)
        path += [(R - R * math.cos(t), R - R * math.sin(t), math.cos(t), math.sin(t)) for t in np.linspace(0, math.pi / 2, 25)]
        path += [(q, 0.0, 0.0, 1.0) for q in sorted(set(fine(60.0)))]
        V, F, m = [], [], 8
        for u, v, nu_, nv_ in path:
            h = self.TOP if not self.ramp else self.LOW + (self.TOP - self.LOW) * float((np.clip(self.outside(u, self.KW) / 0.15, 0, 1) if self.land else self._s(u)) if v < 1e-6 else self._s(v) if u < 1e-6 else min(self._s(u), self._s(v)))
            k = max(h - 0.012, 0.004)
            for d, zz in ((-self.gut, -0.03), (-self.gut, 0.010), (-0.02, 0.007), (0.0, min(0.02, k)), (0.012, k), (0.035, h), (KW, h), (KW, -0.05)):
                V.append((u + nu_ * d, v + nv_ * d, zz))
        for i in range(len(path) - 1):
            F.extend((i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1) for j in range(m - 1))
        self.mesh("kerb", V, F, kerb, col)
        # asphalt between the straight road edges and the rounded kerb
        flat = lambda u0, u1, v1: np_mesh("corner_asphalt", [(*self.P0(u, v), 0) for u, v in ((u0, -0.02), (u1, -0.02), (u1, v1), (u0, v1))], [(0, 1, 2, 3)], asp, col)
        flat(-0.02, R, R)
        if self.gk[0] > 0:
            flat(R, U + 1.2, float(self.gk[0]) + 0.1)

    def build_landing(self, col, M, walk, ramp_m, kerb, dark, tact):
        """wide concrete landing between the cross sidewalk and the kerb, like many signalised US corners"""
        L, pw, U, KW = self.land, self.pw, self.U, self.KW; r = np.random.default_rng(L["seed"])
        t = lambda v: np.clip((v - KW) / (pw - KW), 0, 1)
        lo, hi = lambda v: pw - L["left"] * t(v), lambda v: U + L["right"] * t(v)
        top = lambda v: self.LOW + (self.TOP - self.LOW) * np.clip((v - KW) / self.RL, 0, 1)
        vs = np.array(sorted({KW - 0.005, KW + self.RL, pw - 0.006, *np.arange(KW + 0.2, pw - 0.1, 0.2)}))
        def strip(name, a, b, dz, mat, vv=vs, n=1):           # sheet between the lines u = a(v) and u = b(v), dz above the slope
            V = [(a(v) + (b(v) - a(v)) * k / n, v, float(top(v)) + dz) for v in vv for k in range(n + 1)]; m = n + 1
            self.mesh(name, V, [(i * m + k, i * m + k + 1, (i + 1) * m + k + 1, (i + 1) * m + k) for i in range(len(vv) - 1) for k in range(n)], mat, col)
        strip("landing", lo, hi, 0.0, ramp_m if L["new"] else walk, n=12)
        joint = lambda v, w: strip("joint_x", lo, hi, 0.003, dark, np.array([v - w / 2, v + w / 2]), 12)
        joint(pw - 0.012, L["joint"])                         # the joint that looks like a kerb from far away
        for f in L["cross"]:
            joint(KW + f * (pw - KW), 0.009)
        if L["mid"]:
            strip("joint_l", lambda v: lo(v) + L["mid"] * (hi(v) - lo(v)) - 0.005, lambda v: lo(v) + L["mid"] * (hi(v) - lo(v)) + 0.005, 0.003, dark)
        for sg, edge, (h0, part) in ((-1, lo, L["kerbs"][0]), (1, hi, L["kerbs"][1])):      # side kerbs, or a flush concrete edge where h is ~0
            V = []
            for v in vs:
                h = 0.004 + (h0 - 0.004) * float(np.clip((KW + part * (pw - KW) - v) / 0.15, 0, 1))          # a short return kerb ends part of the way back
                sec = [(0.0, None), (0.0, h - 0.012), (0.012, h), (0.15, h), (0.162, h - 0.02), (0.162, -0.06)]
                for d, zz in sec:
                    V.append((edge(v) + sg * d, v, float(top(v)) - 0.03 if zz is None else self.TOP + zz * min(1.0, 0.25 + (v - KW) / 0.5)))
            m = len(sec); self.mesh("side_kerb", V, [(i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j) for i in range(len(vs) - 1) for j in range(m - 1)]
                                        + [tuple(range(m)), tuple(range((len(vs) - 1) * m, len(vs) * m))], kerb, col)          # with closed ends
        if tact is not None:
            self.tactile(lambda a_, d_: (a_, d_ + L["tile_back"]), tact, col, L["tile_back"])
        for c_, pts in L["paint"]:                            # utility markings: loose spray-paint lines
            q = np.array(pts); d = np.gradient(q, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6); w = 0.022 + 0.008 * np.sin(np.arange(len(q)) * 1.7)
            V = []
            for (u, v), (du, dv), w_ in zip(q, d, w):
                V += [(u - dv * w_, v + du * w_, float(self.z(u - dv * w_, v + du * w_)) + 0.0045), (u + dv * w_, v - du * w_, float(self.z(u + dv * w_, v - du * w_)) + 0.0045)]
            self.mesh("spray", V, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(q) - 1)], M.principled(f"spray{c_:x}", rgb(c_), 0.9, noise=0.6, bump=0.1, scale=60), col)

    def tactile(self, sw_, mat, col, back=0.0):
        """ADA detectable warning tile: 0.6 m deep, full ramp width, at the road edge, real truncated domes on a 60 mm grid"""
        a0, a1, d0, d1 = self.pw + 0.04, self.U - 0.04, self.KW + 0.03, self.KW + 0.64
        hz = lambda d: self.LOW + (self.TOP - self.LOW) * min((d + back - self.KW) / self.RL, 1.0)
        V = [(*sw_(a_, d_), hz(d_) + 0.005) for a_, d_ in ((a0, d0), (a1, d0), (a1, d1), (a0, d1))]; F = [(0, 1, 2, 3)]
        for a_ in np.arange(a0 + 0.035, a1 - 0.02, 0.06):
            for d_ in np.arange(d0 + 0.035, d1 - 0.02, 0.06):
                n = len(V)
                for r_, dz in ((0.0125, 0.005), (0.007, 0.0105)):
                    for q in range(8):
                        c, s_ = r_ * math.cos(q * math.pi / 4), r_ * math.sin(q * math.pi / 4)
                        V.append((*sw_(a_ + c, d_ + s_), hz(d_ + s_) + dz))
                F.extend((n + q, n + (q + 1) % 8, n + 8 + (q + 1) % 8, n + 8 + q) for q in range(8)); F.append(tuple(range(n + 8, n + 16)))
        self.mesh("tactile", V, F, mat, col)

    def blades(self, col, rng, mat, umax, vmin, vmax, density, flare, drives):
        """actual grass blades near the walker's path (off the sidewalk, ramps and driveways)"""
        n = int(umax * (vmax - vmin) * density)
        u, v = rng.uniform(0, umax, n), rng.uniform(vmin, vmax, n)
        ok = self.inside(u, v, self.KW + 0.01) & ~self.on_walk(u, v, 0.012)
        if self.land:
            ok &= self.outside(u, v) > 0.18
        if flare and self.ramp:
            for a_, d_ in ((u, v), (v, u)):
                ok &= ~((d_ < self.KW + self.RL) & (a_ > self.pw - self.FL) & (a_ < self.U + self.FL))
        ok &= rng.random(n) < np.clip((umax - u) / (0.6 * umax), 0, 1) * np.clip((vmax - v) / 8.0, 0, 1)
        X, Y = self.P(u, v)
        for x0, x1, y0_, y1_ in drives:
            ok &= ~((X > x0) & (X < x1) & (Y > y0_) & (Y < y1_))
        u, v, X, Y = u[ok], v[ok], X[ok], Y[ok]; n = len(u)
        Z, th, h = self.z(u, v), rng.uniform(0, 2 * math.pi, n), rng.uniform(0.025, 0.06, n)
        w, lean, la = rng.uniform(0.003, 0.006, n), rng.uniform(0, 0.035, n), rng.uniform(0, 2 * math.pi, n)
        V = np.empty((n, 3, 3))
        V[:, 0] = np.stack([X - w * np.cos(th), Y - w * np.sin(th), Z - 0.004], 1); V[:, 1] = np.stack([X + w * np.cos(th), Y + w * np.sin(th), Z - 0.004], 1)
        V[:, 2] = np.stack([X + lean * np.cos(la), Y + lean * np.sin(la), Z + h], 1)
        tri_mesh("blades", V, mat, col, up=True)


def make_landing(r, pw, U):
    """random shape of a corner landing (see --landing-prob); its depth is the parkway width pw"""
    left, right = r.uniform(0.0, 0.7), r.uniform(0.3, 2.2) * min(pw / 4, 1.0); hk = lambda: (r.uniform(0.04, 0.13) if r.random() < 0.75 else 0.004, r.uniform(0.35, 0.8) if r.random() < 0.5 else 1.1)
    paint = []
    for _ in range(int(r.integers(2, 8)) if r.random() < 0.7 else 0):
        c = int(r.choice([0xd9642f, 0xc23a34, 0xe3e0d6, 0xc9ab2e, 0x3f9a78])); u, v = r.uniform(pw + 0.1, U - 0.1), r.uniform(1.0, pw + 5.0); n = int(r.integers(6, 22))
        a = r.uniform(0, 2 * math.pi) + np.cumsum(r.normal(0, r.choice([0.05, 0.7]), n)); q = np.stack([u + np.cumsum(np.cos(a)) * 0.07, v + np.cumsum(np.sin(a)) * 0.07], 1)
        paint.append((c, np.stack([np.clip(q[:, 0], pw + 0.05, U - 0.05), np.maximum(q[:, 1], 0.3)], 1)))
    if r.random() < 0.35:                                     # a painted line right along the landing's joint
        paint.append((int(r.choice([0xc23a34, 0xc9ab2e, 0xd9642f])), np.stack([np.linspace(pw + 0.05, U - 0.05, 14), pw - 0.06 + r.normal(0, 0.008, 14)], 1)))
    return dict(left=left, right=right, kerbs=(hk(), hk()), joint=r.uniform(0.008, 0.022), cross=[r.uniform(0.4, 0.75)] if r.random() < 0.4 else [], mid=r.uniform(0.35, 0.65) if r.random() < 0.6 else 0.0,
                new=bool(r.random() < 0.5), tile_back=r.uniform(0.0, 0.35), paint=paint, seed=int(r.integers(1 << 30)))


def tri_mesh(name, V, mat, col, up=False):
    """fast mesh from an (n, 3, 3) array of separate triangles"""
    n = len(V); me = bpy.data.meshes.new(name)
    me.vertices.add(3 * n); me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(3 * n); me.loops.foreach_set("vertex_index", np.arange(3 * n, dtype=np.int32))
    me.polygons.add(n); me.polygons.foreach_set("loop_start", np.arange(0, 3 * n, 3, dtype=np.int32))
    me.update(calc_edges=True); me.materials.append(mat)
    if up:
        me.polygons.foreach_set("use_smooth", [True] * n)
        me.normals_split_custom_set(np.tile(np.array([[0.0, 0.0, 1.0]], np.float32), (3 * n, 1)))
    col.objects.link(bpy.data.objects.new(name, me))


def blade_material(grass):
    """the lawn material plus translucency: thin blades let light through instead of going black when seen from behind"""
    m = grass.copy(); m.name = "blade"; nt = m.node_tree
    b, out = nt.nodes["Principled BSDF"], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    for l in list(b.inputs["Normal"].links):
        nt.links.remove(l)
    tr, mx = nt.nodes.new("ShaderNodeBsdfTranslucent"), nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(b.inputs["Base Color"].links[0].from_socket, tr.inputs["Color"])
    mx.inputs[0].default_value = 0.5
    nt.links.new(b.outputs[0], mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs["Surface"])
    return m


def leaf_material(M):
    m = bpy.data.materials.new("litter"); m.use_nodes = True
    nt, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
    ge, cr = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeValToRGB")
    e = cr.color_ramp.elements; e[0].color, e[1].color = rgb(0x4a3018), rgb(0xb98a4a)
    e.new(0.5).color = rgb(0x8a5a2c)
    nt.links.new(ge.outputs["Random Per Island"], cr.inputs["Fac"]); nt.links.new(cr.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.8
    return m


def add_litter(col, M, C, lawn_m2, gutter_m, umax, vmin, vmax):
    """fallen leaves: thin on lawn / sidewalk (per m2), drifts along both gutters (per m)"""
    r = M.arng; n_lawn, n_main = int(lawn_m2 * umax * (vmax - vmin)), int(gutter_m * (vmax - vmin)); n_gutter = n_main + (int(gutter_m * umax) if vmin == 0 else 0)
    u, v = r.uniform(0, umax, n_lawn), r.uniform(vmin, vmax, n_lawn)
    ok = C.inside(u, v, 0.02); u, v = u[ok], v[ok]; z = C.z(u, v) + np.where(C.on_walk(u, v), 0.006, 0.04)
    flip = np.arange(n_gutter) < n_main; g = np.where(flip, r.uniform(vmin, vmax, n_gutter), r.uniform(0, umax, n_gutter)); d = -np.abs(r.normal(0, 0.10, n_gutter)) - 0.02
    g = np.maximum(g, C.R)
    u, v, z = np.concatenate([u, np.where(flip, d, g)]), np.concatenate([v, np.where(flip, g, d)]), np.concatenate([z, np.full(n_gutter, 0.016)])
    X, Y = C.P(u, v); n = len(u); th, sz = r.uniform(0, 2 * math.pi, n), r.uniform(0.025, 0.06, n)
    V = np.empty((n, 3, 3))
    for k, (da, q) in enumerate(((0, 1.0), (2.3, 0.7), (4.0, 0.7))):
        V[:, k] = np.stack([X + q * sz * np.cos(th + da), Y + q * sz * np.sin(th + da), z + r.uniform(0, 0.015, n)], 1)
    tri_mesh("litter", V, leaf_material(M), col)


def add_tar_seals(col, M, x0, x1, y0, y1, n):
    """dark crack-sealant ribbons wandering over the asphalt"""
    r = M.arng; V, F = [], []
    for _ in range(n):
        x, y, a_, w = r.uniform(x0, x1), r.uniform(y0, y1), r.uniform(0, 2 * math.pi), r.uniform(0.006, 0.016)
        base = len(V); k = int(r.integers(10, 45))
        for i in range(k):
            ww = w * r.uniform(0.7, 1.3)
            for sg in (-1, 1):
                V.append((min(max(x - sg * ww * math.sin(a_), x0), x1), min(max(y + sg * ww * math.cos(a_), y0), y1), 0.0055))
            if i:
                q = base + 2 * i; F.append((q - 2, q - 1, q + 1, q))
            a_ += r.normal(0, 0.28); x += 0.14 * math.cos(a_); y += 0.14 * math.sin(a_)
    np_mesh("tar", V, F, M.principled("tar", rgb(0x363638), 0.7), col)


def lanes(width):
    """lanes per direction of a street this wide"""
    return max(1, int((width / 2 - 0.2) / 3.3))


class Traffic:
    """cars driving along the cross street: a new random position in every frame, some right in front of the walker"""
    def __init__(self, col, M, yi, cs, n, close=False):
        self.r, self.cars, self.yi, self.cs, self.close = M.arng, [], yi, cs, close
        self.still = [tuple(o.location[:2]) for o in col.objects if o.name.startswith("car") and abs(o.location.y - yi) < cs / 2]
        for _ in range(n):
            old = set(col.objects); add_car(col, M, self.r, 0.0, 0.0); self.cars.append([o for o in col.objects if o not in old and o.parent is None][0])

    def place(self, cx, cy):
        taken = list(self.still); nl = lanes(self.cs); half = self.cs / 2
        for k, o in enumerate(self.cars):
            o.location = (0, 0, -50)                              # out of sight unless a free place is found
            for _ in range(12):
                near = self.r.random() < 0.5; off = (self.r.integers(nl) + 0.5) * half / nl          # right-hand traffic: the near half drives to the right
                x = cx + (self.r.uniform(-5, 7) if k == 0 and self.r.random() < 0.6 else self.r.uniform(-28, 32)); y = self.yi + (off - half if near else half - off)
                if k == 0 and self.close:                     # nearest lane, crossing the view
                    near, x, y = True, cx + self.r.uniform(-4, 6), self.yi - half + 0.5 * half / nl
                if all(abs(x - u) > 5.6 or abs(y - v) > 2.1 for u, v in taken) and (abs(x - cx) > 4.5 or y - cy > 2.6):
                    o.location = (x, y, 0); o.rotation_euler = (0, 0, -math.pi / 2 if near else math.pi / 2); taken.append((x, y)); break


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
    if M.has_photo():          # kerbs: weathered grey concrete; road paint: faded, worn through to the asphalt
        curb_m = M.photo("concrete", 1.5, "curb", tint=(0.8, 0.8, 0.78), bump=0.4)
        wht, yel = M.worn_paint("paint_w_worn", rgb(0xcfcdc2)), M.worn_paint("paint_y_worn", rgb(0xb8942a))
    FOOT = (-0.25, 0.15)          # footway slab z-range (top at 0.15)
    LW, SLW = 0.3, 0.6            # crosswalk line / stop line width (12 in / 24 in)
    if X:
        cs, csw, yi, cw_w = X["cs"], X["csw"], X["yi"], X["cw_w"]
        xcR, xcL, slR, slL = X["xcR"], X["xcL"], X["slR"], X["slL"]
        r0, r1 = yi - cs / 2, yi + cs / 2
        g0, g1 = r0 - csw, r1 + csw
        armR, armL = (60.0, road + 60.0) if H else (sw + 12.0 + 45.0, road + sw2 + 12.0 + 45.0)
        road_gaps, foot_gaps = [(r0, r1)], [(g0, g1)]
        curb_gaps = [(y0, y1)] if H else list(road_gaps)      # residential kerbs are built by Corner
    else:
        road_gaps = foot_gaps = curb_gaps = []
    for a_, b_ in seg(y0, y1, road_gaps):
        slab(col, "road", asp, -road, 0.1, a_, b_, -0.4, 0.0)
    for a_, b_ in seg(y0, y1, curb_gaps):
        slab(col, "curb", curb_m, -0.16, 0.02, a_, b_, -0.005, 0.155)
        slab(col, "curb2", curb_m, -road - 0.02, -road + 0.16, a_, b_, -0.005, 0.155)
    if not H:
        for a_, b_ in seg(y0, y1, foot_gaps):
            slab(col, "sidewalk", conc, 0.0, sw, a_, b_, *FOOT)
            slab(col, "sidewalk2", conc, -road - sw2, -road, a_, b_, *FOOT)
            if p["verge"] > 0.05:
                slab(col, "verge", M.ph(M.principled("grass", rgb(0x3d5a2a), 0.95, noise=0.8, bump=1.0, scale=300), "grass", 1.5, tag="lawn"), sw, sw + p["verge"], a_, b_, -0.28, 0.12)
    if X:
        slab(col, "xroad", asp, -armL, armR, r0, r1, -0.4, 0.0)
        for xa, xb in ((-armL, -road), (0.0, armR)):
            if not H:                                         # footways of the cross street incl. the four corners
                slab(col, "xwalkS", conc, xa, xb, g0, r0, *FOOT)
                slab(col, "xwalkN", conc, xa, xb, r1, g1, *FOOT)
            for ka, kb in ([] if H else [(xa, xb)]):
                slab(col, "xcurbS", curb_m, ka, kb, r0 - 0.02, r0 + 0.16, -0.005, 0.155)
                slab(col, "xcurbN", curb_m, ka, kb, r1 - 0.16, r1 + 0.02, -0.005, 0.155)
        for _ in range(int(M.arng.integers(1, 4)) if (H and M.has_photo()) else 0):
            mk("manhole", cylinder(0.32, 0.006, (M.arng.uniform(-road + 1, -1), yi + M.arng.uniform(-9, 9), 0.0), 32), M.principled("iron", rgb(0x3d3a37), 0.6, 0.5, noise=1.0, bump=0.8, scale=22), col)
        if H and p.get("signal"):                             # signalised: double yellow centre line, white lane dashes on wide roads
            so = H["pw"] + H["swn"] + 3.2
            for lo_, hi_, ax_, end in ((y0, r0 - so, 0, 1), (r1 + so, y1, 0, 0), (-armL, -road - so, 1, 1), (so, armR, 1, 0)):   # end: which end is at the junction
                mid, wid = (-road / 2, road) if ax_ == 0 else (yi, cs)
                L_ = [(mid + d - 0.05, mid + d + 0.05, lo_, hi_, yel) for d in (-0.1, 0.1)]
                if wid > 15:                                  # arterial: several lanes per direction, solid lines near the stop line, dashes further off
                    nl = lanes(wid); s0, s1 = (hi_ - 18, hi_) if end else (lo_, lo_ + 18); d0, d1 = (lo_, s0) if end else (s1, hi_)
                    for d in [sg * k * wid / 2 / nl for k in range(1, nl) for sg in (-1, 1)]:
                        L_ += [(mid + d - 0.06, mid + d + 0.06, s0, s1, wht)] + [(mid + d - 0.06, mid + d + 0.06, t, t + 3.0, wht) for t in np.arange(d0, d1 - 3, 9.0)]
                elif wid > 11:
                    L_ += [(mid + d - 0.05, mid + d + 0.05, t, t + 3.0, wht) for d in (-wid / 4, wid / 4) for t in np.arange(lo_, hi_ - 3, 9.0)]
                for a0, a1, b0, b1, m_ in L_:
                    slab(col, "lane", m_, *((a0, a1, b0, b1) if ax_ == 0 else (b0, b1, a0, a1)), 0, 0.004)
        if not H:                                             # residential streets: no centre line
            for a_, b_ in seg(y0, y1, [(r0 - cw_w - 2.6, r1 + cw_w + 2.6)]):
                for dx in (-0.07, 0.07):
                    slab(col, "cl", yel, -road / 2 + dx - 0.05, -road / 2 + dx + 0.05, a_, b_, 0, 0.004)
            for a_, b_ in seg(-armL, armR, [(slL - 0.9, slR + 0.9)]):
                for dy in (-0.07, 0.07):
                    slab(col, "cl", yel, a_, b_, yi + dy - 0.05, yi + dy + 0.05, 0, 0.004)
        cwo = 0.2                                              # set-back of the main-road crosswalk from the cross-street kerb line
        if H:                                                  # centre it on the cross-street sidewalk so the ramp and the crosswalk meet
            cwo = max(0.2, H["pw"] + H["swn"] / 2 - cw_w / 2)
        # four marked crosswalks: two parallel lines along the walking direction, cw_w apart
        if p.get("ladder"):        # continental crosswalk: bars parallel to the traffic they stop, spaced along the walking direction
            bw, pitch = rng.uniform(0.4, 0.6), rng.uniform(0.9, 1.25)
            for xc in () if H and H.get("unmarked") else (xcR, xcL):   # across the cross street: bars along x
                gx, dg = H.get("reach", 0.0) if H else 0.0, H.get("gutter", 0.4) - 0.4 if H else 0.0      # diagonal kerb: the crossing is longer
                for yb in np.arange(r0 - gx + 0.45 + dg, r1 + gx - 0.3 - dg, pitch):
                    slab(col, "cw", wht, xc - cw_w / 2, xc + cw_w / 2, yb - bw / 2, yb + bw / 2, 0, 0.004)
            for ya, yb_ in ((r0 - cw_w - cwo, r0 - cwo), (r1 + cwo, r1 + cw_w + cwo)):     # across the main road: bars along y
                for xb in np.arange(-road + 0.45, -0.3, pitch):
                    slab(col, "cw", wht, xb - bw / 2, xb + bw / 2, ya, yb_, 0, 0.004)
        else:
            for yb in (r0 - cwo - LW / 2, r0 - cw_w - cwo + LW / 2, r1 + cwo + LW / 2, r1 + cw_w + cwo - LW / 2):
                slab(col, "cw", wht, -road, 0.0, yb - LW / 2, yb + LW / 2, 0, 0.004)
            for xc in () if H and H.get("unmarked") else (xcR, xcL):
                for xb in (xc - cw_w / 2 + LW / 2, xc + cw_w / 2 - LW / 2):
                    slab(col, "cw", wht, xb - LW / 2, xb + LW / 2, r0 - (2 * H.get("reach", 0.0) if H else 0.0), r1 + (2 * H.get("reach", 0.0) if H else 0.0), 0, 0.004)
        # 24 in stop lines, one per approach (right-hand traffic)
        ysn, ysf = r0 - cw_w - cwo - 1.5, r1 + cw_w + cwo + 1.5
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
        grass0 = M.principled("grass", rgb(rng.choice([0x5a6532, 0x6a6c38, 0x50602d]) if p.get("bare") else rng.choice([0x3d5a2a, 0x4a6b2f, 0x56752f])), 0.95, noise=0.8, bump=1.0, scale=300)
        grass = M.ph(grass0, "grass", 1.5, tag="lawn", bump=0.6, **(dict(aid="grass_ground", hue=0.56, sat=0.85, val=0.9) if p.get("bare") else {}))
        rng.random()                               # (kept: the layout stream used to draw the tactile choice here)
        walk = M.photo("concrete", 2.0, "walk", bump=0.35, island=True) if M.has_photo() else conc
        ramp_m = M.photo("concrete", 1.7, "ramp", bump=0.3, val=1.15) if M.has_photo() else conc       # ramps are often newer, lighter concrete
        tact = None
        if M.arng.random() < REAL.get("tactile_prob", 0.6):
            c_ = M.arng.choice([0x7d4a40, 0x8a5145, 0x6e4038, 0xb8963a, 0x4a4a4c], p=[0.3, 0.25, 0.2, 0.15, 0.1])
            tact = M.principled("tactile", rgb(int(c_)), 0.8, noise=0.7, bump=0.1, scale=9)
        flare, corners = bool(M.arng.random() < 0.35), {}
        REAL["corners"] = corners
        for xs in (+1, -1):
            for ys in (+1, -1):
                P = lambda u, v, xs=xs, ys=ys: (u if xs > 0 else -road - u, r1 + v if ys > 0 else r0 - v)
                C = corners[xs, ys] = Corner(pw, U_, (y1 - r1) if ys > 0 else (r0 - y0), bool(p.get("ramp")), P, H.get("slant", 0.0), H.get("gutter", 0.4), H.get("landing"))
                C.build(col, M, grass, walk, ramp_m, curb_m, asp, tact, flare)
        near_v = (8.0, 92.0) if p.get("far") else (0.0, 44.0)      # stretch of sidewalk the camera uses, back from the kerb: same ground detail everywhere
        add_tar_seals(col, M, -road + 0.45, -0.45, max(r0 - near_v[1], y0), r1 + 14, int(M.arng.integers(8, 28) * (near_v[1] + 14 + cs) / 38))
        add_tar_seals(col, M, -14.0, 14.0, r0 + 0.45, r1 - 0.45, int(M.arng.integers(8, 28)))
        lawn = H["lawn"]
        edgeR_h, edgeL_h = U_ + lawn, -road - U_ - lawn
        hgap = [(r0 - U_ - 3.0, r1 + U_ + 3.0)]
        ident = lambda x, y: (x, y)
        add_houses(col, M, rng, ident, None, edgeR_h, +1, y0, y1, 0.0, (pw, swn), hgap)
        add_houses(col, M, rng, ident, None, edgeL_h, -1, y0, y1, -road, (pw, swn), hgap)
        if M.has_photo():                          # near-field detail on the walker's side: grass blades, fallen leaves
            leafy = float(M.arng.uniform(0.3, 1.0)) * (1.0 if p.get("bare") else 0.35)
            blade_m = blade_material(grass)
            for ys, um, v0_, vm, dens in ((-1, 13.0, *near_v, 1500), (+1, 13.0, 0.0, 13.0, 1000)):
                corners[1, ys].blades(col, M.arng, blade_m, um, v0_, vm, dens, flare, REAL.get("drives", []))
                add_litter(col, M, corners[1, ys], 16.0 * leafy, 80.0 * leafy, um, v0_, vm)
        rootc = bpy.data.objects.new("xroot", None); col.objects.link(rootc)
        rootc.location, rootc.rotation_euler = (0, yi, 0), (0, 0, -math.pi / 2)
        tfc = lambda x, y: (y, yi - x)             # cross-street frame -> world
        for side in (+1, -1):
            e = side * (cs / 2 + U_ + lawn)
            add_houses(col, M, rng, tfc, rootc, e, side, edgeR_h + 14.0, armR - 4.0, side * cs / 2, (pw, swn))
            add_houses(col, M, rng, tfc, rootc, e, side, -armL + 4.0, edgeL_h - 14.0, side * cs / 2, (pw, swn))
        tree_line = M.principled("endleaf", rgb(0x2f5a28), 0.9, noise=1.0, bump=1.0, scale=40)
        if M.has_photo():      # mottled dark foliage / bare-branch backdrop instead of a flat green wall
            tree_line = M.photo("grass", 1.2, "tl", aid="leafy_grass", hue=0.58 if not p.get("bare") else 0.5, sat=0.9, val=0.28 if not p.get("bare") else 0.4, bump=1.0)
        if M.has_photo():
            r = M.arng; tone = REAL["tone"]
            slab(col, "ground", grass, -500, 500, -300, 700, -0.6, -0.42)
            back, xb = cs / 2 + U_ + lawn, (edgeR_h, -edgeL_h - road)           # house bands start here (cross street, main street)
            for sg in (1, -1):                                                  # front lawns along the walker's street
                y = y0 + r.uniform(0, 8)
                while y < y1:
                    x = U_ + r.uniform(1.8, max(lawn - 1.5, 2.0))
                    if abs(y - yi) > cs / 2 + 2.5 and not any(q[2] - 1 < y < q[3] + 1 and (q[0] > -road / 2) == (sg > 0) for q in REAL["drives"]) and not pw - 0.8 < abs(y - yi) - cs / 2 < U_ + 0.8:
                        SC.add_tree(col, r, x if sg > 0 else -road - x, y, tone)
                    y += r.uniform(9, 20)
            for _ in range(230):                                                # back gardens, behind the houses
                x, y = r.uniform(-armL - 25, armR + 25), r.uniform(y0, y1)
                d = x if x > 0 else -x - road
                if d > edgeR_h + 14 and abs(y - yi) > back + 13:
                    SC.add_tree(col, r, x, y, tone)
            for _ in range(70):                                                 # end of the main street and of both side streets
                SC.add_tree(col, r, r.uniform(-60, 50), y1 + r.uniform(2, 45), tone, r.uniform(0.8, 1.2))
                sg = 1 if r.random() < 0.5 else -1
                SC.add_tree(col, r, (armR if sg > 0 else -armL) + sg * r.uniform(3, 40), yi + r.uniform(-45, 45), tone, r.uniform(0.8, 1.2))
            for _ in range(90):                                                 # undergrowth that closes the view at eye level
                k = int(r.integers(3)); z_ = r.uniform(2.5, 4.5)
                x, y = ((r.uniform(-60, 50), y1 + r.uniform(1, 8)), (armR + r.uniform(2, 8), yi + r.uniform(-30, 30)), (-armL - r.uniform(2, 8), yi + r.uniform(-30, 30)))[k]
                SC.put(col, SC.shrub_mesh(int(r.integers(4))), x, y, -0.3, r.uniform(0, 6), z_, name="shrub")
            return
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
    bark = M.ph(bark, "bark", 0.6, tag="bark", bump=0.8)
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
    if M.has_photo():
        return SC.add_tree(col, M.arng, x, y, REAL["tone"])
    if REAL.get("bare"):
        return add_bare_tree(col, M, rng, x, y)
    h = rng.uniform(3.0, 3.6)
    mk("trunk", cylinder(rng.uniform(0.09, 0.14), h, (x, y, 0.15), 12), M.ph(M.principled("bark", rgb(0x4a3a2c), 0.9, noise=0.7, bump=1.0, scale=30), "bark", 0.6, tag="bark", bump=0.8), col)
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
    if M.has_photo():
        return SC.add_lamp(col, M, x, y, -1, REAL.get("lamps"), REAL["lamp_tone"])
    m = M.principled("lamp", rgb(0x2c2f33), 0.5, 0.5)
    mk("lamp_pole", cylinder(0.07, 7.5, (x, y, 0.15), 14), m, col)
    mk("lamp_arm", cylinder(0.04, 2.0, (x, y, 7.4), 10, axis="x"), m, col)


def add_car(col, M, rng, x, y, yaw=0.0):
    if M.has_photo():
        return SC.add_car(col, M.arng, x, y, yaw, REAL.get("lamps"))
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


# mode: (mean sky radiance, emitter scale, target mean grey level of the frame, share of lit windows, street lamps on)
LIGHT = {"overcast": (1.1, 1.0, 128, 0.0, False), "sunny": (1.1, 1.2, 126, 0.0, False), "lowsun": (0.9, 1.0, 112, 0.0, False),
         "dusk": (0.10, 0.22, 88, 0.35, True), "night": (0.0035, 0.10, 62, 0.4, True)}


def auto_exposure(scn, a, target):
    """like a phone: meter a small preview and shift the exposure until the mean grey level hits the target"""
    r, cy = scn.render, scn.cycles; keep = (r.resolution_percentage, cy.samples, r.filepath)
    r.resolution_percentage, cy.samples = 12, 12; r.filepath = os.path.join(a.out, "_meter.png")
    for _ in range(4):
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(r.filepath); px = np.empty(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(px); bpy.data.images.remove(im)
        g = float((px.reshape(-1, 4)[:, :3] @ np.array([0.299, 0.587, 0.114], np.float32)).mean()) * 255
        scn.view_settings.exposure = float(np.clip(scn.view_settings.exposure + 1.5 * math.log2(target / max(g, 1.0)), -9, 9))
        if abs(g - target) < 4:
            break
    os.remove(r.filepath); r.resolution_percentage, cy.samples, r.filepath = keep


def setup_hdri_sky(scn, M, rng):
    """flat overcast light from a real HDRI photo (Poly Haven, CC0); exposure is set per frame so brightness matches phone photos"""
    A = REAL["assets"]; light = REAL.get("light", "overcast")
    pool = A["manifest"].get("hdris_by_light", {}).get(light) or A["manifest"]["hdris"]
    aid = pool[int(M.arng.integers(len(pool)))]
    path = f"{A['dir']}/hdri/{aid}.hdr"
    im = IMGCACHE.get(path)
    if im is None:
        im = bpy.data.images.load(path); im.use_fake_user = True; IMGCACHE[path] = im
        px = np.empty(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(px)
        px = px.reshape(im.size[1], im.size[0], 4)[im.size[1] // 2:, :, :3]          # upper (sky) half
        HDRI_MEAN[path] = float((px @ np.array([0.2126, 0.7152, 0.0722], np.float32)).mean())
    w = bpy.data.worlds.new("sky"); scn.world = w; w.use_nodes = True
    nt = w.node_tree
    tc, mp = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0, 0, float(M.arng.uniform(0, 2 * math.pi)))
    env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = im
    bg = nt.nodes["Background"]; bg.inputs["Strength"].default_value = LIGHT[light][0] / HDRI_MEAN[path] * float(M.arng.uniform(0.85, 1.2))
    hs = nt.nodes.new("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = float(M.arng.uniform(0.35, 0.7)) if light == "overcast" else 0.68   # most of these skies are bluer than a phone's white balance
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"]); nt.links.new(mp.outputs[0], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], hs.inputs["Color"]); nt.links.new(hs.outputs["Color"], bg.inputs["Color"])
    scn.view_settings.exposure = float(M.arng.uniform(*REAL["assets"]["exposure"]))
    for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
        try:
            scn.view_settings.look = look; break
        except Exception:
            pass
    return dict(sun_elev=float("nan"), overcast=int(light == "overcast"), hdri=aid)


def setup_sky(scn, rng, overcast_p=0.3, M=None):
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
    if M is not None and M.has_photo():   # all draws above are still consumed, so the layout / camera rng stream matches non-photo runs
        return setup_hdri_sky(scn, M, rng)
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
    if a.photo_assets:
        d = os.path.abspath(a.photo_assets)
        REAL["assets"] = dict(dir=d, manifest=json.load(open(os.path.join(d, "manifest.json"))), exposure=(a.hdri_exposure_lo, a.hdri_exposure_hi))
    cam = make_camera(scn, a)
    fx = a.focal_mm / 36.0 * a.width
    json.dump(dict(width=a.width, height=a.height, fx=fx, fy=fx, cx=a.width / 2, cy=a.height / 2, camera_height_m=1.6,
                   note="camera frame: x right, y down, z forward"), open(os.path.join(a.out, "camera.json"), "w"), indent=1)
    cf = open(os.path.join(a.out, "labels.csv"), "w", newline=""); cw = csv.writer(cf)
    cw.writerow("split seq clip frame image sign_type distance_m X_m Y_m Z_m xmin ymin xmax ymax truncation occlusion euclid_m sign_state sun_elev overcast scene cross_light".split())
    af = ac = None
    if a.approach_dataset:
        af = open(os.path.join(a.out, "approach.csv"), "w", newline=""); ac = csv.writer(af)
        ac.writerow("split seq clip frame image scene state corner_dist_m cam_height_m pitch_deg heading_deg sun_elev overcast lighting wet control street_width_m far_kerb_dist_m roll_deg moved_m kerb_slant_deg gutter_m unmarked landing_m".split())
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
            for blk in (bpy.data.meshes, bpy.data.lights, bpy.data.worlds, bpy.data.curves, bpy.data.materials, bpy.data.images):
                for b in list(blk):
                    if b.users == 0:
                        blk.remove(b)
            col = scn.collection
            M = Mats(rng, np.random.default_rng([a.seed, 11, 0 if split == "train" else 1, clip]))
            far = a.far_none_frac > 0 and rng.random() < a.far_none_frac    # residential street, first junction 35-80 m ahead
            kind = "intersection" if rng.random() < a.intersection_clip_frac else "stop"
            inter = kind == "intersection" or rng.random() < a.intersection_frac   # signalled clips are always at a crossing
            if far:
                kind, inter = "stop", True
            hood = kind == "stop" and inter and (far or rng.random() < a.neighborhood_frac)  # US residential 4-way stop
            REAL["worn"] = a.worn_asphalt
            REAL["bare"] = a.bare_prob > 0 and rng.random() < a.bare_prob
            REAL["tactile_prob"], REAL["drives"] = a.tactile_prob, []
            if REAL.get("assets"):
                names, w_ = zip(*[(k.split(":")[0].strip(), float(k.split(":")[1])) for k in a.lighting.split(",")])
                REAL["light"] = str(M.arng.choice(names, p=np.array(w_) / sum(w_))); L_ = LIGHT[REAL["light"]]
                REAL["emit"], REAL["windows"], REAL["lamps"] = L_[1], L_[3], L_[4]
                REAL["lamp_tone"] = (1.0, 0.78, 0.5) if M.arng.random() < 0.5 else (1.0, 0.95, 0.86)
                REAL["wet"] = REAL["light"] in ("overcast", "dusk", "night") and M.arng.random() < a.wet_prob
                REAL["tone"] = None if REAL["bare"] else str(M.arng.choice(["green", "spring", "autumn"], p=[0.6, 0.2, 0.2]))
            sig = bool(hood and M.arng.random() < a.signal_prob)
            REAL["shops"] = 0.35 if sig else 0.0
            REAL["patches"] = 1.0 if (REAL.get("assets") and M.arng.random() < a.patch_prob) else 0.0
            road = rng.uniform(9.0, 13.5) if sig else rng.uniform(6.0, 10.0) if hood else rng.uniform(6.5, 9.0)
            p = dict(far=far, sw_w=rng.uniform(2.6, 4.2), road_w=road, sw2_w=rng.uniform(2.5, 4.0),
                     verge=0.0 if inter else rng.choice([0.0, 0.0, rng.uniform(0.8, 2.5)]),
                     sign_y=a.max_dist + rng.uniform(2, 8) + (70.0 if far else 0.0), cw_off=rng.uniform(0.6, 2.0),
                     signal=sig, bare=REAL["bare"], ladder=a.ladder_prob > 0 and rng.random() < a.ladder_prob,
                     ramp=hood and a.ramp_prob > 0 and rng.random() < a.ramp_prob)
            state = "hand" if rng.random() < a.dont_walk_frac else "walk"
            cross_light = ""
            tx = 0.55                                                              # x of street trees / lamps
            if inter:
                cw_w = 2.4 if hood else 3.0                                        # crosswalk width
                cs = rng.uniform(*a.signal_street_width) if sig else rng.uniform(*a.street_width) if hood else rng.uniform(6.5, 10.0)     # cross street width
                if hood:
                    pw_, swn_ = rng.uniform(2.0, 3.4), rng.uniform(1.4, 1.8)       # grass parkway, sidewalk
                    q_ = np.random.default_rng([a.seed, 13, 0 if split == "train" else 1, clip])      # own rng: scenes without these options stay the same
                    slant_, gutter_, close_ = q_.uniform(*a.slant) if q_.random() < a.slant_prob else 0.0, q_.uniform(*a.gutter), q_.random() < a.close_traffic_prob
                    unmarked_ = q_.random() < a.unmarked_prob
                    l_ = np.random.default_rng([a.seed, 17, 0 if split == "train" else 1, clip]); land_ = p["ramp"] and l_.random() < a.landing_prob
                    if land_ and not slant_:
                        pw_ = l_.uniform(2.6, 5.0)
                    if slant_:
                        pw_ = q_.uniform(4.0, 5.2)                                 # wide-radius corner: cross sidewalk further back
                    foot = pw_ + swn_
                    p.update(sw_w=foot, sw2_w=foot, cam_x=pw_ + swn_ / 2 + rng.uniform(-0.3, 0.3),
                             hood=dict(pw=pw_, swn=swn_, lawn=rng.uniform(7.0, 12.0), slant=slant_, gutter=gutter_, unmarked=unmarked_, landing=make_landing(l_, pw_, foot) if land_ else None))
                    p["hood"]["reach"] = float(Corner(pw_, foot, 9.0, True, None, slant_).g(pw_ + swn_ / 2))      # kerb shift on the crosswalk's middle line
                    csw, xcR, xcL, tx = foot, pw_ + swn_ / 2, -road - (pw_ + swn_ / 2), pw_ / 2
                else:
                    csw = rng.uniform(2.5, 3.5)
                    xcR, xcL = p["sw_w"] / 2, -road - p["sw2_w"] / 2
                slR, slL, yo = xcR + cw_w / 2 + 1.5, xcL - cw_w / 2 - 1.5, cw_w + 1.7   # stop lines; kerb-to-stop-line distance
                if hood:
                    yo = foot + 0.5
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
                bs = build_stop if (M.arng.random() < a.sign_prob and not sig) else (lambda *a_, **k_: (None,) * 5)   # args still evaluated -> same rng stream
                root, bbox_obj, parts, h, size = bs(col, M, rng, off() if hood else rng.uniform(0.35, 0.8), p["sign_y"], yaw, plaque=True, blade=blade())
                sl = lambda: rng.uniform(0, 1.5)
                for sxp, syp, yw in ((-road - off(), yi + cs / 2 + yo + sl(), math.pi),             # south-bound
                                     (slL - sl(), yi - cs / 2 - off(), -math.pi / 2),               # east-bound
                                     (slR + sl(), yi + cs / 2 + off(), math.pi / 2)):               # west-bound
                    bs(col, M, rng, sxp, syp, yw + math.radians(rng.uniform(-8, 8)), plaque=True, blade=blade())
                if sig:
                    par_light, cross_light = ("green", "red") if state == "walk" else [("yellow", "red"), ("red", "green")][int(rng.integers(2))]
                    SC.add_signals(col, M, rng, sys.modules[__name__], REAL["corners"], road, cs, state, par_light, cross_light,
                                   [str(rng.choice(STREETS)), str(rng.choice(STREETS))], REAL.get("lamps"), REAL.get("lamp_tone"))
                    qy = yi + cs / 2 + foot + 4.5                              # oncoming queue on the far side, cross-street queues below
                    for k in range(int(rng.integers(1, 6)) if par_light != "green" else 0):
                        add_car(col, M, rng, -road * (0.75 if road < 11 else rng.choice([0.64, 0.87])), qy + 6.6 * k + rng.uniform(0, 1), math.pi)
                if hood:
                    add_hydrant(col, M, rng, tx if rng.random() < 0.5 else -road - tx, yi + (cs / 2 + 1.2 if rng.random() < 0.5 else -cs / 2 - 1.2) * (1 + REAL["corners"][1, -1].g(tx) / (cs / 2 + 1.2)))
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
            zone = (cs / 2 + csw + (1.5 if hood else 3.0)) if inter else 0.0
            free = lambda yy: (not inter) or abs(yy - yi) > zone
            y = rng.uniform(-10, 4)
            while y < p["sign_y"] + 60:
                if abs(y - p["sign_y"]) > 4.0 and free(y) and rng.random() < (0.8 if hood else 0.6):
                    add_tree(col, M, rng, tx, y)
                y += rng.uniform(7, 13)
            for yl in np.arange(rng.uniform(-8, 4), p["sign_y"] + 60, rng.uniform(22, 32)):
                if abs(yl - p["sign_y"]) > 2.5 and free(yl):
                    add_lamp(col, M, rng, tx if hood else 0.35, yl)
            pk = 1.2 if hood else 1.4
            for xx, n in ((-pk, int(rng.integers(0, 4))), (-road + pk, 0 if sig else int(rng.integers(0, 3)))):
                for _ in range(n):
                    yc = rng.uniform(-5, p["sign_y"] + 40)
                    if not inter or abs(yc - yi) > cs / 2 + 9:
                        add_car(col, M, rng, xx, yc, math.pi if xx < -road / 2 else 0.0)
            if inter:                 # cross traffic waiting at its stop lines
                for k in rng.choice(3, size=int(rng.integers(0, 3)), replace=False):
                    add_car(col, M, rng, slR + 1.5 + 6.5 * k + rng.uniform(0, 1.5), yi + cs / 4, math.pi / 2)
                for k in rng.choice(3, size=int(rng.integers(0, 3)), replace=False):
                    add_car(col, M, rng, slL - 1.5 - 6.5 * k - rng.uniform(0, 1.5), yi - cs / 4, math.pi / 2)
            sky = setup_sky(scn, rng, a.overcast_prob, M)
            if hood and "hdri" not in sky:   # no tall buildings to shade the street: the open sky over-exposes, so pull it down
                scn.view_settings.exposure += a.hood_exposure
            # ---- walk: camera path, one stratified forward distance per frame, far -> near
            jx = jy = None
            if inter:                 # junction footprint: sidewalk outer edge to sidewalk outer edge, near to far crosswalk outer edge
                jy = (yi - cs / 2 - cw_w - 0.2, yi + cs / 2 + cw_w + 0.2)
                jx = (-road - p["sw2_w"], p["sw_w"])
            cx0 = p.get("cam_x") or rng.uniform(1.0, max(1.2, p["sw_w"] - 0.8))
            cam_h0 = rng.uniform(*a.cam_height); tilt0 = float(np.clip(rng.normal(0, a.pitch_clip_sigma), -4, 4))
            print(f"SCENE clip {clip} street_width {cs if inter else 0:.2f} cam_height {cam_h0:.2f} tilt {tilt0:.1f} control {'signal' if sig else 'stop' if root else 'none'} light {REAL.get('light')}", flush=True)
            edges = np.linspace(a.max_dist, a.min_dist, a.frames + 1)
            fwd = rng.uniform(edges[1:], edges[:-1])
            heading = math.radians(rng.normal(0, 4))
            if a.approach_dists:
                if not inter:
                    continue
                fwd = np.array([float(v) for v in a.approach_dists.split(",")])
            ref_y = yi - cs / 2 if a.approach_dists else p["sign_y"]      # demo distances use the same reference as the dataset labels: the kerb line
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
            kerb_g = REAL["corners"][1, -1].g if hood else (lambda x: 0.0)     # diagonal kerb: distances count to the kerb on the walker's own line
            ref_y -= kerb_g(cx0)
            traffic = Traffic(col, M, yi, cs, int(M.arng.integers(1, 2 + 2 * lanes(cs))), close_) if hood and not far and M.arng.random() < a.traffic_prob else None
            for i, dy in enumerate(fwd):
                cy_ = ref_y - dy
                phase = cy_ / 0.75 * 2 * math.pi
                pos = Vector((cx0 + 0.04 * math.sin(phase / 2) + rng.normal(0, 0.02), cy_, cam_h0 + 0.025 * abs(math.sin(phase)) + rng.normal(0, 0.01)))
                cam.location = pos
                pitch_deg, roll_deg = rng.normal(a.pitch_mean + tilt0, a.pitch_sigma), rng.normal(0, a.roll_sigma)
                cam.rotation_euler = (math.pi / 2 + math.radians(pitch_deg), math.radians(roll_deg),
                                      heading + math.radians(2.0 * math.sin(phase / 2)) + math.radians(rng.normal(0, 1.0)))
                if a.cam_override:
                    ox, od, oz, op, oy = [float(v) for v in a.cam_override.split(",")]
                    cam.location = Vector((ox, ref_y - od, oz)); cam.rotation_euler = (math.pi / 2 + math.radians(op), 0, math.radians(oy)); pos = cam.location
                if traffic:
                    traffic.place(pos.x, pos.y)
                bpy.context.view_layer.update()
                if REAL.get("assets") and "hdri" in sky:
                    if i == 0:
                        auto_exposure(scn, a, LIGHT[REAL["light"]][2] * M.arng.uniform(0.92, 1.08)); expo = scn.view_settings.exposure
                    scn.view_settings.exposure = expo + float(M.arng.normal(0, 0.08))
                if a.approach_dataset:
                    if inter:                                  # exact at this frame's sideways position
                        walk_dy = dy; dy = dy + kerb_g(cx0) - kerb_g(pos.x)
                    else:
                        walk_dy = dy
                    state_ = "none" if (not inter or far) else ("past" if dy < 0 else ("near" if dy <= a.near_ft * 0.3048 else "approaching"))
                    name = f"{frame:010d}.png"
                    scn.render.filepath = os.path.join(imgdir, name)
                    bpy.ops.render.render(write_still=True)
                    if a.min_ground:                           # a phone would not take a black picture either
                        g_ = load_ground(scn.render.filepath)
                        if g_ < a.min_ground:
                            e_ = scn.view_settings.exposure; scn.view_settings.exposure = e_ + min(2.2 * math.log2(a.min_ground / max(g_, 1.0)), 3.5)
                            bpy.ops.render.render(write_still=True); scn.view_settings.exposure = e_
                    if not a.no_phone_look:
                        phone_look(scn.render.filepath, np.random.default_rng([a.seed, 7, frame]), a.glare_prob, not a.no_jpeg)
                    ac.writerow([split, seq, clip, frame, f"data_2d_raw/{seq}/image_00/data_rect/{name}", scene_name, state_,
                                 f"{dy:.3f}" if (inter and not far) else "", f"{pos.z:.3f}", f"{pitch_deg:.2f}", f"{math.degrees(cam.rotation_euler[2]):.2f}",
                                 f"{sky['sun_elev']:.1f}", sky["overcast"], REAL.get("light", ""), int(bool(REAL.get("wet"))), "signal" if sig else "stop" if root else "none",
                                 *((f"{cs + 2 * kerb_g(pos.x):.3f}", f"{dy + cs + 2 * kerb_g(pos.x):.3f}") if (inter and not far) else ("", "")),
                                 f"{roll_deg:.2f}", f"{fwd[i - 1] - walk_dy:.3f}" if i else "", *((f"{slant_:.1f}", f"{gutter_:.2f}", int(unmarked_), f"{pw_ if land_ else 0:.2f}") if hood else ("", "", "", ""))])                       # moved_m: walked since the previous frame of the clip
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
