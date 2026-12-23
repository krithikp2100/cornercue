"""Procedural scenery for render_dataset.py: branching trees (bare / leafy), shrubs, cars, houses, shops, mast-arm signals, street lamps.
Trees, shrubs and cars are a small pool of meshes built once per run and then instanced, so dense streets stay cheap to render."""
import math
import bpy
import numpy as np

POOL = {}


def _srgb(h):
    c = [((h >> s) & 255) / 255 for s in (16, 8, 0)]
    return tuple(((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c) + (1,)


def new_mesh(name, V, F, mats, midx=None, smooth=False, keep=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F]); me.update()
    for m in mats:
        me.materials.append(m)
    if midx is not None:
        me.polygons.foreach_set("material_index", np.asarray(midx, np.int32))
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.use_fake_user = keep
    return me


def put(col, me, x, y, z=0.0, yaw=0.0, scale=1.0, parent=None, name=None):
    o = bpy.data.objects.new(name or me.name.split(".")[0], me); col.objects.link(o)
    o.location, o.rotation_euler = (x, y, z), (0, 0, yaw)
    o.scale = (scale,) * 3 if np.isscalar(scale) else scale
    o.parent = parent
    return o


def simple_mat(name, color, rough=0.6, metal=0.0, coat=0.0, spec=0.5):
    if name in POOL:
        return POOL[name]
    m = bpy.data.materials.new(name); m.use_nodes = True; m.use_fake_user = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = color; b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal; b.inputs["Coat Weight"].default_value = coat; b.inputs["Specular IOR Level"].default_value = spec
    POOL[name] = m
    return m


# ------------------------------------------------------------------ trees
def _bark():
    if "bark_t" in POOL:
        return POOL["bark_t"]
    m = simple_mat("bark_t", (0.1, 0.085, 0.07, 1), 0.95); nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    tc, mp, nz, cr = (nt.nodes.new(t) for t in ("ShaderNodeTexCoord", "ShaderNodeMapping", "ShaderNodeTexNoise", "ShaderNodeValToRGB"))
    mp.inputs["Scale"].default_value = (14, 14, 2.2); nz.inputs["Detail"].default_value = 8; nz.inputs["Scale"].default_value = 1.6
    e = cr.color_ramp.elements; e[0].position, e[1].position = 0.35, 0.68; e[0].color, e[1].color = _srgb(0x2b2521), _srgb(0x83796d)
    bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.8; bp.inputs["Distance"].default_value = 0.03
    nt.links.new(tc.outputs["Object"], mp.inputs[0]); nt.links.new(mp.outputs[0], nz.inputs["Vector"]); nt.links.new(nz.outputs["Fac"], cr.inputs["Fac"])
    nt.links.new(cr.outputs["Color"], b.inputs["Base Color"]); nt.links.new(nz.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


LEAF = {"green": (0x2f4a1c, 0x5f7d34), "spring": (0x5a7a2c, 0x93a850), "autumn": (0x7a3f16, 0xc08a35), "shrub": (0x24381a, 0x4c6630)}


def leaf_mat(tone):
    key = f"leaf_{tone}"
    if key in POOL:
        return POOL[key]
    m = simple_mat(key, (0.1, 0.2, 0.05, 1), 0.55); nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    ge, oi, ad, cr = (nt.nodes.new(t) for t in ("ShaderNodeNewGeometry", "ShaderNodeObjectInfo", "ShaderNodeMath", "ShaderNodeValToRGB"))
    ad.operation = "MULTIPLY_ADD"; ad.inputs[1].default_value = 0.6
    ml = nt.nodes.new("ShaderNodeMath"); ml.operation = "MULTIPLY"; ml.inputs[1].default_value = 0.4
    nt.links.new(oi.outputs["Random"], ml.inputs[0]); nt.links.new(ge.outputs["Random Per Island"], ad.inputs[0]); nt.links.new(ml.outputs[0], ad.inputs[2])
    e = cr.color_ramp.elements; e[0].color, e[1].color = _srgb(LEAF[tone][0]), _srgb(LEAF[tone][1])
    nt.links.new(ad.outputs[0], cr.inputs["Fac"]); nt.links.new(cr.outputs["Color"], b.inputs["Base Color"])
    tr, mx = nt.nodes.new("ShaderNodeBsdfTranslucent"), nt.nodes.new("ShaderNodeMixShader"); mx.inputs[0].default_value = 0.35
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    nt.links.new(cr.outputs["Color"], tr.inputs["Color"]); nt.links.new(b.outputs[0], mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    return m


def _skeleton(r):
    """segments (p0, p1, r0, r1) and twig tips of a mature street tree, about 11-15 m tall"""
    segs, tips = [], []

    def grow(p, d, L, rad, depth):
        k = 4 if depth >= 5 else 3 if depth >= 2 else 2
        r1 = rad * 0.72
        for i in range(k):
            d = d + r.normal(0, 0.10 if depth >= 5 else 0.17, 3); d[2] += 0.03; d /= np.linalg.norm(d)
            q = p + d * L / k; a, b = rad + (r1 - rad) * i / k, rad + (r1 - rad) * (i + 1) / k
            segs.append((*p, *q, a, b))
            if depth <= 4 and depth > 0 and i < k - 1 and r.random() < 0.55:      # side shoots
                side(q, d, L * 0.6, b * 0.5, depth - 1)
            p = q
        if depth == 0:
            tips.append(p); return
        for _ in range(3 if (depth >= 5 or r.random() < 0.25) else 2):
            side(p, d, L * r.uniform(0.68, 0.86), max(r1 * r.uniform(0.6, 0.8), 0.0035), depth - 1)

    def side(p, d, L, rad, depth):
        a = r.normal(0, 1, 3); a -= a.dot(d) * d; a /= np.linalg.norm(a) + 1e-9
        t = r.uniform(0.35, 0.75); q = d * math.cos(t) + a * math.sin(t); q[2] += 0.12
        grow(p, q / np.linalg.norm(q), L, rad, depth)
    grow(np.zeros(3), np.array([0.0, 0.0, 1.0]), r.uniform(2.9, 3.8), r.uniform(0.20, 0.32), 7)
    return np.array(segs), np.array(tips)


def tree_mesh(i, tone):
    key = f"tree_{i}_{tone}"
    if key in POOL:
        return POOL[key]
    if f"skel_{i}" not in POOL:
        POOL[f"skel_{i}"] = _skeleton(np.random.default_rng([77, i]))
    segs, tips = POOL[f"skel_{i}"]; r = np.random.default_rng([78, i])
    p0, p1 = segs[:, :3], segs[:, 3:6]; d = p1 - p0; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    ref = np.where(np.abs(d[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]]); a = np.cross(d, ref); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(d, a)
    k = 6; th = np.arange(k) * 2 * math.pi / k
    ring = a[:, None] * np.cos(th)[None, :, None] + b[:, None] * np.sin(th)[None, :, None]
    V = np.concatenate([p0[:, None] + ring * segs[:, 6, None, None], p1[:, None] + ring * segs[:, 7, None, None]], 1)     # (n, 2k, 3)
    n = len(segs); base = (np.arange(n) * 2 * k)[:, None, None]; j = np.arange(k)
    Q = base + np.stack([j, (j + 1) % k, k + (j + 1) % k, k + j], 1)[None]
    V, Q = V.reshape(-1, 3), Q.reshape(-1, 4)
    mats, nleaf = [_bark()], 0
    if tone:
        per = 12 if tone == "spring" else 8 if tone == "autumn" else 24
        c = np.repeat(tips, per, 0) + r.normal(0, 0.34, (len(tips) * per, 3)); nleaf = len(c)
        u = r.normal(0, 1, (nleaf, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        w = np.cross(u, r.normal(0, 1, (nleaf, 3))); w /= np.linalg.norm(w, axis=1, keepdims=True); s = r.uniform(0.035, 0.07, (nleaf, 1))
        L = np.stack([c - u * s, c + w * s * 0.6, c + u * s, c - w * s * 0.6], 1).reshape(-1, 3)
        Q = np.concatenate([Q, len(V) + np.arange(nleaf * 4).reshape(-1, 4)]); V = np.concatenate([V, L]); mats.append(leaf_mat(tone))
    me = quad_mesh(key, V, Q, mats, np.concatenate([np.zeros(n * k, np.int32), np.ones(nleaf, np.int32)]))
    POOL[key] = me
    return me


def quad_mesh(name, V, Q, mats, midx):
    me = bpy.data.meshes.new(name); m = len(Q)
    me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(4 * m); me.loops.foreach_set("vertex_index", Q.astype(np.int32).ravel())
    me.polygons.add(m); me.polygons.foreach_set("loop_start", np.arange(0, 4 * m, 4, dtype=np.int32))
    for x in mats:
        me.materials.append(x)
    me.polygons.foreach_set("material_index", midx.astype(np.int32)); me.polygons.foreach_set("use_smooth", np.ones(m, bool))
    me.update(calc_edges=True); me.use_fake_user = True
    return me


def shrub_mesh(i):
    key = f"shrub_{i}"
    if key not in POOL:
        r = np.random.default_rng([79, i]); n = 5000
        d = r.normal(0, 1, (n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); d[:, 2] = np.abs(d[:, 2])
        lump = 1 + 0.18 * np.sin(5 * d[:, 0] + i) * np.sin(4 * d[:, 1] + 2 * i)
        c = d * (lump * r.uniform(0.75, 1.0, n))[:, None] * [0.6, 0.6, 0.9]
        u = r.normal(0, 1, (n, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(u, d); s = r.uniform(0.03, 0.055, (n, 1))
        V = np.stack([c - u * s, c + w * s, c + u * s, c - w * s], 1).reshape(-1, 3)
        POOL[key] = quad_mesh(key, V, np.arange(4 * n).reshape(-1, 4), [leaf_mat("shrub")], np.zeros(n, np.int32))
    return POOL[key]


def add_tree(col, r, x, y, tone, scale=None):
    s = scale or r.uniform(0.95, 1.45)
    put(col, tree_mesh(int(r.integers(5)), tone), x, y, 0.1, r.uniform(0, 6.28), s, name="tree")


# ------------------------------------------------------------------ cars
PAINT = [0xd9dadb, 0xe8e8e6, 0x17181a, 0x3b3e42, 0x8b8f94, 0x6b1518, 0x1d2f52, 0x2f3b34, 0x5d5a55]
# side profile: (y / length from the rear, bonnet-roof line z), belt line z, roof (rear-base, rear-top, front-top, front-base), roof z
CARS = {"sedan": dict(L=4.75, W=1.82, belt=0.93, deck=1.0, hood=0.92, g=(0.10, 0.30, 0.56, 0.74), roof=1.45),
        "suv": dict(L=4.65, W=1.88, belt=1.08, deck=1.10, hood=1.06, g=(0.02, 0.09, 0.58, 0.74), roof=1.70),
        "hatch": dict(L=4.2, W=1.78, belt=0.96, deck=0.98, hood=0.95, g=(0.03, 0.16, 0.58, 0.77), roof=1.49)}


def car_mesh(kind, hexcol, lights):
    key = f"car_{kind}_{hexcol:x}_{lights}"
    if key in POOL:
        return POOL[key]
    c = CARS[kind]; L, W = c["L"], c["W"]; V, F, MI = [], [], []
    e = {"day": (0.0, 0.0), "on": (1.0, 0.35)}[lights]

    def lamp(nm, h, s):
        m = simple_mat(f"{nm}_{lights}", _srgb(h), 0.15, 0.0, 0.8); b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Emission Color"].default_value = _srgb(h); b.inputs["Emission Strength"].default_value = s
        return m
    mats = [simple_mat(f"paint_{hexcol:x}", _srgb(hexcol), 0.32, 0.35, 0.9), simple_mat("car_glass", (0.012, 0.015, 0.018, 1), 0.06, 0, 0.4, 0.8),
            simple_mat("car_trim", _srgb(0x141415), 0.6), simple_mat("tyre", _srgb(0x131313), 0.9), simple_mat("rim", _srgb(0xa8abae), 0.3, 0.9),
            lamp("headlamp", 0xf2f2ea, e[0]), lamp("tail", 0xa01010, e[1]), simple_mat("plate", _srgb(0xd8dde6), 0.5)]

    def loft(secs, mat, cap=True):
        n0, m = len(V), len(secs[0])
        for q in secs:
            V.extend(q)
        for i in range(len(secs) - 1):
            for j in range(m - 1):
                F.append((n0 + i * m + j, n0 + i * m + j + 1, n0 + (i + 1) * m + j + 1, n0 + (i + 1) * m + j)); MI.append(mat(i, j) if callable(mat) else mat)
        if cap:
            F.append(tuple(n0 + j for j in range(m))); MI.append(mat(0, 0) if callable(mat) else mat)
            F.append(tuple(n0 + (len(secs) - 1) * m + j for j in range(m))[::-1]); MI.append(mat(0, 0) if callable(mat) else mat)

    def bx(cx, cy, cz, sx, sy, sz, mi):
        n = len(V); V.extend((cx + a * sx / 2, cy + b * sy / 2, cz + d * sz / 2) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1))
        for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
            F.append(tuple(n + q for q in f)); MI.append(mi)
    # lower body, rear (0) to front (1): half width, underside, top height
    g, belt = c["g"], c["belt"]; secs = []
    ts = np.array([0, .012, .05, .12, .2, .3, .45, .6, .72, .8, .88, .945, .985, 1.0])
    top = np.interp(ts, [0, .012, .05, g[0] + .05, .45, g[3], .9, .97, 1.0], [c["deck"] - .16, c["deck"] - .07, c["deck"] - .01, belt + .02, belt, c["hood"], c["hood"] - .07, c["hood"] - .2, c["hood"] - .34])
    hw = np.interp(ts, [0, .02, .1, .5, .85, .95, 1.0], [.80, .88, .97, 1.0, .96, .86, .70]) * W / 2
    lo = np.interp(ts, [0, .06, .94, 1.0], [.34, .24, .22, .30])
    for t, z, w, b in zip(ts, top, hw, lo):
        y = (t - .5) * L; mid = b + (z - b) * .55
        sec = [(w * .93, y, b), (w, y, b + .12), (w * 1.0, y, mid), (w * .975, y, z - .09), (w * .92, y, z - .02), (w * .6, y, z + .012), (0, y, z + .02)]
        secs.append(sec + [(-q[0], q[1], q[2]) for q in sec[-2::-1]])
    loft(secs, 0)
    # greenhouse: glass band with painted roof and pillars
    ys = [(t - .5) * L for t in g]; zr, wb, wr = c["roof"], W / 2 * .90, W / 2 * .70
    base, roofz = [ys[0], ys[1], ys[2], ys[3]], [belt - .03, zr - .03, zr, c["hood"] - .03]
    st = [(ys[0], belt - .02, wb * .92), (ys[1], zr - .03, wr), ((ys[1] + ys[2]) / 2, zr + .015, wr * 1.02), (ys[2], zr - .02, wr), (ys[3], c["hood"] - .02, wb * .94)]
    n0 = len(V)
    for y, z, w in st:
        V.extend([(w, y, z), (-w, y, z)])
    sb = [(ys[0], wb * .92), (ys[1], wb), ((ys[1] + ys[2]) / 2, wb), (ys[2], wb), (ys[3], wb * .94)]
    for y, w in sb:
        V.extend([(w, y, belt - .03), (-w, y, belt - .03)])
    for i, mi in ((0, 1), (1, 0), (2, 0), (3, 1)):                       # rear window, roof, roof, windscreen
        F.append((n0 + 2 * i, n0 + 2 * i + 2, n0 + 2 * i + 3, n0 + 2 * i + 1)); MI.append(mi)
    for i in range(4):
        for sd in (0, 1):                                                # side glass
            q = (n0 + 2 * i + sd, n0 + 2 * i + 2 + sd, n0 + 10 + 2 * i + 2 + sd, n0 + 10 + 2 * i + sd); F.append(q if sd else q[::-1]); MI.append(1)
    def bar(p, q, r_, mi):                                               # square pillar between two points
        p, q = np.array(p), np.array(q); n = len(V)
        for o in (p, q):
            V.extend([(o[0] - r_, o[1] - r_, o[2]), (o[0] + r_, o[1] - r_, o[2]), (o[0] + r_, o[1] + r_, o[2]), (o[0] - r_, o[1] + r_, o[2])])
        for a in range(4):
            F.append((n + a, n + (a + 1) % 4, n + 4 + (a + 1) % 4, n + 4 + a)); MI.append(mi)
    for sg in (-1, 1):
        for i, r_ in ((0, .035), (3, .03)):
            j = 1 if i == 0 else 4
            a_, b_ = (st[0], st[1]) if i == 0 else (st[4], st[3]); bar((sg * a_[2], a_[0], a_[1]), (sg * b_[2], b_[0], b_[1]), r_, 0)
        ym = (ys[1] + ys[2]) / 2; bar((sg * wb, ym, belt - .03), (sg * wr * 1.02, ym, zr), .03, 2)
        if kind == "suv":
            bar((sg * wb, ys[1] + .1, belt - .03), (sg * wr, ys[1] + .1, zr - .03), .06, 0)
        bar((sg * wr, ys[1], zr - .035), (sg * wr, ys[2], zr - .03), .02, 0)
        bx(sg * (W / 2 + .07), ys[3] - .28, belt + .06, .18, .12, .13, 0)                            # mirror
        for yd in (ys[1] + .12, ym, ys[2] + .42):
            bx(sg * (W / 2 * .992), yd, .62, .012, .012, .52, 2)                                      # door gaps
        for yh in (ym - .22, ys[2] + .2):
            bx(sg * (W / 2 + .004), yh, belt - .14, .025, .17, .03, 0)
        bx(sg * W / 2 * .985, 0, .30, .03, L * .5, .09, 2)                                            # sill
        for fy in (-.305, .315):                                                                      # wheel arch, tyre, rim, spokes
            for rad, x0, x1, mi in ((.385, W / 2 * .80, W / 2 + .003, 2), (.33, W / 2 * .78, W / 2 + .012, 3), (.215, W / 2 * .9, W / 2 + .018, 4), (.05, W / 2 * .9, W / 2 + .026, 2)):
                n, k = len(V), 28
                for x in (x0, x1):
                    V.extend((sg * x, fy * L + rad * math.cos(2 * math.pi * a / k), .33 + rad * math.sin(2 * math.pi * a / k)) for a in range(k))
                F.extend((n + a, n + (a + 1) % k, n + k + (a + 1) % k, n + k + a) for a in range(k)); F.append(tuple(range(n + k, n + 2 * k))); MI.extend([mi] * (k + 1))
            for a in np.arange(5) * 2 * math.pi / 5:                                                  # dark gaps between spokes
                n = len(V); x = sg * (W / 2 + .0195)
                V.extend((x, fy * L + rr * math.cos(a + da), .33 + rr * math.sin(a + da)) for rr, da in ((.08, 0), (.19, .36), (.195, 0), (.19, -.36)))
                F.append((n, n + 1, n + 2, n + 3)); MI.append(2)
        yF, yR = L / 2, -L / 2
        bx(sg * W * .335, yF - .13, c["hood"] - .27, .40, .22, .13, 5); bx(sg * W * .39, yR + .06, c["deck"] - .20, .30, .16, .17, 6)
    bx(0, L / 2 - .02, .55, W * .5, .06, .22, 2); bx(0, L / 2 - .03, .36, W * .7, .08, .10, 2)
    bx(0, -L / 2 + .03, .42, W * .74, .12, .14, 2); bx(0, -L / 2 - .003, .72, .31, .02, .155, 7); bx(0, L / 2 + .012, .47, .31, .02, .155, 7)
    me = new_mesh(key, V, F, mats, MI, keep=True)
    me.shade_smooth()
    try:
        me.set_sharp_from_angle(angle=math.radians(38))
    except Exception:
        pass
    POOL[key] = me
    return me


def add_car(col, r, x, y, yaw, lights_on=False):
    kind = ("sedan", "suv", "suv", "hatch")[int(r.integers(4))]
    put(col, car_mesh(kind, int(r.choice(PAINT)), "on" if lights_on else "day"), x, y, 0.0, yaw + r.normal(0, 0.012), name="car")


# ------------------------------------------------------------------ houses and shops
def siding_mat(M, name, hexcol, lap):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    tc, sp, md, cr, nz = (nt.nodes.new(t) for t in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeMath", "ShaderNodeValToRGB", "ShaderNodeTexNoise"))
    nt.links.new(tc.outputs["Object"], sp.inputs[0]); dv = nt.nodes.new("ShaderNodeMath"); dv.operation = "DIVIDE"; dv.inputs[1].default_value = lap
    nt.links.new(sp.outputs["Z"], dv.inputs[0]); md.operation = "FRACT"; nt.links.new(dv.outputs[0], md.inputs[0])
    c = _srgb(hexcol); e = cr.color_ramp.elements                                    # shadow line under every board
    e[0].position, e[1].position = 0.0, 0.14; e[0].color = c; e[1].color = c
    q = e.new(0.90); q.color = c; q = e.new(0.97); q.color = tuple(v * 0.35 for v in c[:3]) + (1,)
    nt.links.new(md.outputs[0], cr.inputs["Fac"])
    nz.inputs["Scale"].default_value = 1.3; nz.inputs["Detail"].default_value = 6; nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    mr, sc = nt.nodes.new("ShaderNodeMapRange"), nt.nodes.new("ShaderNodeVectorMath"); mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 0.82, 1.08
    sc.operation = "SCALE"; nt.links.new(nz.outputs["Fac"], mr.inputs["Value"]); nt.links.new(cr.outputs["Color"], sc.inputs[0]); nt.links.new(mr.outputs[0], sc.inputs["Scale"])
    nt.links.new(sc.outputs[0], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = 0.6
    return m


def shingle_mat(name, hexcol):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    tc, sp, ad, cb, br, nz = (nt.nodes.new(t) for t in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeMath", "ShaderNodeCombineXYZ", "ShaderNodeTexBrick", "ShaderNodeTexNoise"))
    nt.links.new(tc.outputs["Object"], sp.inputs[0]); mz = nt.nodes.new("ShaderNodeMath"); mz.operation = "MULTIPLY"; mz.inputs[1].default_value = 2.1
    nt.links.new(sp.outputs["Z"], mz.inputs[0]); nt.links.new(sp.outputs["Y"], cb.inputs["X"]); nt.links.new(mz.outputs[0], cb.inputs["Y"])
    c = _srgb(hexcol); br.inputs["Scale"].default_value = 1.0; br.inputs["Brick Width"].default_value, br.inputs["Row Height"].default_value = 0.32, 0.14
    br.inputs["Mortar Size"].default_value = 0.008; br.inputs["Mortar"].default_value = tuple(v * .4 for v in c[:3]) + (1,)
    br.inputs["Color1"].default_value, br.inputs["Color2"].default_value = tuple(v * 1.25 for v in c[:3]) + (1,), tuple(v * .7 for v in c[:3]) + (1,)
    nt.links.new(cb.outputs[0], br.inputs["Vector"]); nt.links.new(br.outputs["Color"], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = 0.95
    return m


class Build:
    """collects boxes / polygons per material, then writes one object per material"""
    def __init__(self):
        self.d = {}

    def poly(self, mat, V, F):
        v, f, m = self.d.setdefault(mat.name, ([], [], mat)); n = len(v); v.extend(V); f.extend(tuple(n + i for i in q) for q in F)

    def box(self, mat, x0, x1, y0, y1, z0, z1):
        x0, x1 = min(x0, x1), max(x0, x1)
        self.poly(mat, [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)],
                  [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])

    def emit(self, col, parent, name):
        for v, f, m in self.d.values():
            put(col, new_mesh(name, v, f, [m]), 0, 0, parent=parent)


def gable(B, roof, wall, trim, x0, x1, y0, y1, z, pitch, along_y, oh=0.4):
    """gable roof with thickness, overhang, white fascia; ridge along y (parallel to the street) or along x"""
    P = (lambda a, b, c: (a, b, c)) if along_y else (lambda a, b, c: (b, a, c))
    a0, a1, b0, b1 = (x0, x1, y0, y1) if along_y else (y0, y1, x0, x1)
    am, h = (a0 + a1) / 2, (a1 - a0) / 2 * pitch; e = oh * pitch
    for b in (b0, b1):
        B.poly(wall, [P(a0, b, z), P(a1, b, z), P(am, b, z + h)], [(0, 1, 2)])
    for s, t, m in ((0.0, 0.16, trim), (0.03, 0.18, roof)):                    # fascia board, then shingles just above it
        for sg, ae in ((-1, a0 - oh), (1, a1 + oh)):
            q = [(ae, z - e), (am, z + h), (am, z + h + t), (ae, z - e + t)]
            V = [P(a_, b, c + s) for b in (b0 - oh, b1 + oh) for a_, c in q]
            B.poly(m, V, [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (3, 2, 6, 7), (0, 3, 7, 4)])


HOUSE = [0xe9e6dc, 0xf0f0ec, 0x9aa5ac, 0x6f7b85, 0xb8b09e, 0xd6c9ab, 0x8a8f88, 0x5f6e78, 0xc9cdcc, 0x7d7468, 0xa9b3a4, 0x565b60]


def add_houses(col, M, rng, parent, edge, side, s0, s1, curb, lot, slab, gaps=(), shops=0.0, night=0.0, drives=None):
    """detailed US suburban houses (or small shops) along local +y; same frame conventions as render_dataset.add_houses"""
    r, (pw, swn) = M.arng, lot
    trim, dark = M.principled("trim_w", _srgb(0xe6e5e0), 0.5), M.principled("hdark", _srgb(0x1c1d1f), 0.5)
    glass, conc = simple_mat("house_glass", (0.02, 0.025, 0.03, 1), 0.08, 0, 0, 0.9), M.concrete_slabs("sidewalk", 1.5)
    lit = M.emissive_flat("win_lit", _srgb(0xffc37a), 1.0) if night else None
    y, n = s0 + r.uniform(0, 3), 0; T = -side
    while y < s1:
        shop = r.random() < shops; w = r.uniform(14, 22) if shop else r.uniform(9, 13); gw = 0.0 if shop else float(r.choice([0, 3.4, 6.0, 6.0]))
        tot = w + gw; hit = [g for g in gaps if y < g[1] and y + tot > g[0]]
        if hit:
            y = hit[0][1] + r.uniform(0, 2); continue
        n += 1; B = Build(); X = lambda d: fx + side * d                       # d = depth behind the front wall (negative = towards the street)
        fx = edge + side * r.uniform(-1.0, 1.5); tag = f"{n}_{y:.0f}_{edge:.0f}_{parent is not None}"

        def window(yc, zc, ww, wh, face="front", sh=None):
            g_ = lit if (lit and r.random() < night) else glass
            for m, gr, d0, d1 in ((trim, .09, -.05, .02), (g_, 0, -.06, 0)):
                if face == "front":
                    B.box(m, X(d0), X(d1), yc - ww / 2 - gr, yc + ww / 2 + gr, zc - wh / 2 - gr, zc + wh / 2 + gr)
                else:                                                          # end wall at local y = face, outward sign sg; yc = depth
                    yf, sg = face; B.box(m, X(yc - ww / 2 - gr), X(yc + ww / 2 + gr), min(yf - sg * d1, yf - sg * d0), max(yf - sg * d1, yf - sg * d0), zc - wh / 2 - gr, zc + wh / 2 + gr)
            if face == "front":
                B.box(trim, X(-.075), X(0), yc - ww / 2, yc + ww / 2, zc - .025, zc + .025); B.box(trim, X(-.07), X(0), yc - .015, yc + .015, zc - wh / 2, zc + wh / 2)
                if sh is not None:
                    for q in (-1, 1):
                        yy = yc + q * (ww / 2 + .30); B.box(sh, X(-.06), X(0), yy - .19, yy + .19, zc - wh / 2 - .05, zc + wh / 2 + .05)
        if shop:
            D, H = r.uniform(12, 16), r.uniform(4.6, 6.0); wall = M.photo("brick", 1.6, f"shop{tag}", bump=0.5) if r.random() < .7 else siding_mat(M, f"st{tag}", int(r.choice(HOUSE)), 9.0)
            B.box(wall, X(0), X(D), y, y + w, 0, H); B.box(trim, X(-.12), X(D + .1), y - .1, y + w + .1, H, H + .28)
            aw = M.principled(f"awn{tag}", _srgb(int(r.choice([0x1d3b2a, 0x5a1c1c, 0x1f2f4a, 0x2b2b2b, 0x8a6a2f]))), 0.8)
            B.poly(aw, [(X(0), y + .6, 3.35), (X(0), y + w - .6, 3.35), (X(-1.2), y + w - .6, 2.75), (X(-1.2), y + .6, 2.75)], [(0, 1, 2, 3)])
            B.box(aw, X(-.15), X(0), y + w * .25, y + w * .75, H - 1.1, H - .35)
            for yc in np.arange(y + 1.8, y + w - 1.2, 2.7):
                window(yc, 1.55, 2.2, 2.2)
            for sg, yf in ((-1, y), (1, y + w)):
                for d in np.arange(2.5, D - 2, 3.6):
                    window(d, 1.7, 1.8, 1.7, (yf, sg))
            y += tot + r.uniform(5, 14); B.emit(col, parent, "house"); continue
        two = r.random() < .55; D, H = r.uniform(8, 10.5), (5.6 if two else 2.9); gfirst = r.random() < .5
        h0, h1 = (y + gw, y + tot) if gfirst else (y, y + w); g0, g1 = (y, y + gw) if gfirst else (y + w, y + tot)
        hx = int(r.choice(HOUSE)); wall = siding_mat(M, f"sd{tag}", hx, r.uniform(.11, .18)); low = wall
        k = r.random()
        if k < .2:
            wall = low = M.photo("brick", 1.6, f"hb{tag}", bump=0.5)
        elif k < .42:
            low = M.photo("brick", 1.6, f"hb{tag}", bump=0.5)
        roof = shingle_mat(f"sg{tag}", int(r.choice([0x3a3a3c, 0x4b4846, 0x55504a, 0x2e3033, 0x5d4a40])))
        B.box(low, X(0), X(D), h0, h1, 0, 2.8 if two else H)
        if two:
            B.box(wall, X(-.05), X(D + .05), h0 - .05, h1 + .05, 2.8, H)
        B.box(conc, X(-.03), X(D + .03), h0 - .03, h1 + .03, 0, .35)
        front_gable = r.random() < .3; pitch = r.uniform(.42, .72)
        gable(B, roof, wall, trim, min(X(0), X(D)), max(X(0), X(D)), h0, h1, H, pitch, not front_gable)
        for yy in (h0, h1):
            for d in (0, D):
                B.box(trim, X(d - .07), X(d + .07), yy - .07, yy + .07, .35, H)                         # corner boards
        if r.random() < .45:
            yc, d = r.uniform(h0 + 1, h1 - 1), r.uniform(D * .4, D * .7); B.box(M.photo("brick", 1.6, "chim", bump=0.5), X(d), X(d + .9), yc - .4, yc + .4, H - .5, H + D / 2 * pitch + 1.0)
        shut = M.principled(f"shut{tag}", _srgb(int(r.choice([0x1b1c1e, 0x24324a, 0x4a1c1c, 0x24382a, 0xe6e5e0]))), .6) if r.random() < .6 else None
        dy = r.uniform(h0 + 1.6, h1 - 1.6); B.box(M.principled(f"dr{tag}", _srgb(int(r.choice([0x6b1c1c, 0x1f2f4a, 0x24382a, 0xdedcd6, 0x33241a]))), .4), X(-.05), X(0), dy - .46, dy + .46, .4, 2.45)
        B.box(trim, X(-.04), X(0), dy - .6, dy + .6, .38, 2.6)
        for i in range(3):
            B.box(conc, X(-.4 * (3 - i)), X(0), dy - .9, dy + .9, .1, .1 + .1 * (i + 1))
        if r.random() < .5:                                                                            # portico
            B.box(trim, X(-1.5), X(0), dy - 1.1, dy + 1.1, 2.7, 2.85); gable(B, roof, trim, trim, min(X(-1.5), X(0)), max(X(-1.5), X(0)), dy - 1.1, dy + 1.1, 2.85, .5, False, .1)
            for q in (-1, 1):
                B.box(trim, X(-1.45), X(-1.33), dy + q * .95 - .06, dy + q * .95 + .06, .1, 2.7)
        for yc in np.arange(h0 + 1.3, h1 - .9, r.uniform(2.2, 2.9)):
            if abs(yc - dy) > 1.35:
                window(yc, 1.65, 1.05, 1.45, sh=shut)
            if two:
                window(yc, 4.25, 1.0, 1.35, sh=shut)
        for sg, yf in ((-1, h0), (1, h1)):
            if gw and yf in (g0, g1):
                zs = (4.25,) if two else ()
            else:
                zs = (1.65, 4.25) if two else (1.65,)
            for z in zs:
                for d in (D * .27, D * .72):
                    window(d, z, .95, 1.3, (yf + (sg * .05 if z > 2.8 else 0), sg))
        if gw:
            gd = r.uniform(-1.8, .8); B.box(wall, X(gd), X(gd + 6.5), g0, g1, 0, 2.75); gable(B, roof, wall, trim, min(X(gd), X(gd + 6.5)), max(X(gd), X(gd + 6.5)), g0, g1, 2.75, pitch * .9, r.random() < .4)
            gc, dw = (g0 + g1) / 2, gw - 1.0; B.box(trim, X(gd - .04), X(gd), gc - dw / 2 - .12, gc + dw / 2 + .12, 0, 2.3)
            gm = M.principled(f"gd{tag}", _srgb(int(r.choice([0xe8e7e2, 0xd5d0c2, 0x8f8a80, 0x5b4a3c]))), .5)
            for i in range(4):
                B.box(gm, X(gd - .06), X(gd), gc - dw / 2, gc + dw / 2, .12 + i * .52, .12 + (i + 1) * .52 - .025)
            dm = M.photo("asphalt", 2.5, "drive", val=0.5, bump=0.3) if r.random() < .5 else conc
            for a_, b_ in ((curb + side * .02, curb + side * pw), (curb + side * (pw + swn), X(gd))):
                q = (min(a_, b_), max(a_, b_), gc - dw / 2 - .2, gc + dw / 2 + .2); slab(col, "drive", dm, *q, -.1, .158, parent=parent)
                if drives is not None and parent is None:
                    drives.append(q)
            if r.random() < .45:
                put(col, car_mesh(("sedan", "suv")[int(r.integers(2))], int(r.choice(PAINT)), "day"), X(gd - 3.6), gc, .158, (math.pi / 2 if side < 0 else -math.pi / 2) * (1 if r.random() < .5 else -1), parent=parent, name="car")
        for yc in np.arange(h0 + .7, h1 - .5, 1.25):                                                    # foundation planting
            if abs(yc - dy) > 1.5 and r.random() < .75:
                put(col, shrub_mesh(int(r.integers(4))), X(-.85 - r.uniform(0, .3)), yc, .1, r.uniform(0, 6), r.uniform(.65, 1.25), parent=parent, name="shrub")
        B.emit(col, parent, "house"); y += tot + r.uniform(4.0, 8.0)


# ------------------------------------------------------------------ street furniture
def _light(col, x, y, z, power, color, spot=True):
    l = bpy.data.lights.new("lamp_l", "SPOT" if spot else "POINT"); l.energy, l.color, l.shadow_soft_size = power, color, 0.15
    if spot:
        l.spot_size, l.spot_blend = math.radians(150), 0.6
    o = bpy.data.objects.new("lamp_l", l); col.objects.link(o); o.location = (x, y, z)


def lamp_head(col, M, x, y, z, dx, dy, on, tone):
    """cobra-head luminaire at the end of an arm pointing (dx, dy)"""
    from render_dataset import mk, box
    mk("lamp_head", box(.28 + .42 * abs(dx), .28 + .42 * abs(dy), .12), M.principled("lamp_grey", _srgb(0x8c9094), .5, .6), col, (x, y, z))
    if on:
        mk("lamp_glow", box(.4, .4, .02), M.emissive_flat("lamp_glow", tone + (1,), 12.0), col, (x, y, z - .08)); _light(col, x, y, z - .12, 700.0, tone)


def add_lamp(col, M, x, y, dx, on, tone):
    from render_dataset import mk, cylinder
    m = M.principled("lamp_grey", _srgb(0x8c9094), .5, .6); h = 8.2
    mk("lamp_pole", cylinder(.08, h, (0, 0, 0), 14), m, col, (x, y, .1)); mk("lamp_arm", cylinder(.035, 2.2, (0, 0, 0), 10, axis="x"), m, col, (x - (2.2 if dx < 0 else 0), y, h))
    lamp_head(col, M, x + dx * 2.3, y, h + .02, dx, 0, on, tone)


def add_signals(col, M, rng, rd, corners, road, cs, state, par, cross, blade, on, tone):
    """US signalised corner: on each corner a galvanised pole with a mast arm over the approach it controls (far side of the junction),
    vehicle heads on arm and pole, and pedestrian heads beside the ramps. par / cross = vehicle light along / across the walker's street."""
    galv = M.principled("galv_pole", _srgb(0x8d9195), .5, .6, noise=.4, bump=.1, scale=30)
    # corner (xs, ys): arm direction, facing yaw of its heads (0 = faces -y, towards the walker), length of road covered, light
    arms = {(1, 1): ((-1, 0), 0.0, road, par), (-1, -1): ((1, 0), math.pi, road, par), (1, -1): ((0, 1), -math.pi / 2, cs, cross), (-1, 1): ((0, -1), math.pi / 2, cs, cross)}
    for k, ((ax, ay), yaw, span, light) in arms.items():
        C = corners[k]; q = C.pw - 0.95; x, y = C.P(q, q); h, L = rng.uniform(5.7, 6.4), q + span * rng.uniform(.55, .72)
        rd.mk("sig_pole", rd.cylinder(.13, h + 2.2, (0, 0, 0), 20), galv, col, (x, y, .1)); rd.mk("sig_base", rd.cylinder(.22, .35, (0, 0, 0), 20), galv, col, (x, y, .1))
        ang = math.atan2(ay, ax); arm = rd.mk("mast_arm", rd.cylinder(.075, L, (0, 0, 0), 14, axis="x"), galv, col, (x, y, h), (0, -0.025, ang))
        for f in (1.0, .62):
            rd.build_vehicle_head(col, M, rng, None, (x + ax * L * f, y + ay * L * f, h + .02 + L * f * .025), yaw, light)
        fx, fy = math.sin(yaw), -math.cos(yaw); rd.build_vehicle_head(col, M, rng, None, (x + fx * .32, y + fy * .32, 3.6), yaw, light)
        o = rd.mk("st_blade", rd.box(1.7, .02, .4), M.principled("blade_green", _srgb(0x0b6a3b), .4, coat=.2), col, (x + ax * L * .3, y + ay * L * .3, h - .1), (0, 0, yaw))
        rd.add_text(col, M, o, blade[0 if ay == 0 else 1], .2, (0, -.014, 0), 0xf2f2f2)
        rd.mk("lamp_arm", rd.cylinder(.04, 2.4, (0, 0, 0), 10, axis="x"), galv, col, (x, y, h + 2.2), (0, 0, ang)); lamp_head(col, M, x + ax * 2.5, y + ay * 2.5, h + 2.22, ax, ay, on, tone)
        # pedestrian heads: one for the crossing over the cross street (faces along y), one for the crossing over the main road (along x)
        xs, ys = k; other = "walk" if cross == "green" else "hand"
        for (u, v), yw, st in (((C.U + .75, .8), 0.0 if ys > 0 else math.pi, state), ((.8, C.U + .75), -math.pi / 2 if xs > 0 else math.pi / 2, other)):
            px, py = C.P(u, v); rd.build_walk(col, M, rng, px, py, yw + rng.normal(0, .06), st, pole_h=3.0)
