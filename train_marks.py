"""Marks model: find the kerbs in the picture, compute the distance with geometry, and follow it with the phone's motion tracking.

  python train_marks.py --src data/synth_v3/part* data/synth_v4/part*

Marks, all on the walker's line straight ahead: the horizon, the far kerb, and the near kerb while it is in the frame. The angle of a kerb mark
below the horizon gives the ground distance to that kerb:  distance = phone height / tan(angle).  Lens zoom only enters there.
The horizon comes from the phone's pitch and roll if they are known, otherwise from the horizon mark.

Following the walk (follow): the distance is carried from photo to photo by the metres moved and corrected by every clear view of the near kerb,
trusting close views most. So the last ~2 m, where the near kerb is below the frame, no longer depend on the far kerb. Only a walk that has not
yet shown its near kerb falls back on far kerb - guessed street width. Without movement data, walk() is used (far kerb - remembered width).

The mark positions are computed from the camera data in approach.csv.
"""
import argparse, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from common import H, MEAN, STD, STATES, W, augment, f1, load, prepare, state_from_distance, to_tensor

F0 = 25.0 / 36.0 * W            # focal length of the rendered camera in pixels at 640x360
S = 4                           # heatmap cell in pixels
HORIZON, FAR, NEAR = 0, 1, 2


def true_marks(rows):
    """(n, 3, 2) pixel x, y at 640x360; nan = no such mark. Without a roll_deg column the roll counts as 0 (it was 0.8 deg sd: about 1 px)."""
    M = np.full((len(rows), 3, 2), np.nan, np.float32)
    for i, r in enumerate(rows):
        a, y, h = np.radians(90 + float(r["pitch_deg"])), np.radians(float(r["heading_deg"])), float(r["cam_height_m"])
        Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
        b = np.radians(float(r.get("roll_deg") or 0)); Rx = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]) @ Rx
        pts = [(0.0, 1.0, 0.0)] + [(0.0, float(r[k]), -h) if r[k] and float(r[k]) > 0.3 else None for k in ("far_kerb_dist_m", "corner_dist_m")]
        for j, v in enumerate(pts):
            if v is not None:
                c = (Rz @ Rx).T @ np.array(v)
                if c[2] < -1e-6:
                    M[i, j] = W / 2 - F0 * c[0] / c[2], H / 2 + F0 * c[1] / c[2]
    return M


def ground_distance(horizon, kerb, h, zoom):
    """metres along the ground from the angle between two pixels (n, 2); inf if the kerb mark is not below the horizon"""
    ray = lambda p: np.concatenate([p - np.array([W / 2, H / 2]), np.broadcast_to(F0 * np.asarray(zoom, float).reshape(-1, 1), (len(p), 1))], 1)
    a, b = ray(horizon), ray(kerb)
    ang = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))
    return np.where(kerb[:, 1] > horizon[:, 1] + 0.5, h / np.tan(np.maximum(ang, 1e-4)), np.inf)


def sensor_distance(kerb, pitch, roll, h, zoom):
    """metres along the ground to the pixels (n, 2), from pitch (deg above level) and roll (deg) instead of a horizon mark; inf if not below the horizon"""
    a, b = np.radians(90 + np.asarray(pitch, float)), np.radians(np.asarray(roll, float)); f = F0 * np.asarray(zoom, float)
    x, y, z = kerb[:, 0] - W / 2, -(kerb[:, 1] - H / 2), -f                                                  # ray in the camera frame: x right, y up, z back
    fwd, up = np.cos(a) * y - np.sin(a) * z, np.sin(a) * y + np.cos(a) * z                                   # undo the pitch ...
    side, up = np.cos(b) * x + np.sin(b) * up, -np.sin(b) * x + np.cos(b) * up                               # ... and the roll
    return np.where(up < -1e-3 * f, h * np.hypot(side, fwd) / np.maximum(-up, 1e-6), np.inf)


class MarksNet(nn.Module):
    def __init__(self, pretrained=True, c=96):
        super().__init__()
        self.bb = torchvision.models.resnet18(weights="DEFAULT" if pretrained else None); self.bb.fc = nn.Identity()
        self.lat = nn.ModuleList([nn.Conv2d(k, c, 1) for k in (64, 128, 256, 512)])
        self.mix = nn.ModuleList([nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU()) for _ in range(3)])
        self.out = nn.Conv2d(c, 3, 1)
        self.glob = nn.Linear(512, 3)           # corner ahead, near kerb in the frame, log(street width / (height x zoom))

    def forward(self, x):
        b = self.bb; x = b.maxpool(b.relu(b.bn1(b.conv1(x)))); fs = []
        for l in (b.layer1, b.layer2, b.layer3, b.layer4):
            x = l(x); fs.append(x)
        p = self.lat[3](fs[3])
        for i in (2, 1, 0):
            p = self.mix[i](self.lat[i](fs[i]) + F.interpolate(p, size=fs[i].shape[-2:], mode="bilinear", align_corners=False))
        return self.out(p), self.glob(fs[3].mean((2, 3)))


class Combined(nn.Module):
    """several training runs used as one model: mean of their heatmap probabilities and of their confidences"""
    def __init__(self, models):
        super().__init__(); self.models = nn.ModuleList(models)

    def forward(self, x):
        out = [m(x) for m in self.models]
        if len(out) == 1:
            return out[0]
        hm = torch.stack([h.float().flatten(2).softmax(2) for h, _ in out]).mean(0).clamp_min(1e-12).log().view_as(out[0][0])
        g = torch.stack([v.float() for _, v in out]); p = g[..., :2].sigmoid().mean(0).clamp(1e-6, 1 - 1e-6)
        return hm, torch.cat([torch.logit(p), g[..., 2:].mean(0)], 1)


def load_model(paths, dev):
    """one or more weights files -> (model, near threshold in metres)"""
    cks = [torch.load(p, map_location=dev, weights_only=False) for p in paths]; nets = [MarksNet(False) for _ in cks]
    for n, c in zip(nets, cks):
        n.load_state_dict(c["state"])
    assert len({c["near_m"] for c in cks}) == 1, "the weights were trained with different near thresholds"
    return Combined(nets).to(dev), cks[0]["near_m"]


def grid(dev):
    return torch.arange(W // S, device=dev) * S + (S - 1) / 2, torch.arange(H // S, device=dev) * S + (S - 1) / 2


def decode(hm):
    """heatmap logits (n, 3, h, w) -> positions (n, 3, 2) and vertical spread (n, 3), in pixels: mean of the peak's surroundings"""
    n, k, h, w = hm.shape; gx, gy = grid(hm.device); p = hm.float().flatten(2).softmax(2); i = p.argmax(2)
    near = (((gx.view(1, 1, 1, w) - gx[i % w][..., None, None]).abs() <= 6 * S) & ((gy.view(1, 1, h, 1) - gy[i // w][..., None, None]).abs() <= 3 * S)).float()
    q = p.view(n, k, h, w); ql = q * near; ql = ql / ql.sum((2, 3), keepdim=True)
    x, y = (ql.sum(2) * gx).sum(2), (ql.sum(3) * gy).sum(2)
    sd = ((q.sum(3) * (gy.view(1, 1, h) - y[..., None]) ** 2).sum(2)).sqrt()      # over the whole map: a second candidate elsewhere widens it
    return torch.stack([x, y], 2), sd


@torch.no_grad()
def run_marks(model, X, h, zoom, dev, bs=32, pitch=None, roll=None):
    """X (n, H, W, 3) RGB uint8; h metres; zoom relative to the rendered lens; pitch, roll: phone sensor, degrees (None or nan: use the horizon mark) -> dict of numpy arrays"""
    model.eval(); P, D, G = [], [], []
    for i in range(0, len(X), bs):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            hm, g = model(to_tensor(X[i:i + bs]).to(dev))
        p, s = decode(hm); P.append(p.cpu().numpy()); D.append(s.cpu().numpy()); G.append(g.float().cpu().numpy())
    P, D, G = np.concatenate(P).astype(float), np.concatenate(D), np.concatenate(G)
    far, near = (ground_distance(P[:, HORIZON], P[:, j], h, zoom) for j in (FAR, NEAR))
    if pitch is not None:
        far, near = (np.where(np.isnan(pitch), q, sensor_distance(P[:, j], pitch, roll, h, zoom)) for q, j in ((far, FAR), (near, NEAR)))
    sig = lambda v: 1 / (1 + np.exp(-v))
    gap = np.maximum(P[:, FAR, 1] - P[:, HORIZON, 1], 1.0)
    return dict(marks=P, spread=D, corner=sig(G[:, 0]), near_seen=sig(G[:, 1]), guess=np.exp(G[:, 2]) * h * zoom, h=np.broadcast_to(h, len(X)), px=1 / (F0 * np.broadcast_to(zoom, len(X))), far=np.minimum(far, 200.0), near=np.minimum(near, 200.0),
                far_rel=np.hypot(D[:, FAR], 1.0) / gap)


def walk(o, clip, remember=True):
    """corner distance and street width per frame, frames in walking order. Width is measured only where both kerbs are marked."""
    n = len(clip); d, wid, measured = np.zeros(n), np.zeros(n), np.zeros(n, bool); last, sw, s = None, 0.0, 0.0
    for i, c in enumerate(clip):
        if c != last or not remember:
            last, sw, s = c, 0.0, 0.0
        seen = o["corner"][i] > 0.5 and o["near_seen"][i] > 0.5; w = o["far"][i] - o["near"][i]
        if seen and 3 < w < 30:
            v = (o["far"][i] * o["far_rel"][i] / w) ** 2; sw += np.log(w) / v; s += 1 / v
        wid[i], measured[i] = (np.exp(sw / s), True) if s else (o["guess"][i], False)
        d[i] = o["near"][i] if seen else o["far"][i] - wid[i]
    return d, wid, measured


ANGLE_SD = np.radians(0.7)       # pitch sensor and mark placement together
MOVE_SD, STEP_SD = 0.03, 0.03    # motion tracking: share of the metres moved, plus metres per photo


def follow(o, clip, moved):
    """corner distance and its sd per frame, frames in walking order; moved = metres walked since the previous frame.
    One-dimensional Kalman filter: predict with the movement, correct with the near kerb."""
    n = len(clip); d, sd = np.zeros(n), np.zeros(n); last, x, v, seen_near = None, 0.0, np.inf, False
    dist_sd = lambda q, h, px: (q * q + h * h) / h * np.hypot(ANGLE_SD, px)                                   # the same angle error costs far more at a distance
    for i, c in enumerate(clip):
        if c != last:
            last, x, v, seen_near = c, 0.0, np.inf, False
        else:
            x -= moved[i]; v += (MOVE_SD * moved[i]) ** 2 + STEP_SD ** 2
        ahead = o["corner"][i] > 0.5; h = o["h"][i]
        if ahead and o["near_seen"][i] > 0.5 and o["near"][i] < 60:
            z, r = o["near"][i], dist_sd(o["near"][i], h, o["spread"][i, NEAR] * o["px"][i]) ** 2
            if not seen_near:
                x, v, seen_near = z, r, True                                                                  # first clear view replaces any guess
            else:
                k = v / (v + r); x += k * (z - x); v *= 1 - k
        elif not seen_near and ahead:                                                                         # near kerb never seen: far kerb - guessed width
            z, r = o["far"][i] - o["guess"][i], dist_sd(min(o["far"][i], 60.0), h, o["spread"][i, FAR] * o["px"][i]) ** 2 + (0.2 * o["guess"][i]) ** 2
            k = v / (v + r) if np.isfinite(v) else 1.0; x += k * (z - x); v = r if k == 1.0 else v * (1 - k)
        d[i], sd[i] = x, np.sqrt(v)
    return d, sd


def report(o, L, near_m, moved=None):
    y, d = L["y"], L["d"]; J = ~np.isnan(d); none = 1 - o["corner"][:, None]
    A = {"one photo": walk(o, L["clip"], False), "remembered width": walk(o, L["clip"])}
    if moved is not None:
        A["motion tracking"] = (follow(o, L["clip"], moved)[0], *A["remembered width"][1:])
    for k, (t, _, _) in A.items():
        st = state_from_distance(none, t, near_m); pr, rc, f = f1(st == 2, y == 2)
        print(f"{k:18s} correct {np.mean(st == y):.3f}   near P {pr:.2f} R {rc:.2f} F1 {f:.2f}   distance error {np.abs(t - d)[J].mean():.2f} m")
    t, w, ms = A[list(A)[-1]]
    print("by true distance:        far-kerb err   width err (share measured)   corner err")
    for lo, hi in ((-3, 0), (0, near_m), (near_m, 6), (6, 10), (10, 25)):
        m = J & (d >= lo) & (d < hi)
        if m.any():
            print(f"  {lo:>5.2f}..{hi:<5.2f} m n={m.sum():4d}   {np.abs(o['far'] - L['far'])[m].mean():5.2f} m      {np.abs(w - L['width'])[m].mean():5.2f} m ({ms[m].mean():.2f})            {np.abs(t - d)[m].mean():5.2f} m")


def sensors(L, seed=7):
    """what the phone would report for these frames: a fixed error per walk plus a small one per photo -> pitch, roll (deg), metres moved"""
    g = np.random.default_rng(seed); _, k = np.unique(L["clip"], return_inverse=True); n, m = len(k), k.max() + 1
    noisy = lambda v, walk_sd, photo_sd: v + g.normal(0, walk_sd, m)[k] + g.normal(0, photo_sd, n)
    first = np.r_[True, k[1:] != k[:-1]]
    return noisy(L["pitch"], 0.4, 0.3), noisy(L["roll"], 0.4, 0.3), np.where(first, 0, L["moved"] * (1 + g.normal(0, 0.02, m)[k]) + g.normal(0, 0.02, n))


def warp(x, M, zmax):
    """random lens length, roll, tilt-like shift and mirroring. Images and marks move together, so the marks stay true."""
    n, dev = len(x), x.device; u = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
    z, a, tx, ty = torch.exp(u(np.log(0.95), np.log(zmax))), torch.deg2rad(u(-2.5, 2.5)), u(-40, 40), u(-35, 35)
    fl = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0); C, Sn = torch.cos(a), torch.sin(a)
    A = torch.stack([torch.stack([C / z * fl, -Sn / z], 1), torch.stack([Sn / z * fl, C / z], 1)], 1)          # output pixel (from centre) -> input pixel
    t = torch.stack([tx, ty], 1); hw = torch.tensor([W / 2, H / 2], device=dev)
    th = torch.cat([A * hw.view(1, 1, 2) / hw.view(1, 2, 1), (t / hw)[..., None]], 2)
    y = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    return y, torch.einsum("nij,nkj->nki", torch.linalg.inv(A), M - hw - t[:, None]) + hw, z


def in_frame(M):
    return (M[..., 0] >= 0) & (M[..., 0] < W) & (M[..., 1] >= 0) & (M[..., 1] < H - 2)                          # nan -> False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--near-ft", type=float, default=10.0)
    ap.add_argument("--max-zoom", type=float, default=1.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="marks.pt")
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); near_m = a.near_ft * 0.3048
    Xtr, T, Rt = load(a.src, "train", near_m); Xva, V, Rv = load(a.src, "val", near_m); Mtr = true_marks(Rt)
    m = true_marks(Rv); J = ~np.isnan(V["d"]); one = np.ones(J.sum())                                           # the geometry must give back the labelled distance
    e = np.abs(ground_distance(m[J, HORIZON].astype(float), m[J, FAR].astype(float), V["h"][J], one) - V["far"][J]).max(); assert e < 0.05, e
    e2 = np.abs(sensor_distance(m[J, FAR].astype(float), V["pitch"][J], V["roll"][J], V["h"][J], one) - V["far"][J]).max(); assert e2 < 0.05, e2
    pitch, roll, moved = sensors(V)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; model = MarksNet().to(dev); gx, gy = grid(dev)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    mean, std = (torch.from_numpy(v).to(dev).view(1, 3, 1, 1) for v in (MEAN, STD)); best, keep = np.inf, None
    print(f"train {len(Xtr)} frames | val {len(Xva)} frames | geometry check: max error {max(e, e2):.3f} m", flush=True)
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(len(Xtr)); tot = 0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            if len(idx) < 2:
                continue
            x, M, z = warp(torch.from_numpy(Xtr[idx]).to(dev).float().div(255).permute(0, 3, 1, 2), torch.from_numpy(Mtr[idx]).to(dev), a.max_zoom)
            x = augment(x, mirror=False)
            ok = in_frame(M); corner = torch.from_numpy(~np.isnan(T["d"][idx])).to(dev); hz = torch.from_numpy(T["h"][idx]).to(dev) * z; wt = torch.from_numpy(T["width"][idx]).to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                hm, g = model((x - mean) / std)
            hm, g = hm.float(), g.float(); Mz = torch.nan_to_num(M)
            tgt = torch.exp(-0.5 * (((gx.view(1, 1, 1, -1) - Mz[..., 0, None, None]) / (3 * S)) ** 2 + ((gy.view(1, 1, -1, 1) - Mz[..., 1, None, None]) / (1.2 * S)) ** 2)).flatten(2)
            tgt = tgt / tgt.sum(2, keepdim=True).clamp_min(1e-9); lp = hm.flatten(2).log_softmax(2)
            loss = -(tgt * lp).sum(2)[ok].mean()
            ey = (lp.exp().view_as(hm).sum(3) * gy).sum(2); loss = loss + 0.05 * F.smooth_l1_loss(ey[ok], Mz[..., 1][ok])
            loss = loss + F.binary_cross_entropy_with_logits(g[:, 0], corner.float())
            if corner.any():
                loss = loss + F.binary_cross_entropy_with_logits(g[corner, 1], ok[corner, NEAR].float()) + F.smooth_l1_loss(g[corner, 2], torch.log(wt[corner] / hz[corner]), beta=0.1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); tot += loss.item() * len(idx)
        sched.step()
        o = run_marks(model, Xva, V["h"], np.ones(len(Xva)), dev, pitch=pitch, roll=roll); t = follow(o, V["clip"], moved)[0]; k = J & (V["d"] < 6); score = np.abs(t - V["d"])[k].mean()
        px = np.abs(o["marks"][..., 1] - m[..., 1])
        print(f"epoch {ep + 1:2d}/{a.epochs} loss {tot / len(Xtr):6.3f} | val mark error px: horizon {px[in_frame(torch.from_numpy(m)).numpy()[:, 0], 0].mean():.2f} far {np.nanmean(px[:, 1]):.2f} near {px[in_frame(torch.from_numpy(m)).numpy()[:, 2], 2].mean():.2f}"
              f" | corner err < 6 m {score:.2f} m, all {np.abs(t - V['d'])[J].mean():.2f} m | corner-ahead correct {np.mean((o['corner'] > 0.5) == J):.3f}", flush=True)
        if score < best:
            best, keep = score, ({k_: v.detach().cpu().clone() for k_, v in model.state_dict().items()}, o)
    print("\nbest epoch by val corner error within 6 m (same val set, so slightly optimistic):"); report(keep[1], V, near_m, moved)
    torch.save(dict(state=keep[0], arch="marks1", near_m=near_m, states=STATES), a.out); print("saved", os.path.abspath(a.out), flush=True)


if __name__ == "__main__":
    main()
