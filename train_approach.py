"""Approach-to-intersection model: from a 1x-camera frame plus the phone height, say where the walker is relative to the corner
(the cross street's kerb line on the walker's path).

  python train_approach.py --src data/synth_a [data/synth_b ...]

Reads <src>/approach.csv (render/render_dataset.py --approach-dataset). States: none / approaching / near (0 to --near-ft, default 10 ft) / past;
they are derived here from the labelled distance, so changing --near-ft needs no new renders.

Geometry built into the model. A picture fixes distances on the ground only up to scale: distance = height x f(image). The near kerb leaves the
frame in the last ~4 m, so there the corner has to come from the far kerb and the street width:

    corner distance = far-kerb distance - street width

Zoom: a lens z times longer than the rendered one (25 mm equivalent) makes everything look z times closer, so all distances are multiplied by z.
In code the phone height passed to the model is height x zoom. Training crops the frames by random amounts to imitate longer lenses.

Heads (each with its own uncertainty):  far kerb / phone height;  street width;  a direct corner-distance estimate.
One frame: "far - width" and the direct estimate are combined by their uncertainties. Several frames: WidthTracker remembers the width seen
while both kerbs were visible and uses it once the near kerb is gone.

The whole frame (640x360, no crops or shifts: where things sit in the image is the cue) goes through a ResNet18. Val clips are other scenes.
"""
import argparse, csv, os
import cv2, numpy as np, torch, torch.nn as nn, torchvision

STATES = ["none", "approaching", "near", "past"]
SHIFT = 3.5
W, H = 640, 360
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def states_of(d, near_m):
    return np.where(np.isnan(d), 0, np.where(d < 0, 3, np.where(d <= near_m, 2, 1)))


def load(srcs, split, near_m):
    """srcs: one or more dataset folders -> frames, dict of label arrays (nan where there is no junction in range), rows"""
    rows = [dict(r, src=k) for k in srcs for r in csv.DictReader(open(os.path.join(k, "approach.csv"))) if r["split"] == split]
    X = np.zeros((len(rows), H, W, 3), np.uint8)
    for i, r in enumerate(rows):
        X[i] = cv2.resize(cv2.cvtColor(cv2.imread(os.path.join(r["src"], r["image"])), cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)
    num = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows], np.float32)
    L = dict(y=states_of(num("corner_dist_m"), near_m), d=num("corner_dist_m"), h=num("cam_height_m"), width=num("street_width_m"), far=num("far_kerb_dist_m"),
             clip=np.array([f'{r["src"]}|{r["clip"]}' for r in rows]))
    return X, L, rows


def to_tensor(u8):   # (n, H, W, 3) uint8 -> normalised (n, 3, H, W)
    x = torch.from_numpy(u8).float().div(255)
    x = (x - torch.from_numpy(MEAN)) / torch.from_numpy(STD)
    return x.permute(0, 3, 1, 2).contiguous()


def zoom_in(x, z):
    """x: (n, 3, H, W); crop around the image centre by 1/z and resize back: the picture a z times longer lens would take"""
    th = torch.zeros(len(x), 2, 3, device=x.device); th[:, 0, 0] = th[:, 1, 1] = 1 / z
    return nn.functional.grid_sample(x, nn.functional.affine_grid(th, x.shape, align_corners=False), mode="bilinear", padding_mode="border", align_corners=False)


def augment(x, mirror=True):
    """x: (n, 3, H, W) in 0..1. Looks only, plus mirroring: anything that moves the horizon or the kerb would change the distance.
    Strong colour changes are needed: without them the model keyed on the renderer's colours and called real corners 'none'."""
    n, dev = len(x), x.device
    u = lambda lo, hi, c=1: torch.empty(n, c, 1, 1, device=dev).uniform_(lo, hi)
    grey = (x * torch.tensor([0.299, 0.587, 0.114], device=dev).view(1, 3, 1, 1)).sum(1, keepdim=True)
    sat = u(0.2, 1.6) * (u(0, 1) > 0.2)                                          # 20% fully grey
    x = (grey + (x - grey) * sat) * u(0.88, 1.12, 3)                             # saturation, white balance
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * u(0.7, 1.35) + m * u(0.75, 1.25)).clamp(0, 1) ** u(0.8, 1.25)
    if torch.rand(1) < 0.4:                                                      # softness, per batch
        x = torchvision.transforms.functional.gaussian_blur(x, 9, float(torch.empty(1).uniform_(0.4, 1.8)))
    x = x + torch.randn_like(x) * u(0, 0.03)
    f = torch.rand(n, device=dev) < (0.5 if mirror else 0.0); x = torch.where(f.view(-1, 1, 1, 1), x.flip(3), x)
    for i in torch.nonzero(torch.rand(n) < 0.4).flatten().tolist():              # hide a patch: do not depend on one object
        h, w = int(torch.randint(30, 110, (1,))), int(torch.randint(40, 180, (1,))); a, b = int(torch.randint(0, H - h, (1,))), int(torch.randint(0, W - w, (1,)))
        x[i, :, a:a + h, b:b + w] = x[i].mean((1, 2), keepdim=True)
    return x


class ApproachNet(nn.Module):
    """forward(image, phone height in m x zoom relative to the rendered lens) -> dict: logits, far, width, direct (metres) and lv_* = log variances"""
    def __init__(self, pretrained=True):
        super().__init__()
        bb = torchvision.models.resnet18(weights="DEFAULT" if pretrained else None)
        bb.fc = nn.Identity()
        self.bb = bb
        self.geo = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 6))     # log(far/h), log(width/h), direct/h + 3 log variances
        self.register_buffer("lv_shift", torch.zeros(3))     # calibration of the claimed variances, set after training
        self.cls = nn.Sequential(nn.Linear(512 + 5, 64), nn.ReLU(), nn.Linear(64, len(STATES)))

    def forward(self, x, h):
        f = self.bb(x); g = self.geo(f)
        far, width = h * torch.exp(g[:, 0].clamp(-1.5, 4) + 1.9), h * torch.exp(g[:, 1].clamp(-2, 2) + 1.8)     # start near 6.7 h and 6 h
        direct = h * 3 * g[:, 2]
        lv = g[:, 3:].clamp(-7, 4) + self.lv_shift
        geo = far - width
        q = torch.stack([geo / 5, direct / 5, width / 10, far / 15, lv[:, 1] / 4], 1)
        return dict(logits=self.cls(torch.cat([f, q], 1)), far=far, width=width, direct=direct, lv_far=lv[:, 0], lv_width=lv[:, 1], lv_direct=lv[:, 2])


def fuse(o, width=None, var_width=None):
    """corner distance (m) and its variance from one frame's outputs (dict of numpy arrays); pass a remembered width to use instead of this frame's.
    lv_far / lv_width are variances of the LOG quantities, lv_direct is in log m^2."""
    w = o["width"] if width is None else width
    vw = np.exp(o["lv_width"]) * o["width"] ** 2 if var_width is None else var_width
    geo, vg = o["far"] - w, np.exp(o["lv_far"]) * o["far"] ** 2 + vw
    vd = np.exp(o["lv_direct"])
    return (geo / vg + o["direct"] / vd) / (1 / vg + 1 / vd), 1 / (1 / vg + 1 / vd)


class WidthTracker:
    """Remembers the street width over the frames of one approach. Each frame's log-width estimate is weighted by its confidence, so the frames
    in which both kerbs are visible dominate. Errors of neighbouring frames are correlated: the variance never drops below the best single frame / 3."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.sw = self.s = 0.0; self.best = np.inf

    def update(self, width, lv):
        v = float(np.exp(lv)); self.sw += np.log(width) / v; self.s += 1 / v; self.best = min(self.best, v)
        w = float(np.exp(self.sw / self.s)); return w, max(1 / self.s, self.best / 3) * w * w


def track(o, clip, junction=None):
    """distance per frame using the width remembered from earlier frames of the same clip (frames in walking order)"""
    d, wid, T, last = np.zeros(len(clip)), np.zeros(len(clip)), WidthTracker(), None
    for i, c in enumerate(clip):
        if c != last:
            T.reset(); last = c
        if junction is None or junction[i]:
            w, v = T.update(o["width"][i], o["lv_width"][i])
        else:                                  # nothing learned from frames without a junction
            w, v = o["width"][i], np.exp(o["lv_width"][i]) * o["width"][i] ** 2
        d[i] = fuse({k: q[i] for k, q in o.items() if k != "logits"}, w, v)[0]; wid[i] = w
    return d, wid


def state_from_distance(P, d, near_m):
    """'none' comes from the classifier, the other states from the distance"""
    return np.where(P[:, 0] > 0.5, 0, np.where(d < 0, 3, np.where(d <= near_m, 2, 1)))


@torch.no_grad()
def run_model(model, X, h, dev, bs=32):
    """X (n, H, W, 3) RGB uint8, h (n,) metres -> softmax probabilities, dict of numpy outputs"""
    model.eval(); out = []
    for i in range(0, len(X), bs):
        o = model(to_tensor(X[i:i + bs]).to(dev), torch.as_tensor(h[i:i + bs], dtype=torch.float32, device=dev))
        out.append({k: v.float().cpu().numpy() for k, v in o.items()})
    o = {k: np.concatenate([q[k] for q in out]) for k in out[0]}
    e = np.exp(o["logits"] - o["logits"].max(1, keepdims=True))
    return e / e.sum(1, keepdims=True), o


def prepare(frames_bgr):
    return np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA) for f in frames_bgr])


def f1(pred, true):
    tp = ((pred == 1) & (true == 1)).sum(); fp = ((pred == 1) & (true == 0)).sum(); fn = ((pred == 0) & (true == 1)).sum()
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)


def report(P, o, L, near_m):
    y, d = L["y"], L["d"]; J = ~np.isnan(d)
    pred = P.argmax(1); one = fuse(o)[0]; trk, _ = track(o, L["clip"], P[:, 0] < 0.5)
    print("\nconfusion of the classifier (rows = true, cols = predicted):\n               " + " ".join(f"{s[:11]:>11s}" for s in STATES))
    for i, s in enumerate(STATES):
        print(f"{s:14s} " + " ".join(f"{((y == i) & (pred == j)).sum():11d}" for j in range(len(STATES))))
    print(f"\n{'':34s}accuracy        near P / R / F1     distance error (junction frames)")
    for name, st, dist in (("classifier, one frame", pred, None), ("distance, one frame", state_from_distance(P, one, near_m), one), ("distance, remembered width", state_from_distance(P, trk, near_m), trk)):
        pr, rc, f = f1(st == 2, y == 2)
        print(f"{name:34s}{np.mean(st == y):.3f}     {pr:.2f} / {rc:.2f} / {f:.2f}" + ("" if dist is None or not J.any() else f"          {np.abs(dist[J] - d[J]).mean():.2f} m"))
    print("\nby true distance to the corner:   far-kerb err   width err   model's own width sd   corner err one frame / remembered width")
    for lo, hi in ((-3, 0), (0, near_m), (near_m, 4), (4, 6), (6, 10), (10, 25)):
        m = J & (d >= lo) & (d < hi)
        if m.any():
            e = lambda k, t: np.abs(o[k][m] - L[t][m]).mean()
            print(f"  {lo:>5.2f}..{hi:<5.2f} m  n={m.sum():4d}     {e('far', 'far'):6.2f} m    {e('width', 'width'):6.2f} m        {(np.exp(o['lv_width'][m] / 2) * o['width'][m]).mean():6.2f} m"
                  f"              {np.abs(one[m] - d[m]).mean():5.2f} m / {np.abs(trk[m] - d[m]).mean():5.2f} m")


def nll(err, lv):
    return 0.5 * (torch.exp(-lv) * err ** 2 + lv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True, help="one or more dataset folders")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--near-ft", type=float, default=10.0)
    ap.add_argument("--max-zoom", type=float, default=1.2, help="longest imitated lens relative to the rendered 25 mm one (1.2 = 30 mm)")
    ap.add_argument("--height-noise", type=float, default=0.03, help="training noise on the phone height (m): people do not know it exactly")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="approach_geo.pt")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    near_m = a.near_ft * 0.3048
    Xtr, T, _ = load(a.src, "train", near_m); Xva, V, _ = load(a.src, "val", near_m)
    # validation: one fixed random zoom per clip (a walk is filmed with one phone)
    _, k = np.unique(V["clip"], return_inverse=True); zv = np.random.default_rng(5).uniform(1, a.max_zoom, k.max() + 1)[k].astype(np.float32)
    for i, z in enumerate(zv):
        Xva[i] = (zoom_in(torch.from_numpy(Xva[i:i + 1]).float().permute(0, 3, 1, 2), torch.tensor([z]))[0].permute(1, 2, 0) + 0.5).clamp(0, 255).byte().numpy()
    V["h"] = V["h"] * zv
    print(f"train {len(Xtr)} frames {np.bincount(T['y'], minlength=4)} | val {len(Xva)} frames {np.bincount(V['y'], minlength=4)}  (order: {STATES})")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ApproachNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    ce = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 1.0, 1.0], device=dev))
    best, keep = np.inf, None
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(len(Xtr)); tot = 0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            if len(idx) < 2:
                continue
            t = {k: torch.from_numpy(T[k][idx]).to(dev) for k in ("y", "d", "h", "width", "far")}
            z = torch.empty(len(idx), device=dev).uniform_(1, a.max_zoom)
            x = augment(zoom_in(torch.from_numpy(Xtr[idx]).to(dev).float().div(255).permute(0, 3, 1, 2), z))
            x = (x - torch.from_numpy(MEAN).to(dev).view(1, 3, 1, 1)) / torch.from_numpy(STD).to(dev).view(1, 3, 1, 1)
            o = model(x, (t["h"] + a.height_noise * torch.randn_like(t["h"])) * z)
            loss = ce(o["logits"], t["y"]); m = ~torch.isnan(t["d"])
            if m.any():
                loss = loss + 0.5 * (nll(torch.log(o["far"][m]) - torch.log(t["far"][m]), o["lv_far"][m]).mean() + nll(torch.log(o["width"][m]) - torch.log(t["width"][m]), o["lv_width"][m]).mean()
                                     + nll(o["direct"][m] - t["d"][m], o["lv_direct"][m]).mean())
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); tot += loss.item() * len(idx)
        sched.step()
        P, o = run_model(model, Xva, V["h"], dev); J = ~np.isnan(V["d"]); trk, _ = track(o, V["clip"], P[:, 0] < 0.5)
        pr, rc, f = f1(state_from_distance(P, trk, near_m) == 2, V["y"] == 2)
        e1, e2, near = np.abs(fuse(o)[0] - V["d"])[J].mean(), np.abs(trk - V["d"])[J].mean(), J & (V["d"] < 6)
        score = np.abs(trk - V["d"])[near].mean() if near.any() else e2
        print(f"epoch {ep + 1:2d}/{a.epochs}  loss {tot / len(Xtr):6.3f} | val dist err one frame {e1:.2f} m, remembered width {e2:.2f} m (< 6 m: {score:.2f}) | near P {pr:.2f} R {rc:.2f} F1 {f:.2f}", flush=True)
        if score < best:
            best, keep = score, ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, P, o)
    print("\nbest epoch by val distance error within 6 m (picked on the same val set, so slightly optimistic):")
    o, J = keep[2], ~np.isnan(V["d"])                      # claimed variances -> match the squared errors on synthetic val (they come out overconfident)
    ratio = [np.mean((np.log(o["far"][J]) - np.log(V["far"][J])) ** 2 / np.exp(o["lv_far"][J])), np.mean((np.log(o["width"][J]) - np.log(V["width"][J])) ** 2 / np.exp(o["lv_width"][J])),
             np.mean((o["direct"][J] - V["d"][J]) ** 2 / np.exp(o["lv_direct"][J]))]
    print("true / claimed error (sd), far, width, direct:", np.sqrt(ratio).round(2))
    keep[0]["lv_shift"] = torch.tensor(np.log(ratio), dtype=torch.float32); model.load_state_dict(keep[0])
    P, o = run_model(model, Xva, V["h"], dev)
    report(P, o, V, near_m)
    torch.save(dict(state=keep[0], arch="geo2", near_m=near_m, states=STATES, size=(W, H)), a.out)
    print("saved", os.path.abspath(a.out), flush=True)


if __name__ == "__main__":
    main()
