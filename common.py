"""Shared by training and evaluation: states, dataset loading, image preparation, colour augmentation, scores."""
import csv, glob, os
import cv2, numpy as np, torch, torchvision

STATES = ["none", "approaching", "near", "past"]
NOT_SURE = 4                    # what the model says when a corner is ahead but its distance is not known yet; never a true state
ANSWERS = STATES + ["not sure"]
W, H = 640, 360
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def states_of(d, near_m):
    return np.where(np.isnan(d), 0, np.where(d < 0, 3, np.where(d <= near_m, 2, 1)))


APP_ZOOM = 1.082                # photos from the capture app carry no lens data: iPhone 15 main camera, relative to the rendered lens


def real_rows(folder="data/real_photos"):
    """one row per real photo, farthest first within each <folder>/<corner>/. Joined by file name from
    distance_ground_truth.csv: file, dist_m, camera_height_m, light. dist_m can also be "none" (no corner ahead) or "unmeasured" (corner ahead, distance not measured);
    measurements.csv (only if the phone recorded it): pitch_deg, roll_deg (90 added: 0 = level), moved_m = distance_m, the metres walked since the previous photo, towards the corner.
    Added: corner_id (folder name), path, zoom, state (only where dist_m is a word) and score_group: "level phone" = measured walk without phone readings, else "main"."""
    rows = []; read = lambda f: list(csv.DictReader(open(f, encoding="utf-8-sig", newline="")))
    for f in sorted(glob.glob(os.path.join(folder, "*", "distance_ground_truth.csv"))):
        c = os.path.dirname(f); G = read(f); m = os.path.join(c, "measurements.csv"); M = {r["file"]: r for r in read(m)} if os.path.exists(m) else None
        lost = [r["file"] for r in G if not os.path.exists(os.path.join(c, r["file"])) or (M is not None and r["file"] not in M)]
        if lost:
            print(f"SKIPPED {os.path.basename(c)}: distance_ground_truth.csv lists {len(lost)} photos that are not in the folder or in measurements.csv, first {lost[0]}"); continue
        for r in G:
            r["state"] = {"none": "none", "unmeasured": "approaching"}.get(r["dist_m"], ""); r["dist_m"] = "nan" if r["state"] else r["dist_m"]
        G.sort(key=lambda r: 0 if r["state"] else -float(r["dist_m"]))
        if M and float(M[G[0]["file"]]["distance_m"] or 0):
            raise SystemExit(f"{m}: the farthest photo, {G[0]['file']}, must be the start of the walk (empty distance_m). Was this walk taken backwards?")
        for r in G:
            q = M[r["file"]] if M else {}
            r.update(corner_id=os.path.basename(c), path=os.path.join(c, r["file"]), zoom=APP_ZOOM if M else "", pitch_deg=q.get("pitch_deg", ""), roll_deg=float(q["roll_deg"]) + 90 if M else "",
                     moved_m="" if not M else float(q["distance_m"] or 0), score_group="level phone" if not M and not r["state"] else "main")
        rows += G
    if not rows:
        raise SystemExit(f"no usable <corner>/distance_ground_truth.csv under {folder}")
    return rows


def load(srcs, split, near_m):
    """srcs: one or more dataset folders -> frames, dict of label arrays (nan where there is no junction in range), rows"""
    rows = [dict(r, src=k) for k in srcs for r in csv.DictReader(open(os.path.join(k, "approach.csv"))) if r["split"] == split]
    X = np.zeros((len(rows), H, W, 3), np.uint8)
    for i, r in enumerate(rows):
        X[i] = cv2.resize(cv2.cvtColor(cv2.imread(os.path.join(r["src"], r["image"])), cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)
    num = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows], np.float32)
    roll = np.array([float(r.get("roll_deg") or 0) for r in rows], np.float32)                                 # older renders did not save the roll (0.8 deg sd)
    moved = np.zeros(len(rows), np.float32); d = num("corner_dist_m")                                          # metres walked since the previous frame of the clip
    for i in range(1, len(rows)):
        if (rows[i]["src"], rows[i]["clip"]) == (rows[i - 1]["src"], rows[i - 1]["clip"]):
            moved[i] = float(rows[i]["moved_m"]) if rows[i].get("moved_m") else np.nan_to_num(d[i - 1] - d[i])
    L = dict(y=states_of(num("corner_dist_m"), near_m), d=num("corner_dist_m"), h=num("cam_height_m"), width=num("street_width_m"), far=num("far_kerb_dist_m"), pitch=num("pitch_deg"), roll=roll, moved=moved,
             clip=np.array([f'{r["src"]}|{r["clip"]}' for r in rows]))
    return X, L, rows


def to_tensor(u8):   # (n, H, W, 3) uint8 -> normalised (n, 3, H, W)
    x = torch.from_numpy(u8).float().div(255)
    x = (x - torch.from_numpy(MEAN)) / torch.from_numpy(STD)
    return x.permute(0, 3, 1, 2).contiguous()


def augment(x, mirror=True):
    """x: (n, 3, H, W) in 0..1. Looks only, plus mirroring (off when labels are positions in the picture).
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


def state_from_distance(P, d, near_m):
    """'none' comes from the classifier, the other states from the distance; nan = distance not known -> NOT_SURE"""
    return np.where(P[:, 0] > 0.5, 0, np.where(np.isnan(d), NOT_SURE, np.where(d < 0, 3, np.where(d <= near_m, 2, 1))))


WARN_EARLY_M = 1.0              # safety margin: the estimate can be about 1 m off, and a warning should come early rather than late


def early_warning(P, d, near_m, margin=WARN_EARLY_M):
    """what the walker is told -> (state, distance): the kerb is reported `margin` metres closer than estimated, never below 0 while it is still ahead.
    "past" is not moved forward: it needs the estimate itself to be past the kerb, or it would be said 1 m too soon."""
    ahead = d >= 0
    return state_from_distance(P, np.where(ahead, np.maximum(d - margin, 0), d), near_m), np.where(ahead, np.maximum(d - margin, 0), d)


def crop169(f):
    """centre crop of a taller photo (4:3) to 16:9; the lens axis stays in the middle"""
    h, w = f.shape[:2]; k = round(w * H / W)
    return f if h <= k else f[(h - k) // 2:(h - k) // 2 + k]


def prepare(frames_bgr):
    frames_bgr = [crop169(f) for f in frames_bgr]
    return np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA) for f in frames_bgr])


def f1(pred, true):
    tp = ((pred == 1) & (true == 1)).sum(); fp = ((pred == 1) & (true == 0)).sum(); fn = ((pred == 0) & (true == 1)).sum()
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)
