"""Approach-to-intersection model: from one 1x-camera frame, say where the walker is relative to the corner
where the sidewalk meets the cross street.

  python train_approach.py --src walk_signs_approach

Reads <src>/approach.csv (blender_sign_dataset.py --approach-dataset). States (one per frame):
  none         no intersection ahead (mid-block)
  approaching  more than 5 ft before the corner (the cross street's kerb line on the walker's path)
  within_5ft   0 to 5 ft before the corner
  past         already past the kerb line (up to 3 m)
A second head regresses log(distance to the corner + 3.5 m) for frames with an intersection, so the 5 ft decision can also be
taken from the predicted distance and compared with the classifier.

The whole frame (downscaled to 640x360, no crops or shifts: where things sit in the image is the cue) goes through a ResNet18.
Val clips are different scenes from train clips.
"""
import argparse, csv, os
import cv2, numpy as np, torch, torch.nn as nn, torchvision

STATES = ["none", "approaching", "within_5ft", "past"]
SHIFT = 3.5
W, H = 640, 360
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def load(src, split):
    rows = [r for r in csv.DictReader(open(os.path.join(src, "approach.csv"))) if r["split"] == split]
    X = np.zeros((len(rows), H, W, 3), np.uint8)
    for i, r in enumerate(rows):
        X[i] = cv2.resize(cv2.cvtColor(cv2.imread(os.path.join(src, r["image"])), cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)
    y = np.array([STATES.index(r["state"]) for r in rows])
    d = np.array([float(r["corner_dist_m"]) if r["corner_dist_m"] else np.nan for r in rows], np.float32)
    return X, y, d, rows


def to_tensor(u8):   # (n, H, W, 3) uint8 -> normalised (n, 3, H, W)
    x = torch.from_numpy(u8).float().div(255)
    x = (x - torch.from_numpy(MEAN)) / torch.from_numpy(STD)
    return x.permute(0, 3, 1, 2).contiguous()


class ApproachNet(nn.Module):
    def __init__(self):
        super().__init__()
        bb = torchvision.models.resnet18(weights="DEFAULT")
        bb.fc = nn.Identity()
        self.bb = bb
        self.cls = nn.Linear(512, len(STATES))
        self.reg = nn.Linear(512, 1)

    def forward(self, x):
        f = self.bb(x)
        return self.cls(f), self.reg(f).squeeze(1)


@torch.no_grad()
def predict(model, frames_bgr, device="cuda"):
    """list of BGR frames -> list of (state, probs, distance_to_corner_m)"""
    model.eval()
    u8 = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA) for f in frames_bgr])
    lg, rg = model(to_tensor(u8).to(device))
    p = lg.softmax(1).cpu().numpy()
    return [(STATES[int(i)], q, float(np.exp(r) - SHIFT)) for i, q, r in zip(p.argmax(1), p, rg.cpu().numpy())]


def run_eval(model, X, dev, bs=32):
    model.eval(); P, R = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            lg, rg = model(to_tensor(X[i:i + bs]).to(dev))
            P.append(lg.softmax(1).cpu().numpy()); R.append(rg.cpu().numpy())
    return np.concatenate(P), np.exp(np.concatenate(R)) - SHIFT


def f1(pred, true):
    tp = ((pred == 1) & (true == 1)).sum(); fp = ((pred == 1) & (true == 0)).sum(); fn = ((pred == 0) & (true == 1)).sum()
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)


def report(P, Rd, y, d, near_m):
    pred = P.argmax(1)
    print("\nconfusion (rows = true, cols = predicted):")
    print("               " + " ".join(f"{s[:11]:>11s}" for s in STATES))
    for i, s in enumerate(STATES):
        print(f"{s:14s} " + " ".join(f"{((y == i) & (pred == j)).sum():11d}" for j in range(len(STATES))))
    print(f"\naccuracy {np.mean(pred == y):.3f}")
    w = STATES.index("within_5ft")
    pr, rc, f = f1(pred == w, y == w)
    print(f"within_5ft by classifier:  precision {pr:.3f}  recall {rc:.3f}  F1 {f:.3f}")
    inter = ~np.isnan(d)
    rd_pred = np.zeros(len(y), bool); rd_pred[inter] = (Rd[inter] >= 0) & (Rd[inter] <= near_m)
    pr2, rc2, f2 = f1(rd_pred, y == w)
    print(f"within_5ft by regressed distance (0 <= d <= {near_m:.2f} m):  precision {pr2:.3f}  recall {rc2:.3f}  F1 {f2:.3f}")
    print("\nwhere the classifier says 'within_5ft', by true distance to the corner:")
    bins = [(-3, 0), (0, 0.76), (0.76, near_m), (near_m, 2.5), (2.5, 4), (4, 6), (6, 10), (10, 25)]
    for lo, hi in bins:
        m = inter & (d >= lo) & (d < hi)
        if m.sum():
            print(f"  {lo:>5.2f}..{hi:<5.2f} m  n={m.sum():4d}  says within_5ft {np.mean(pred[m] == w):.2f}   regression error "
                  f"mean |d_pred - d| {np.mean(np.abs(Rd[m] - d[m])):.2f} m")
    m = ~inter
    print(f"  no intersection   n={m.sum():4d}  says within_5ft {np.mean(pred[m] == w):.2f}   says none {np.mean(pred[m] == 0):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="walk_signs_approach")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--near-ft", type=float, default=5.0)
    ap.add_argument("--out", default="approach_head.pt")
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    Xtr, ytr, dtr, _ = load(a.src, "train"); Xva, yva, dva, _ = load(a.src, "val")
    near_m = a.near_ft * 0.3048
    print(f"train {len(ytr)} frames {np.bincount(ytr, minlength=4)} | val {len(yva)} frames {np.bincount(yva, minlength=4)}  (order: {STATES})")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ApproachNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    wts = torch.tensor([1.0, 1.0, 2.0, 1.0], device=dev)
    ce, sl1 = nn.CrossEntropyLoss(weight=wts), nn.SmoothL1Loss(beta=0.1)
    ttr = torch.from_numpy(np.where(np.isnan(dtr), 0, np.log(np.maximum(dtr + SHIFT, 0.3)))).float()
    mtr = torch.from_numpy(~np.isnan(dtr))
    best, best_state = -1, None
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(len(ytr)); tot = 0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            x = to_tensor(Xtr[idx]).to(dev)
            x = x * torch.empty(len(idx), 1, 1, 1, device=dev).uniform_(0.85, 1.15) + torch.empty(len(idx), 1, 1, 1, device=dev).uniform_(-0.15, 0.15)
            lg, rg = model(x)
            y = torch.from_numpy(ytr[idx]).to(dev); m = mtr[idx].to(dev)
            loss = ce(lg, y) + 0.5 * (sl1(rg[m], ttr[idx].to(dev)[m]) if m.any() else 0.0)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        sched.step()
        P, Rd = run_eval(model, Xva, dev)
        pr, rc, f = f1(P.argmax(1) == 2, yva == 2)
        print(f"epoch {ep + 1:2d}/{a.epochs}  train loss {tot / len(ytr):.3f} | val acc {np.mean(P.argmax(1) == yva):.3f}  within_5ft P {pr:.2f} R {rc:.2f} F1 {f:.2f}")
        if f > best:
            best, best_state, bestP, bestR = f, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, P, Rd
    print("\nbest epoch by val within_5ft F1 (picked on the same val set, so slightly optimistic):")
    report(bestP, bestR, yva, dva, near_m)
    torch.save(dict(state=best_state, states=STATES, shift=SHIFT, size=(W, H)), a.out)
    print("saved", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
