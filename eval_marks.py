"""Score a marks model (train_marks.py) on the measured real photos and draw its marks.

    python eval_marks.py --weights marks.pt [--photos data/real_steps] [--sheet out.jpg]
"""
import argparse, csv, os
import cv2, numpy as np, torch
from train_approach import STATES, prepare, state_from_distance
from train_marks import MarksNet, run_marks, walk
from zoom import zoom_of

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True); ap.add_argument("--photos", default="data/real_steps"); ap.add_argument("--sheet", default="")
ap.add_argument("--zoom", type=float, default=0.0, help="lens relative to the rendered camera; default: read from each photo")
a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.weights, map_location=dev, weights_only=False); near = ck["near_m"]
model = MarksNet(False).to(dev); model.load_state_dict(ck["state"])
rows = list(csv.DictReader(open(os.path.join(a.photos, "ground_truth.csv")))); rows.sort(key=lambda r: (r["corner_id"], -float(r["dist_m"])))
paths = [os.path.join(a.photos, r["file"]) for r in rows]; ims = [cv2.imread(p) for p in paths]
h = np.array([float(r["camera_height_m"]) for r in rows]); z = np.array([a.zoom or zoom_of(p) for p in paths])
mid = np.array([r["corner_id"].startswith("mid") for r in rows]); d = np.array([float(r["dist_m"]) for r in rows])
true = np.array([STATES.index(r["state"]) if r["state"] else 0 if m else 2 if x <= near else 1 for r, m, x in zip(rows, mid, d)])
o = run_marks(model, prepare(ims), h, z, dev); clip = [r["corner_id"] for r in rows]; none = 1 - o["corner"][:, None]
one, trk = walk(o, clip, False), walk(o, clip); st = state_from_distance(none, trk[0], near)
print(f"phone height {h.min():.2f} m, zoom x{z.min():.3f}\nphoto  true                  | corner ahead  near kerb seen | far kerb  near kerb | street width  | corner: one photo  remembered width -> state")
for i, r in enumerate(rows):
    print(f'{r["file"][-8:-4]}  {d[i]:5.2f} m {STATES[true[i]]:11s}  |    {o["corner"][i]:.2f}          {o["near_seen"][i]:.2f}      | {o["far"][i]:5.1f} m   {o["near"][i]:5.1f} m  | {trk[1][i]:5.1f} m {"measured" if trk[2][i] else "guessed "} | {one[0][i]:6.1f} m  {trk[0][i]:10.1f} m -> {STATES[st[i]]}{"" if st[i] == true[i] else "  WRONG"}')
for name, t in (("one photo", one[0]), ("remembered width", trk[0])):
    s = state_from_distance(none, t, near); hit = lambda p, q: int(((s == 2) == p)[(true == 2) == q].sum()); e = np.abs(t - d)[~mid]
    print(f"{name}: correct {(s == true).sum()}/{len(rows)}  near caught {hit(True, True)}/{(true == 2).sum()}  false near {hit(True, False)}  corner missed {((s == 0) & (true != 0)).sum()}  distance error {e.mean():.2f} m, within 6 m {e[d[~mid] <= 6].mean():.2f} m")
if a.sheet:
    T = []
    for i, r in enumerate(rows):
        t = cv2.resize(ims[i], (640, 360), interpolation=cv2.INTER_AREA)
        for j, c in enumerate(((255, 0, 255), (0, 0, 255), (255, 160, 0))):
            if j == 0 or (o["corner"][i] > 0.5 and (j == 1 or o["near_seen"][i] > 0.5)):
                x, y = o["marks"][i, j]; cv2.line(t, (int(x) - 60, round(y)), (int(x) + 60, round(y)), c, 2); cv2.circle(t, (int(x), round(y)), 4, c, -1)
        bar = np.zeros((52, 640, 3), np.uint8); col = (0, 255, 0) if st[i] == true[i] else (60, 60, 255)
        cv2.putText(bar, f'{r["file"][-8:-4]} ' + (f"true {d[i]:.2f} m " if not mid[i] else "") + STATES[true[i]], (6, 20), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, f"model: {STATES[st[i]]}" + (f"  corner {trk[0][i]:.1f} m  far {o['far'][i]:.1f} m  width {trk[1][i]:.1f} m" if st[i] else ""), (6, 43), 0, 0.6, col, 1, cv2.LINE_AA); T.append(np.vstack([bar, t]))
    while len(T) % 4: T.append(T[0] * 0)
    cv2.imwrite(a.sheet, np.vstack([np.hstack(T[i:i + 4]) for i in range(0, len(T), 4)]), [1, 88])
