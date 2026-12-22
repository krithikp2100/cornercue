"""Evaluate an approach model on tape/step-measured real photos.

    python eval_real.py --weights approach_head.pt --photos data/real_steps [--sheet out.png]

Reads <photos>/ground_truth.csv (file, corner_id, steps, dist_m, ...). Rows whose corner_id starts with "mid" are true state "none";
otherwise true state is within_5ft for dist_m <= 1.524, else approaching. Prints per-photo predictions, a confusion matrix,
within-5-ft precision/recall and the distance error.
"""
import argparse, csv, os, sys
import cv2, numpy as np, torch
from train_approach import ApproachNet, predict, STATES

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--photos", default="data/real_steps")
ap.add_argument("--sheet", default="")
ap.add_argument("--near-ft", type=float, default=5.0)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.weights, map_location=dev, weights_only=False)
model = ApproachNet().to(dev); model.load_state_dict(ck["state"])
near = a.near_ft * 0.3048
rows = list(csv.DictReader(open(os.path.join(a.photos, "ground_truth.csv"))))
res, tiles = [], []
for r in rows:
    im = cv2.imread(os.path.join(a.photos, r["file"]))            # cv2 applies the EXIF rotation
    s, pr, d = predict(model, [im], dev)[0]
    dt = float(r["dist_m"])
    ts = "none" if r["corner_id"].startswith("mid") else ("within_5ft" if dt <= near else "approaching")
    res.append((ts, s, dt, d, r["corner_id"].startswith("mid")))
    print(f'{r["file"][-8:-4]} {r["corner_id"][:8]:8s} true {dt:5.2f} m {ts:11s} pred {s:11s} w5={pr[2]:.2f} dist_pred={d:5.1f} m')
    if a.sheet:
        t = cv2.resize(im, (427, 240)); cv2.rectangle(t, (0, 0), (427, 40), (0, 0, 0), -1)
        cv2.putText(t, f'{r["file"][-8:-4]} true {dt:.2f}m {ts}', (4, 16), 0, 0.5, (255, 255, 255), 1)
        cv2.putText(t, f'pred {s} d={d:.1f}m', (4, 34), 0, 0.5, (0, 255, 0) if s == ts else (0, 0, 255), 1)
        tiles.append(t)
print("\nconfusion (true -> pred):", STATES)
for t in ("none", "approaching", "within_5ft"):
    print(f"{t:11s}", [sum(1 for x in res if x[0] == t and x[1] == p) for p in STATES])
tp = sum(x[0] == "within_5ft" and x[1] == "within_5ft" for x in res)
fp = sum(x[0] != "within_5ft" and x[1] == "within_5ft" for x in res)
fn = sum(x[0] == "within_5ft" and x[1] != "within_5ft" for x in res)
print(f"accuracy {np.mean([x[0] == x[1] for x in res]):.3f}  within_5ft: tp {tp} fp {fp} fn {fn}  "
      f"precision {tp / max(tp + fp, 1):.2f} recall {tp / max(tp + fn, 1):.2f}")
e = [abs(x[3] - x[2]) for x in res if not x[4]]
print(f"distance MAE on corner photos: {np.mean(e):.2f} m")
if a.sheet:
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(a.sheet, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
