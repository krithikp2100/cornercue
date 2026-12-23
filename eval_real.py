"""Evaluate an approach model on tape/step-measured real photos.

    python eval_real.py --weights approach_geo.pt --photos data/real_steps [--sheet out.png] [--height 1.72]

Reads <photos>/ground_truth.csv (file, corner_id, steps, dist_m, camera_height_m, ...). Rows whose corner_id starts with "mid" are true state
"none" and their dist_m is only the spacing between photos; a non-empty `state` column overrides that (junction visible ahead, distance not
measured). Otherwise the true state is near for dist_m <= the threshold the model was trained with (or --near-ft), else approaching. The phone height comes from the csv unless --height is given.
Scores three answers: the classifier, the distance from each photo alone, and the distance with the street width remembered while walking
towards the corner (photos of one corner in order of decreasing distance).
"""
import argparse, csv, os, sys
import cv2, numpy as np, torch
from zoom import zoom_of
from train_approach import ApproachNet, STATES, fuse, prepare, run_model, state_from_distance, track


ap = argparse.ArgumentParser()
ap.add_argument("--zoom", type=float, default=0.0, help="lens relative to the rendered camera; default: read from each photo")
ap.add_argument("--weights", required=True)
ap.add_argument("--photos", default="data/real_steps")
ap.add_argument("--sheet", default="")
ap.add_argument("--height", type=float, default=0.0, help="phone height (m) for all photos; default: camera_height_m of each row")
ap.add_argument("--near-ft", type=float, default=0.0, help="default: the threshold stored in the weights")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.weights, map_location=dev, weights_only=False)
if ck.get("arch") != "geo2":
    sys.exit("These weights are from an older version of the model and cannot be scored by this script.")
model = ApproachNet(pretrained=False).to(dev); model.load_state_dict(ck["state"])
near = a.near_ft * 0.3048 or ck["near_m"]
rows = list(csv.DictReader(open(os.path.join(a.photos, "ground_truth.csv"))))
rows.sort(key=lambda r: (r["corner_id"], -float(r["dist_m"])))                # walking order
ims = [cv2.imread(os.path.join(a.photos, r["file"])) for r in rows]           # cv2 applies the EXIF rotation
h = np.array([a.height or float(r["camera_height_m"]) for r in rows], np.float32)
zoom = np.array([a.zoom or zoom_of(os.path.join(a.photos, r["file"])) for r in rows], np.float32)
print(f"phone height {h.min():.2f}-{h.max():.2f} m, zoom x{zoom.min():.3f}-{zoom.max():.3f}")
P, o = run_model(model, prepare(ims), h * zoom, dev)
mid = np.array([r["corner_id"].startswith("mid") for r in rows]); dt = np.array([float(r["dist_m"]) for r in rows])
true = np.where(mid, 0, np.where(dt <= near, 2, 1))
true = np.array([STATES.index(r["state"]) if r.get("state") else t for r, t in zip(rows, true)])
one = fuse(o)[0]; trk, wid = track(o, [r["corner_id"] for r in rows], P[:, 0] < 0.5)
print("photo  corner    true                 | classifier   | far kerb  width (+- sd)  | corner: one photo  remembered width")
for i, r in enumerate(rows):
    print(f'{r["file"][-8:-4]}   {r["corner_id"][:8]:8s} {dt[i]:5.2f} m {STATES[true[i]]:11s} | {STATES[P[i].argmax()]:11s}  | {o["far"][i]:5.1f} m  {o["width"][i]:5.1f} +- {np.exp(o["lv_width"][i] / 2) * o["width"][i]:3.1f} m | {one[i]:6.1f} m  {trk[i]:12.1f} m (width {wid[i]:.1f})')
for name, st, d in (("classifier", P.argmax(1), None), ("distance, one photo", state_from_distance(P, one, near), one), ("distance, remembered width", state_from_distance(P, trk, near), trk)):
    tp, fp, fn = ((st == 2) & (true == 2)).sum(), ((st == 2) & (true != 2)).sum(), ((st != 2) & (true == 2)).sum()
    print(f"\n{name}: accuracy {np.mean(st == true):.3f}   near (<= {near / 0.3048:.0f} ft) precision {tp / max(tp + fp, 1):.2f} recall {tp / max(tp + fn, 1):.2f} (tp {tp} fp {fp} fn {fn})"
          + ("" if d is None else f"   distance error {np.abs(d - dt)[~mid].mean():.2f} m, within 6 m {np.abs(d - dt)[~mid & (dt <= 6)].mean():.2f} m"))
    for t in range(3):
        print(f"   {STATES[t]:11s} ->", dict((STATES[q], int(((true == t) & (st == q)).sum())) for q in range(4)))
if a.sheet:
    tiles, st = [], state_from_distance(P, trk, near)
    for i, r in enumerate(rows):
        t = cv2.resize(ims[i], (427, 240)); cv2.rectangle(t, (0, 0), (427, 40), (0, 0, 0), -1)
        cv2.putText(t, f'{r["file"][-8:-4]} true {dt[i]:.2f}m {STATES[true[i]]}', (4, 16), 0, 0.5, (255, 255, 255), 1)
        cv2.putText(t, f'pred {STATES[st[i]]} d={trk[i]:.1f}m w={wid[i]:.1f}m', (4, 34), 0, 0.5, (0, 255, 0) if st[i] == true[i] else (0, 0, 255), 1); tiles.append(t)
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(a.sheet, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
