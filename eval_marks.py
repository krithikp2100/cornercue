"""Score a marks model (train_marks.py) on the measured real photos and draw its marks.

    python eval_marks.py [--weights a.pt b.pt ...] [--photos data/real_photos] [--sheet out.jpg]

Several weights files are combined into one model. Default: the working model, the three "landing" training runs.
Every result is given twice: "original" is the model's own prediction, "adjusted" is what the walker is told, with the kerb --margin metres closer.
"""
import argparse
import cv2, numpy as np, torch
from common import ANSWERS, NOT_SURE, STATES, WARN_EARLY_M, crop169, early_warning, prepare, real_rows, state_from_distance
from train_marks import follow, load_model, run_marks, walk
from zoom import zoom_of

ap = argparse.ArgumentParser()
ap.add_argument("--weights", nargs="+", default=[f"runs/landing_seed{s}.pt" for s in (0, 1, 2)]); ap.add_argument("--photos", default="data/real_photos"); ap.add_argument("--sheet", default="")
ap.add_argument("--zoom", type=float, default=0.0, help="lens relative to the rendered camera; default: read from each photo")
ap.add_argument("--moved-from-steps", action="store_true", help="photos without moved_m: take it from the measured distances (a stand-in for motion tracking, optimistic)")
ap.add_argument("--margin", type=float, default=WARN_EARLY_M, help="safety margin in metres: how much closer than the original prediction the adjusted one puts the kerb")
a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
model, near = load_model(a.weights, dev); print("model:", " + ".join(a.weights))
rows = real_rows(a.photos)
paths = [r["path"] for r in rows]; label = [f'{r["corner_id"]} {r["file"][6:9]}' for r in rows]; ims = [cv2.imread(p) for p in paths]
h = np.array([float(r["camera_height_m"]) for r in rows]); z = np.array([a.zoom or float(r.get("zoom") or 0) or zoom_of(p) for r, p in zip(rows, paths)])
d = np.array([float(r["dist_m"]) for r in rows]); mid = np.isnan(d)                               # mid = no measured distance
true = np.array([STATES.index(r["state"]) if r["state"] else 3 if x < 0 else 2 if x <= near else 1 for r, x in zip(rows, d)])
num = lambda k: np.array([float(r[k]) if r.get(k) not in (None, "") else np.nan for r in rows])         # from measurements.csv: pitch_deg (negative = down), roll_deg (0 = level, positive = right side down), moved_m
o = run_marks(model, prepare(ims), h, z, dev, pitch=num("pitch_deg"), roll=np.nan_to_num(num("roll_deg"))); clip = [r["corner_id"] for r in rows]; none = 1 - o["corner"][:, None]
one, trk = walk(o, clip, False), walk(o, clip)
first = np.array([i == 0 or clip[i] != clip[i - 1] for i in range(len(rows))]); moved = num("moved_m")
if a.moved_from_steps:
    moved = np.where(np.isnan(moved), np.r_[0, d[:-1] - d[1:]], moved)
moved[first] = 0; lost = {c for c, m in zip(clip, moved) if np.isnan(m)}; tracked = np.array([c not in lost for c in clip])        # per walk
trk = (np.where(tracked, follow(o, clip, np.nan_to_num(moved))[0], trk[0]), *trk[1:])
used = "motion tracking" if tracked.all() else "tracked" if tracked.any() else "remembered width"
orig = state_from_distance(none, trk[0], near); st, told = early_warning(none, trk[0], near, a.margin)
say = lambda s, x: ANSWERS[s] + (f" {x:.1f} m" if s and s != NOT_SURE else ""); wrong = lambda s, t: "" if s in (t, NOT_SURE) else " WRONG"
print(f"original = the model's own prediction; adjusted = kerb {a.margin:g} m closer, so near is said from an original {near + a.margin:.2f} m (past is not moved)")
print(f"phone height {h.min():.2f} m, zoom x{z.min():.3f}; corner distance from {used}\nphoto             true                  | corner ahead  near kerb seen | far kerb  near kerb | street width  | one photo | original                 | adjusted")
for i, r in enumerate(rows):
    print(f'{label[i]:16s}  {"    -  " if mid[i] else format(d[i], "5.2f") + " m"} {STATES[true[i]]:11s}  |    {o["corner"][i]:.2f}          {o["near_seen"][i]:.2f}      | {o["far"][i]:5.1f} m   {o["near"][i]:5.1f} m  | {trk[1][i]:5.1f} m {"measured" if trk[2][i] else "unknown "} | {one[0][i]:7.1f} m | {say(orig[i], trk[0][i]) + wrong(orig[i], true[i]):24s} | {say(st[i], told[i])}{wrong(st[i], true[i])}')
C = np.array(clip); G = np.array([r.get("score_group") or "main" for r in rows])             # see real_rows: each group gets its own total, "main" first
for c, k in [*((c, C == c) for c in dict.fromkeys(clip)), *((f"TOTAL {g}", G == g) for g in sorted(set(G), key=lambda g: (g != "main", g)))]:
    for name, t in (("one photo", one[0]), ("motion tracking" if tracked[k].all() else "tracked" if tracked[k].any() else "remembered width", trk[0])):
        e = np.abs(t - d); m = k & ~mid; n6 = m & (d <= 6)
        for kind, s in (("original", state_from_distance(none, t, near)), ("adjusted", early_warning(none, t, near, a.margin)[0])):
            hit = lambda q: int(((s == 2) & q & k).sum())
            print(f"{c:17s} {name:16s} {kind}: correct {((s == true) & k).sum()}/{k.sum()}  not sure {((s == NOT_SURE) & k).sum()}  wrong {((s != true) & (s != NOT_SURE) & k).sum()}  near caught {hit(true == 2)}/{((true == 2) & k).sum()}  false near {hit(true != 2)}  corner missed {((s == 0) & (true != 0) & k).sum()}"
                  + (f"  distance error {np.nanmean(e[m]):.2f} m, within 6 m {np.nanmean(e[n6]):.2f} m (bias {np.nanmean((t - d)[n6]):+.2f})" if kind == "original" and np.isfinite(e[m]).any() else ""))
if a.sheet:
    T = []
    for i, r in enumerate(rows):
        t = cv2.resize(crop169(ims[i]), (640, 360), interpolation=cv2.INTER_AREA)
        for j, c in enumerate(((255, 0, 255), (0, 0, 255), (255, 160, 0))):
            if j == 0 or (o["corner"][i] > 0.5 and (j == 1 or o["near_seen"][i] > 0.5)):
                x, y = o["marks"][i, j]; cv2.line(t, (int(x) - 60, round(y)), (int(x) + 60, round(y)), c, 2); cv2.circle(t, (int(x), round(y)), 4, c, -1)
        bar = np.zeros((75, 640, 3), np.uint8); col = lambda s: (0, 255, 0) if s == true[i] else (0, 220, 255) if s == NOT_SURE else (60, 60, 255)
        cv2.putText(bar, f'{label[i]} ' + (f"true {d[i]:.2f} m " if not mid[i] else "") + STATES[true[i]], (6, 20), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, f"original: {say(orig[i], trk[0][i])}", (6, 43), 0, 0.6, col(orig[i]), 1, cv2.LINE_AA)
        cv2.putText(bar, f"adjusted: {say(st[i], told[i])}", (6, 66), 0, 0.6, col(st[i]), 1, cv2.LINE_AA); T.append(np.vstack([bar, t]))
    while len(T) % 4: T.append(T[0] * 0)
    cv2.imwrite(a.sheet, np.vstack([np.hstack(T[i:i + 4]) for i in range(0, len(T), 4)]), [1, 88])
