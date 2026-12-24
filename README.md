# CornerCue

Estimate, from a single hand-held phone frame (iPhone 15, 1x camera), how close a walker is to the corner of a street crossing:
state (`none` / `approaching` / `near` / `past`) and distance to the corner.

**Corner** = the kerb line of the cross street along the walker's path, where the sidewalk meets the cross street. Distance is
positive before it, 0 at it, negative after it. `near` = within 10 ft (3.05 m), set by `train_marks.py --near-ft`.

Trained on synthetic Blender (Cycles) scenes with exact distance labels; evaluated on real, measured photos.

## Layout
| Path | What |
|---|---|
| `render/render_dataset.py` | Blender generator. Use `--approach-dataset`. Inherited from an earlier stop-sign/intersection project, so it still carries unused stop-sign and signal code. Run: `blender -b -P render/render_dataset.py -- --out data/synth_x --approach-dataset ...` |
| `render/scenery.py` | trees, cars, houses, shops, traffic signals, street lamps |
| `tools/fetch_assets.py` | downloads the CC0 textures and skies used by `--photo-assets data/assets` |
| `train_marks.py` | trains the marks model: a ResNet18 marks the horizon, far kerb and near kerb; the distance follows from geometry (phone height, lens, pitch and roll) and is followed from photo to photo with the metres moved; without movement data it uses the street width remembered over frames |
| `eval_marks.py` | scores the working model (training runs 1 and 2 combined) on the real photos, with one total per score group, and draws the marks: `python eval_marks.py --sheet out.jpg`. `--weights` takes one or more other files |
| `common.py` | dataset loading, image preparation, colour augmentation, scores |
| `zoom.py` | lens length of a photo relative to the rendered camera, from the photo's EXIF |
| `data/real_photos/<corner>/` | all 97 real photos, one folder per place: `corner_A` (20), `corner_B` (19), `corner_C` to `corner_F` (3 each), `light_corner` (21), `res_corner` (21), `midblock_1` (4). `photo-001.jpg` is the farthest, except in `corner_C` to `corner_F`, where it is the closest (0 m). Photos are not tracked by git |
| `.../distance_ground_truth.csv` | measured by hand, one row per photo: `file`, `dist_m` (metres to the corner, or `none` = no corner ahead, or `unmeasured` = corner ahead but not measured), `camera_height_m`, `light` |
| `.../measurements.csv` | tilted walks only: the phone's own readings (unchanged, except the two distance columns in `corner_C` to `corner_F`). `common.real_rows` takes pitch, roll and metres moved from here, matched by file name |
| `docs/` | capture protocols, printable checklist, legacy iPhone 15 camera notes. Out of date: they still say level phone and 5 ft |
| `PAPER_DRAFT.md` | working paper draft. Out of date: describes the removed first model and 5 ft |

## Reproduce
Tilted training scenes, one part of eight (k = 1..8; needs `tools/fetch_assets.py` first):
```
blender -b -P render/render_dataset.py -- --out data/synth_v4/part$k --approach-dataset --train-clips 45 --val-clips 9 --frames 8 \
  --intersection-frac 1 --neighborhood-frac 1 --intersection-clip-frac 0 --far-none-frac 0.2 --ladder-prob 0.75 --ramp-prob 1 --tactile-prob 0.6 \
  --bare-prob 0.5 --sign-prob 0.5 --signal-prob 0.5 --signal-street-width 8 24 --lighting overcast:.35,sunny:.25,lowsun:.12,dusk:.12,night:.16 \
  --wet-prob 0.35 --samples 32 --photo-assets data/assets --pitch-mean -15 --pitch-clip-sigma 2.5 --pitch-sigma 1.5 --roll-sigma 1.5 \
  --traffic-prob 0.6 --seed 400$k
python train_marks.py --src data/synth_v3/part* data/synth_v4/part* --seed 1 --out runs/tilt_seed1.pt   # and --seed 2 --out runs/tilt_seed2.pt
python eval_marks.py --sheet out.jpg
```
`data/synth_v3` is the earlier near-level set.

## Status (2026-12-24)
**New corners C to F: 7 of 12 correct, 6 of 10 near caught, 1.45 m error** (working model; runs 0 / 1 / 2 alone: 4 / 6 / 6 of 12). First photos of corners not used
before, model unchanged. Main total with them: 52 of 58, near 23 of 27, 0.50 m at 0-6 m. The tables below are from before these photos (46 main photos).

| Corner (3 photos, start 2-3 m away) | Correct state | Error |
|---|---|---|
| C, wide signalled street | 1 | 2.38 m |
| D, residential | 3 | 0.14 m |
| E, wide signalled street | 0 | 3.04 m |
| F, residential | 3 | 0.22 m |

All five errors say "past" at or before the corner. At C, D and E the near kerb is never clearly seen, so the distance is far kerb minus guessed street width,
which is poor on wide streets. Photos were taken walking backwards from 0 m; distances come from the phone's own movement, not a tape, so they are not independent
of the movement the model is given. Phone height 1.63 m.

Capture plan: landscape photos tilted about 15 degrees down, each with the phone's pitch, roll and the distance moved since the previous photo
(`measurements.csv`; `distance_m` must run towards the corner; for `corner_C` to `corner_F`, walked backwards from 0 m, it was turned around by hand). The first two such walks (21 photos each,
phone height 1.53 m) are `light_corner` and `res_corner`; the older 43 photos are near level and have no sensor data.

Real photos are split into two totals: measured walks without a `measurements.csv` count as level phone, everything else as main.
- **main** (46): the two tilted walks, plus the 4 mid-block photos. Those 4 are level too, but they include the only real photos with no corner ahead.
- **level phone** (39): corners A and B. Level phone, no sensors, so not the planned way of taking photos. Kept as a separate check.

Until 2026-12-23 there was one total over all 85 photos: 62 / 72 / 71 correct. The main total is higher because the harder level photos are
counted separately, not because the model improved.

**Working model: training runs 1 and 2 combined** (mean of their heatmap probabilities and of their confidences). Real photos:

| Test | Correct state | Near caught | False near | Error at 0-6 m |
|---|---|---|---|---|
| **Main total (46)** | 45 | 17 of 17 | 1 | 0.14 m |
| light corner (21) | 21 | 12 of 12 | 0 | 0.13 m |
| residential corner (21), labels shifted | 20 | 5 of 5 | 1 | 0.15 m |
| mid-block (4) | 4 | - | 0 | - |
| **Level phone total (39)** | 28 | 12 of 23 | 0 | 1.24 m |

**Run 0 was left out because of these same photos**, so these numbers are probably too good. At the light corner it stops trusting its own near-kerb marks
after photo 5. On synthetic scenes it is as good as the others and gave no reason to drop it. All three runs combined: 44 of 46 main, 16 of 17 near, 0.21 m;
28 of 39 level phone. A corner not used so far has to show which is better.

The single runs, for comparison. Trained on 6,912 synthetic frames (half near level, half tilted; 1,152 of them held out). Three training runs (seed 0 / 1 / 2), threshold 10 ft.

| Test | Correct state | Near caught | False near | Error at 0-6 m |
|---|---|---|---|---|
| Synthetic, tilted, simulated sensors (576) | 575 / 575 / 575 | 155 / 155 / 155 of 155 | 1 / 1 / 1 | 0.09 / 0.09 / 0.08 m |
| same, pitch off 1 deg and movement off 5% | 557 / 555 / 558 | 144 / 142 / 144 of 155 | 8 / 8 / 7 | 0.23 / 0.24 / 0.21 m |
| **Main total (46)** | 40 / 45 / 44 | 13 / 17 / 17 of 17 | 2 / 1 / 2 | 0.49 / 0.17 / 0.18 m |
| Main: tilted, light corner (21), real sensors | 16 / 21 / 20 | 8 / 12 / 12 of 12 | 1 / 0 / 1 | 0.81 / 0.12 / 0.26 m |
| Main: tilted, residential corner (21), real sensors, labels shifted | 20 / 20 / 20 | 5 / 5 / 5 of 5 | 1 / 1 / 1 | 0.14 / 0.22 / 0.10 m |
| Main: mid-block (4), photos only | 4 / 4 / 4 | - | 0 | - |
| **Level phone total (39)**, photos only | 22 / 27 / 27 | 6 / 11 / 11 of 23 | 0 | 2.34 / 1.36 / 1.52 m |
| Level phone: corner A (20), photos only | 12 / 16 / 16 | 4 / 8 / 8 of 12 | 0 | 1.82 / 0.83 / 0.95 m |
| Level phone: corner B (19), photos only | 10 / 11 / 11 | 2 / 3 / 3 of 11 | 0 | 2.90 / 1.93 / 2.12 m |
| Level phone: corner A, movement from the labels, 10% error added | 17.3 / 17.6 / 17.1 | 9.5 / 9.8 / 9.6 of 12 | 0.2 / 0.3 / 0.5 | 0.55 / 0.46 / 0.51 m |
| Level phone: corner B, movement from the labels, 10% error added | 17.2 / 17.3 / 16.7 | 9.4 / 9.3 / 8.7 of 11 | 0.2 / 0.0 / 0.0 | 0.41 / 0.43 / 0.65 m |

**The residential row is not independent.** Its measured distances were shifted by +1.8 m because the slab edge was still that far ahead in the photo
labelled 0 m. The 1.8 m comes from marking the slab edge by hand, with the same height, lens and pitch the model uses. With the distances as measured:
15 / 15 / 15 of 21, 6 / 6 / 6 of 12 near caught, 1.67 / 1.59 / 1.74 m. A tape measurement from the 0 m spot to the slab edge would settle it.

The two rows with "10% error added" are averages over 300 random draws. Their movement comes from the measured distances that are also used for scoring, so they
show what motion tracking could give, not a real test. Without the added error the runs score 19 / 19 / 17 of 20 and 19 / 18 / 17 of 19, which is
flattering: once the kerb is out of the frame, the estimate just repeats the labelled movement.

The gain comes from the sensors, not from the added tilted training scenes: weights trained on level scenes only do about as well with the same
sensor data. Not usable as an alert yet: two walks are too few, and one of three runs lost the kerb early at the light corner.

Capture details: corner B is a signalled junction with a wet road. In both tilted walks the last photo (past the corner) got its distance from the metres
moved, not from a measurement. The capture app stores no lens data, so its photos are taken as the iPhone 15 main camera (`APP_ZOOM` in `common.py`).
iPhone names: corner A 001-020 = IMG_1459 down to IMG_1440, corner B 001-019 = IMG_1464 up to IMG_1482, mid-block 001-004 = IMG_1463 down to IMG_1460.

Corner A was used to diagnose colour and zoom problems, so it is not an independent test. Corner B step counts between the first and last photo
were inferred from the corner A pattern. Corner A looks like the same intersection as the residential corner, and corner B the same as the light
corner, so the real photos cover about two corners, not four.
