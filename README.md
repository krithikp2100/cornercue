# CornerCue

Estimate, from a single hand-held phone frame (iPhone 15, 1x camera), how close a walker is to the corner of a street crossing:
state (`none` / `approaching` / `near` / `past`, or `not sure`) and distance to the corner.

**Corner** = the kerb line of the cross street along the walker's path, where the sidewalk meets the cross street. Distance is
positive before it, 0 at it, negative after it. `near` = within 10 ft (3.05 m), set by `train_marks.py --near-ft`.

Trained on synthetic Blender (Cycles) scenes with exact distance labels; evaluated on real, measured photos.

## Layout
| Path | What |
|---|---|
| `render/render_dataset.py` | Blender generator. Use `--approach-dataset`. Inherited from an earlier stop-sign/intersection project, so it still carries unused stop-sign and signal code. Run: `blender -b -P render/render_dataset.py -- --out data/synth_x --approach-dataset ...` |
| `render/scenery.py` | trees, cars, houses, shops, traffic signals, street lamps |
| `tools/fetch_assets.py` | downloads the CC0 textures and skies used by `--photo-assets data/assets` |
| `train_marks.py` | trains the marks model: a ResNet18 marks the horizon, far kerb and near kerb; the distance follows from geometry (phone height, lens, pitch and roll) and is followed from photo to photo with the metres moved. Until a walk has shown its near kerb there is no distance and the answer is `not sure`. Walks without movement data use the street width measured earlier in the same walk |
| `eval_marks.py` | scores the working model (three training runs combined) on the real photos, with one total per score group, and draws the marks: `python eval_marks.py --sheet out.jpg`. Gives every result twice: original and adjusted (see Safety margin). `--weights` takes one or more other files, `--margin` another offset |
| `common.py` | dataset loading, image preparation, colour augmentation, scores |
| `zoom.py` | lens length of a photo relative to the rendered camera, from the photo's EXIF |
| `data/real_photos/<corner>/` | all 123 real photos, one folder per place: `corner_A` (20), `corner_B` (19), `corner_C` to `corner_F` (3 each), `corner_G` (8), `corner_H` (7), `corner_I` (5), `corner_J` (6), `light_corner` (21), `res_corner` (21), `midblock_1` (4). `photo-001.jpg` is the farthest, except in `corner_C` to `corner_F`, where it is the closest (0 m). Photos are not tracked by git |
| `.../distance_ground_truth.csv` | measured by hand, one row per photo: `file`, `dist_m` (metres to the corner, or `none` = no corner ahead, or `unmeasured` = corner ahead but not measured), `camera_height_m`, `light`. In `corner_C` to `corner_J` the distances come from the phone's own movement, counted from the 0 m photo. |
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
```
`data/synth_v3` is the earlier near-level set. Two more sets use the same command with other seeds and these additions:
- `data/synth_v5` (slanted kerbs, wide gutters, close traffic): slanted kerbs in half the scenes, `--gutter 0.4 0.75 --close-traffic-prob 0.4 --unmarked-prob 0.2 --min-ground 28`
- `data/synth_v6` (wide concrete landings before the kerb): `--far-none-frac 0.1 --landing-prob 0.85 --slant-prob 0.55 --gutter 0.4 0.75 --close-traffic-prob 0.3 --unmarked-prob 0.35 --tactile-prob 0.7 --signal-prob 0.6 --min-ground 28 --seed 800$k`
```
python train_marks.py --src data/synth_v3/part* data/synth_v4/part* data/synth_v5/part* data/synth_v6/part* --seed 0 --out runs/landing_seed0.pt   # and seeds 1, 2
python eval_marks.py --sheet out.jpg
```

## Status (2026-12-25)
**Working model: the three `landing_seed` runs combined** (mean of their heatmap probabilities and of their confidences), trained on 13,824 synthetic pictures
(v3 to v6, part of them held out). It replaces `tilt_seed1` + `tilt_seed2`, whose scores are in this file's history (commit f08ee4b).

### Safety margin
The distance can be about 1 m off, and an early warning is better than a late one. Every result is therefore given twice:
- **original**: the model's own prediction
- **adjusted**: the kerb 1 m closer (`WARN_EARLY_M` in `common.py`), never below 0 while it is still ahead. `near` then starts at an original 4.05 m.
  `past` is not moved: moving it would announce "past" up to 1 m before the kerb.

### Real photos
| Test | Correct, original | Warned within 10 ft, original | Warned within 10 ft, adjusted | Error at 0-6 m, original |
|---|---|---|---|---|
| **Main total (84)** | 70, 3 not sure, 11 wrong | 26 of 36 | 28 of 36 | 0.54 m, without C |
| light corner (21) | 18 | 10 of 12 | 12 of 12 | 0.73 m |
| residential corner (21), labels shifted | 20 | 5 of 5 | 5 of 5 | 0.10 m |
| C (3) | 0, 3 not sure | 0 of 3 | 0 of 3 | no distance |
| D (3) | 3 | 3 of 3 | 3 of 3 | 0.40 m |
| E (3), same place as `light_corner` | 3 | 2 of 2 | 2 of 2 | 0.68 m |
| F (3), same place as `res_corner` | 3 | 2 of 2 | 2 of 2 | 0.29 m |
| G (8), same place as `light_corner` | 5 | 0 of 2 | 0 of 2 | 1.86 m |
| H (7), same place as `res_corner` | 6 | 1 of 2 | 1 of 2 | 0.08 m |
| I (5) | 3 | 1 of 2 | 1 of 2 | 0.67 m |
| J (6) | 5 | 2 of 3 | 2 of 3 | 0.81 m |
| mid-block (4) | 4 | - | - | - |
| **Level phone total (39)**, corners A and B | 33 | 17 of 23 | 22 of 23 | 0.79 m |

Adjusted, "correct" against the plain 10 ft line is 65 of 84 (main) and 36 of 39 (level phone): intended early warnings count as wrong there.
10 of the 13 photos taken 3.05 to 4.05 m away get one, and two photos farther out.

The previous model under the same rules, original / adjusted, without G and H: main (69) 54 / 47 correct with 10 not sure, warned 21 / 21 of 32; level phone 28 / 33 correct, warned 12 / 18 of 23.
It was better at the light corner (20 of 21 correct, 1 not sure, 0.13 m).

**Known problems**
- C: the near kerb is never seen (the photos start 2 m away), so the answer stays `not sure`. An app must treat that as caution, never as all clear.
- G, H, I and J: "past" while standing at the kerb (1.9, 0.1, 0.7 and 0.6 m too far along), at G already 1.45 m before it. The margin does not help there.
- G: the distance reads far too short from far away (12.7 m at a real 19.5 m), although the near kerb is marked about right. The cause is not settled. The sidewalk goes downhill and the model assumes
  flat ground, but the phone recorded a drop of 0.91 m (`up_m` in `measurements.csv`), more than there is on site. A wrong phone pitch may be part of it. Using `up_m` was tested and not adopted:
  better at G and J, worse at the light corner, no gain over all walks.
- Light corner: the near kerb is marked too far away in the last metres, so the original warning comes late.
- Errors can be larger than the 1 m margin. Not usable as an alert yet.

**How far to trust these numbers**
- The real photos were used to compare models and choose this one. Corner I also inspired the landing scenes, so it is not an independent test.
- C to J: distances come from the phone's own movement, not a tape, so they are not independent of the movement the model is given.
- **The residential labels were shifted by +1.8 m** because the slab edge was still that far ahead in the photo labelled 0 m. The 1.8 m comes from marking the
  slab edge by hand, with the same height, lens and pitch the model uses. A tape measurement would settle it.

### Real photo set
Capture plan: landscape photos tilted about 15 degrees down, each with the phone's pitch, roll and the distance moved since the previous photo
(`measurements.csv`; `distance_m` must run towards the corner; for `corner_C` to `corner_F`, walked backwards from 0 m, it was turned around by hand).
Start 8 to 10 m before the kerb, so that the near kerb is seen. Phone height 1.67 m (A, B, mid-block), 1.53 m (light, residential), 1.63 m (C to F), 1.70 m (G, H), 1.60 m (I, J).

Measured walks without a `measurements.csv` count as level phone, everything else as main:
- **main** (84): the tilted walks, plus the 4 mid-block photos. Those 4 are level too, but they include the only real photos with no corner ahead.
- **level phone** (39): corners A and B. Level phone, no sensors, so not the planned way of taking photos. Kept as a separate check.

Capture details: corner B is a signalled junction with a wet road. In `light_corner` and `res_corner` the last photo (past the corner) got its distance from the metres
moved, not from a measurement. The capture app stores no lens data, so its photos are taken as the iPhone 15 main camera (`APP_ZOOM` in `common.py`).
iPhone names: corner A 001-020 = IMG_1459 down to IMG_1440, corner B 001-019 = IMG_1464 up to IMG_1482, mid-block 001-004 = IMG_1463 down to IMG_1460.

Corner A was used to diagnose colour and zoom problems, so it is not an independent test. Corner B step counts between the first and last photo
were inferred from the corner A pattern. Corner A looks like the same intersection as the residential corner, and corner B the same as the light
corner. E and G are also the light corner, F and H the residential corner, so the measured walks cover about six corners: these two, C, D, I and J.
