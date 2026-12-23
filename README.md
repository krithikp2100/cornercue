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
| `train_marks.py` | trains the marks model: a ResNet18 marks the horizon, far kerb and near kerb; the distance follows from geometry (phone height, lens, street width remembered over frames) |
| `eval_marks.py` | scores a weights file on the real photos and draws the marks: `python eval_marks.py --weights runs/marks_seed0.pt --sheet out.jpg` |
| `common.py` | dataset loading, image preparation, colour augmentation, scores |
| `zoom.py` | lens length of a photo relative to the rendered camera, from the photo's EXIF |
| `data/real_steps/` | 43 real photos (corner A at 0-20 m, corner B at 0.25-20 m, 4 mid-block) + `ground_truth.csv` (photos are not tracked by git) |
| `docs/` | capture protocols (tape and step counting), printable checklist, legacy iPhone 15 camera notes |
| `PAPER_DRAFT.md` | working paper draft |

## Status (2026-12-23)
Real photos, three training runs (seed 0 / 1 / 2), alert threshold 10 ft:

| Photos | Correct state | Near caught | False near | Distance error |
|---|---|---|---|---|
| Corner A + mid-block (24) | 21 / 23 / 20 | 9 / 11 / 8 of 12 | 0 | 0.62 / 0.49 / 0.81 m |
| Corner B, wide signalled street (19) | 11 / 10 / 12 | 3 / 2 / 4 of 11 | 0 | 2.25 / 1.91 / 2.23 m |

Not usable as an alert yet. The near kerb leaves the frame about 4 m before the corner; after that the estimate depends on the far kerb and
the street width, which fails on wide streets (corner B is about 22 m by estimate, training stops at 15 m) and when cars hide the far kerb.

The first set was used to diagnose colour and zoom problems, so it is not an independent test. Corner B step counts between the first and last
photo were inferred from the corner A pattern.

Next: portrait frames tilted about 15 degrees down, which should keep the near kerb in view until about 1.5 m.
