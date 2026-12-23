# CornerCue

Estimate, from a single hand-held phone frame (iPhone 15, 1x camera), how close a walker is to the corner of a street crossing:
state (`none` / `approaching` / `near` / `past`) and distance to the corner.

**Corner** = the kerb line of the cross street along the walker's path, where the sidewalk meets the cross street. Distance is
positive before it, 0 at it, negative after it. `near` = within 10 ft (3.05 m), set by `train_approach.py --near-ft`.

Trained on synthetic Blender (Cycles) scenes with exact distance labels; evaluated on real, measured photos.

## Layout
| Path | What |
|---|---|
| `render/render_dataset.py` | Blender generator. Use `--approach-dataset`. Inherited from an earlier stop-sign/intersection project, so it still carries unused stop-sign and signal code. Run: `blender -b -P render/render_dataset.py -- --out data/synth_x --approach-dataset ...` |
| `render/scenery.py` | trees, cars, houses, shops, traffic signals, street lamps |
| `tools/fetch_assets.py` | downloads the CC0 textures and skies used by `--photo-assets data/assets` |
| `train_approach.py` | ResNet18 + phone height; estimates far-kerb distance and street width, corner distance = far kerb - width (width is remembered over frames) |
| `eval_real.py` | scores a weights file on the real photos |
| `data/real_steps/` | 24 real photos (corner A at 0-20 m, 4 mid-block) + `ground_truth.csv` (photos are not tracked by git) |
| `docs/` | capture protocols (tape and step counting), printable checklist, legacy iPhone 15 camera notes |
| `PAPER_DRAFT.md` | working paper draft |

See `NOTES.md` for what was learned in the first attempt.
