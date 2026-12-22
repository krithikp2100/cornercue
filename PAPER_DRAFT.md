# How Close Is the Corner? Estimating Approach to a Street Crossing From a Single Phone Frame, Trained on Procedural Blender Scenes

> DRAFT v2 (scope: approach to a crossing only). **[TODO]** marks anything needing a number, figure or decision. Numbers without a TODO come from files in this repo (source in brackets). Check every citation against the original before submission.

## Abstract

A walker approaching a street crossing needs to know three things: is a crossing ahead, how far is the corner, and am I within a few feet of it. Prior camera-based work for pedestrians, much of it for blind and low-vision users, focuses on *detecting or segmenting* the crosswalk once it is in view. We study the *approach*: from one frame of a hand-held phone camera, we classify the walker's state relative to the corner (`none`, `approaching`, `within 5 ft`, `past`) and regress the distance to the kerb line of the cross street. Real approach data needs a tape measure at every shot, so we train on a procedural Blender (Cycles path-traced) generator that produces sidewalk-level walking clips with exact distance labels, a camera matched to the iPhone 15 1x lens, and a phone-like post-process (noise, sharpening, veiling glare, JPEG quantisation). We evaluate on tape-measured real photos. **[TODO: headline within-5-ft precision/recall on real photos.]**

## 1. Introduction

- **Problem.** The decision that matters for a pedestrian is made on approach: slow down, stop at the kerb, orient to the crossing. A system that fires only once a full crosswalk is in view fires late. **[TODO: state the application (e.g. assistive navigation) and cite a source for why approach timing matters.]**
- **Why it is hard to get data.** Each real training photo needs a measured distance to the kerb. Hand labels cannot supply it: nobody can read "3.2 m to the corner" off a photograph.
- **Idea.** Build the world procedurally so the distance label is exact, and spend the effort making the camera and image formation match the target phone so the label means the same thing on real photos.
- **Related work, positioned carefully.** Camera-based crosswalk detection for pedestrians exists, and so do crosswalk segmentation datasets with synthetic and real first-person images and sim-to-real work in CARLA (§2). We did not find work that (a) defines a *metric approach state* relative to the corner, (b) trains it from path-traced pedestrian-height renders, and (c) evaluates against measured distances on a phone. **[TODO: this is a negative claim. It needs a systematic search (Google Scholar, arXiv, ACM ASSETS, CVPR/ICCV workshops on vision for the blind) before "to our knowledge" goes in the paper.]**
- Contributions **[TODO: keep only what the experiments support]**:
  1. A formal definition of the approach task: the corner is the **kerb line of the cross street on the walker's path**, distance is signed (positive before it), and the states have fixed thresholds (5 ft = 1.524 m).
  2. A procedural generator with three scene families, in which this distance is exact by construction, sampled densely around the 5 ft threshold.
  3. A phone-matched image-formation pipeline, with an ablation of which parts matter for sim-to-real.
  4. A real-photo benchmark with chalk-marked ground truth. **[TODO]**

## 2. Related work

Everything below came from a quick search and must be read and verified.
- **Crosswalk detection for blind pedestrians.** Smith-Kettlewell work (Shen, Coughlan and colleagues) on phone-based crosswalk detectors and the Crosswatch app; later systems that add depth (e.g. YOLO plus MiDaS for crosswalk distance) and smartphone guidance apps tested with small groups of blind users. Most of these require the user to aim the phone at the crosswalk, and they target *finding and aligning to* the crosswalk. [PMC2856957](https://pmc.ncbi.nlm.nih.gov/articles/PMC2856957), [arXiv 1909.06976](https://arxiv.org/pdf/1909.06976)
- **Crosswalk datasets.** A recent segmentation dataset with 3,000 synthetic first-person images (a fine-tuned Stable Diffusion model, no metric labels) and 300 real smartphone photos [PMC12206053](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12206053/). CARLA-based crossing prediction with domain randomisation, from a vehicle point of view.
- **Synthetic data for detection and depth.** Virtual KITTI (Gaidon et al., 2016); Playing for Data (Richter et al., 2016); BlenderProc (Denninger et al., 2019); domain randomisation (Tobin et al., 2017). **[TODO: add pedestrian-height synthetic work.]**
- **Monocular distance on a flat ground plane.** A camera at known height *h* and pitch θ over flat ground sees a ground point at depth *d* at image row *v* with d ≈ f·h / (v − v₀). This is the physical cue the network can learn. Cite classic ground-plane monocular distance work. **[TODO]**
- A patent filing describes distance-triggered crossing alerts from ultrasonic signals. It is not a validated study and should not be cited as research.

## 3. Task definition

For a frame taken while walking along a sidewalk toward a cross street:

| State | Meaning (*d* = forward distance to the corner) |
|---|---|
| `none` | no cross street ahead (mid-block) |
| `approaching` | *d* > 5 ft |
| `within_5ft` | 0 ≤ *d* ≤ 5 ft (1.524 m) |
| `past` | *d* < 0, up to 3 m past the kerb line |

"Corner" is the kerb line of the cross street along the walker's path (the top of the ramp if there is one). A second output is a regressed *d*. A decision rule can use either the classifier or "0 ≤ *d̂* ≤ 1.524 m"; we compare them.

## 4. Dataset generator

Source: `blender_sign_dataset.py --approach-dataset` (Blender 5.3, Cycles, OptiX denoiser).

### 4.1 Scenes
Each clip is drawn from a seeded RNG (`default_rng([seed, split, clip])`). **Train and val clips are different scenes.**

| Family | Contents |
|---|---|
| `block` | Mid-block street, no junction in view. Source of `none` frames |
| `intersection` | Downtown four-way crossing: four marked US-style crosswalks (two parallel lines), stop lines, building frontage; signalised, or all-way stop |
| `neighborhood` | Residential four-way stop: no centre line, grass parkways, set-back sidewalks, houses, driveways, mailboxes, hydrants |

Randomised: street, sidewalk and crosswalk widths; procedural brick, slabbed concrete, asphalt; trees, lamps, parked and cross-traffic cars; sun elevation (12–70°), azimuth, overcast (p = 0.3), exposure. Signs, signal heads and street furniture are scene dressing; stop signs are not labelled in this paper.

### 4.2 Camera and walker
- 25 mm lens on a 36 mm sensor, 1280×720: fx = fy = 888.9 px, horizontal FOV 71.5° (iPhone 15 1x, 16:9) [`camera.json`]. Real photos are rescaled to 1280 px and the distance is corrected by the EXIF 35 mm-equivalent focal length.
- Eye height 1.45–1.75 m, gait bob, lateral sway, heading σ 4°, **pitch σ 0.7° about level**, roll σ 0.8°. Pitch is controlled tightly because the corner's image row is the distance cue: a 1° tilt moves the horizon by about 15 px.

### 4.3 Sampling the distance
In intersection clips, per-frame distances are drawn from four strata so the threshold region is dense: 35% inside 0–5 ft, 15% from 0 to 3 m past the kerb, 20% from 5 ft to 6 m, 30% from 6 to 25 m. Mid-block clips are labelled `none` and keep the usual spacing. **[TODO: state the sampling is deliberately non-uniform, and report metrics both on the sampled and on a uniformly sampled val set, so the reader can see the effect of the prior.]**

### 4.4 Image formation ("phone look")
After rendering, in 8-bit display space (`phone_look`): (1) with p = 0.4, sun veiling glare and highlight bloom; (2) luma-weighted noise plus weaker chroma noise; (3) unsharp masking, strength 0.3–0.8; (4) an actual 8×8 DCT quantisation of luma and 2× subsampled chroma with the standard JPEG tables, quality 55–90.

### 4.5 Statistics
Current render `walk_signs_approach`: **1,632 frames** (train 1,344, val 288) [`approach.csv`]. By scene: 768 downtown, 528 block, 336 neighbourhood. State counts (train / val): approaching 447 / 95, none 432 / 96, within_5ft 321 / 67, past 144 / 30.
**[TODO: the val set is small (30 `past`, 67 `within_5ft`) and was also used to pick the best epoch. Render a larger, separate test split and report clip counts and per-scene breakdown.]**

## 5. Model

Whole 640×360 frame (downscaled; **no crops or shifts, because where the kerb sits in the image is the cue**), ResNet-18 pretrained on ImageNet, a 4-way state head and a regression head on log(*d* + 3.5 m), trained jointly (cross-entropy with class weight 2 on `within_5ft`, plus 0.5·SmoothL1), brightness and contrast jitter only, AdamW 3e-4, 15 epochs, cosine schedule (`train_approach.py`). Checkpoint chosen by val within-5ft F1.
**[TODO: baselines in §6.3.]**

## 6. Experiments

### 6.1 Real benchmark (the core gap)
Existing real data: 8 iPhone photos in `test_images/` with distances to signs, **not to a corner**. That is not an approach benchmark.
Follow `CAPTURE_PROTOCOL_APPROACH.md` **[TODO: carry it out]**: at least 4 corners (2 residential, 2 downtown/signalised), one in different light, plus one mid-block spot; chalk marks at 20, 15, 10, 7.5, 5, 4, 3, 2.5, 2, 1.5, 1, 0.5 m and, where safe, −1 and −2 m; 2 photos per mark, about 125 photos, 1x camera, level, 16:9, phone over the mark. Record `file, corner_id, dist_m, camera_height_m, light, notes`. Photos stay out of git.

### 6.2 Metrics
- State: confusion matrix, accuracy, **within-5ft precision, recall and F1**.
- The key curve: **P(within_5ft predicted | true distance)**, which shows where the decision flips, ideally a step at 1.52 m. Report the 50% crossover distance and the width of the transition.
- Distance: mean absolute error per distance bin (0–1.5, 1.5–3, 3–6, 6–25 m) and the signed bias.
- For `none`: false-alarm rate on mid-block frames.
- Real-photo results with 95% bootstrap CIs, resampled by **corner, not by photo** (two photos at one mark are not independent).

### 6.3 Baselines
1. **Ground-plane geometry.** Detect the kerb or crosswalk edge row (by hand or a segmentation model), then *d* = f·h/(v − v₀) using the known height and level pitch. Shows how much the learned model adds over the physics.
2. **Prior-only.** Always predict the majority state, and a classifier on the frame's vertical position of a detected crosswalk.
3. **Off-the-shelf depth** (e.g. Depth Anything metric) sampled at the kerb. **[TODO]**
4. Real-only training on a small real set, if feasible.

### 6.4 Ablations
All on the real benchmark, ≥ 3 seeds, mean ± s.d.:
1. Image formation: none / glare only / noise + sharpening / JPEG only / full.
2. Camera match: train at 25 mm vs 18 mm and 35 mm; with and without the EXIF focal-length correction at test.
3. Pitch noise σ in training (0, 0.7, 2°) and the effect of a deliberately tilted test phone (the main expected failure).
4. Scene families: downtown only, + neighbourhood, all three.
5. Dataset size (clips) scaling curve.
6. Decision rule: classifier vs thresholded regression.
7. Camera height: train 1.45–1.75 m, test at 1.2 m (child, wheelchair) and 2.0 m.
8. Temporal smoothing across a short sequence (phone video), if any real video is captured.

## 7. Results available so far

None. `approach_head.pt` has been trained, but its validation numbers were not saved, and no real approach photos exist. **[TODO: re-run `train_approach.py` and keep the log; that gives the first (synthetic-val) numbers.]** The following is a sanity check on the labels from a previous render:

| Check | Value | Source |
|---|---|---|
| Log-distance vs log-box-height slope for stop signs | −0.966 (n = 442) | `baseline.json` |

A pinhole camera predicts exactly −1, so the renderer's geometry and labels are consistent. This belongs in the paper as a label-validation step. **[TODO: repeat the same check for the corner's image row vs distance, since that is the cue the approach model uses.]**

## 8. Limitations

- Ideal pinhole: no residual lens distortion, no OIS principal-point shift, no HDR tone mapping.
- Flat ground, level pitch and a known camera height are baked into the cue. Slopes, tilt and a different holder height will bias the distance.
- US conventions only (MUTCD crosswalks and sign set, right-hand traffic). Kerbs with ramps or no kerb at all make "0 m" ambiguous.
- Procedural assets are boxy. Real corner clutter (cars, people, snow, leaves, scaffolding) is only partly randomised.
- The label is a single geometric line. Real crossings may be skewed or have no kerb line.
- A classifier trained at one focal length does not transfer to another.
- Safety: a 5 ft cue is a **research** quantity, not a safety system. Wrong decisions near a road are costly, and nothing here has been tested with blind or low-vision users.

## 9. Open issues before writing this up

1. **Capture the real benchmark** (§6.1). Without it there is no main claim.
2. Re-run training with logging, and add a held-out test split.
3. The generator's `--approach-dataset` mode and the older detection mode share one file. The stop-sign and signal-head code is dead weight for this paper. Consider a cleaner release.
4. `blender_sign_dataset.py` defines `seg`, `slab`, `add_windows` and `add_frontage` twice (lines 543–603 and 693–753). Remove the copy.
5. Commit the working tree so results can cite a commit. Record Blender version, GPU, driver and seeds.
6. Ethics: the capture protocol photographs public streets near traffic; add a note on privacy (faces, plates) and on safe data collection.
