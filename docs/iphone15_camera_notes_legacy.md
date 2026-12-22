# Capturing real photos with an iPhone 15 that match the synthetic dataset

The synthetic dataset (`blender_sign_dataset.py`) is rendered with a camera chosen to match the **iPhone 15 main (1x)
camera in 16:9**. If real photos are taken the way described here, a model trained on the renders sees the same
geometry (field of view, aspect ratio, eye height) on real images, and distance labels mean the same thing.

## What the render assumes

| Property | Synthetic dataset | iPhone 15 (1x, 16:9) |
|---|---|---|
| Lens model | ideal pinhole, no distortion | rectilinear when *Lens Correction* is on |
| Focal length | `--focal-mm 25` on a 36 mm-wide sensor | 24 mm equivalent (Apple's nominal figure) |
| Horizontal field of view | 71.5° | about 72° |
| Image size | 1280 x 720 (16:9) | crop to 16:9, resize to 1280 px wide |
| `fx = fy` (px) | 888.9 (`camera.json`) | about 0.69 x image width = 887 at 1280 wide |
| Camera height | 1.45 – 1.75 m | hold at eye / chest height |
| Pitch | 0° ± 0.7° (`--pitch-mean/--pitch-sigma`) | keep the phone **level**: turn on Settings > Camera > Grid > Level and shoot at 0°. The junction's distance is read from how far its near edge sits below the horizon, so pitch error is the main source of error for the `intersection` class (a 1° tilt moves the horizon by about 15 px) |
| Look | clean path-traced + mild noise and sharpening (`--no-phone-look` turns this off) | phone ISP: noise, sharpening, HDR |

Apple's "24 mm" is nominal; the true field of view differs by a degree or two between iOS versions and crop modes.
**Calibrate (below) rather than trust the table.**

## Camera settings

1. **Lens: 1x main camera.** Not 0.5x (ultra-wide). Not 2x: it is a crop of the main sensor with a different field of view.
   Don't pinch-zoom.
2. **Aspect ratio: 16:9** (Camera app, tap the arrow, choose 16:9). It crops the top and bottom and keeps the full width,
   so the horizontal field of view stays at about 72°. Alternatively shoot 4:3 and crop to 16:9 yourself. Crop, never stretch.
3. **Format:** default HEIF (12 or 24 MP) is fine. Convert to PNG/JPG and downscale **uniformly** to 1280 px wide afterwards.
4. **Settings → Camera:** keep *Lens Correction* **on**; turn **Live Photo off**; **flash off**; **Night mode off** (daylight);
   **Portrait off**; Photographic Style = Standard. Turn on **Grid** and use the level indicator.
5. **Orientation:** landscape.
6. **Exposure/focus:** tap and hold on the sign to lock AE/AF so exposure does not drift between shots.
7. **Video** (if you must): 4K, Standard stabilisation. **Avoid Action mode**: it crops and warps the frame, which changes
   the field of view. Photos are better for ground truth.

## Capture protocol

- **Subjects:** a stop sign (at a 4-way stop and mid-block) and a 4-way **intersection** (shoot it from the sidewalk as you walk
  toward it, with the whole near crosswalk edge in frame), to match the two classes (`stop`, `intersection`).
  The `intersection` label is the junction footprint: from the outer edge of the near crosswalk to the outer edge of the far one,
  and from one sidewalk's outer edge to the other's. Pedestrian signal heads are scene dressing only (no longer a class). The renders cover three scene types
  (`scene` column in `labels.csv`): `intersection` (downtown 4-way with signals or stop signs), `neighborhood` (US residential
  4-way stop: houses, lawns, grass parkway, no centre line, ALL WAY plaques, street-name blades) and `block` (mid-block stop
  sign). Crosswalks are US style, two parallel white lines, not zebra stripes. Capture a similar mix of settings.
- **Position:** walk toward the sign along the sidewalk. Take photos at forward distances from about **2.5 m to 35 m**,
  spread roughly evenly (the renders sample the range evenly), with the signal in frame and not heavily cut off.
- **Ground truth distance:** the standard iPhone 15 has **no LiDAR** (Pro models only), so measure with a laser rangefinder
  or measuring wheel. For a **stop sign**, `distance_m` is the **horizontal ground-plane range from the camera to the sign centre**,
  `sqrt(X² + Z²)`. Don't record the sloped 3D distance, and measure to the plate centre. For an **intersection**, `distance_m` is the
  **forward distance along your walking direction to the outer edge of the near crosswalk** (the nearer end of that edge if you are
  not square to it). Measure it along the sidewalk, not diagonally.
- **Record per photo:** file name, class (stop/intersection), distance (m), camera height (m), scene (`intersection`/`neighborhood`/`block`),
  lighting (sunny/overcast), and the 2D box (xmin, ymin, xmax, ymax) around the sign face / signal head after resizing.
  A CSV with the same column names as the synthetic `labels.csv` works.

## Calibrating

Print a checkerboard and photograph it 15–20 times from different angles in the **same mode** (1x, 16:9, Lens Correction on).
Run OpenCV `calibrateCamera` on the resized images. Check that `fx / image_width` is about 0.69 (about 888 px at 1280 wide).
If it is off by more than a few percent, either re-render the dataset with the matching `--focal-mm`
(`focal_mm = 36 * fx / 1280`) or rescale distances in the real data. Also check `FocalLengthIn35mmFilm` in the photo EXIF.

## Matching the renders to the phone

Rendering with the matched camera:

```
"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b -P blender_sign_dataset.py -- ^
    --out walk_signs_v3 --train-clips 40 --val-clips 8 --frames 24
```

Defaults are already phone-matched (`--focal-mm 25`, 1280 x 720, phone-style noise and sharpening on).
The generator writes `camera.json` with the exact intrinsics used. Use a different `--focal-mm` if your calibration says so.

## Caveats

- The render is a perfect pinhole; a real phone has small residual distortion, optical image stabilisation (the principal
  point moves slightly), and HDR/tone mapping. The noise and sharpening step covers only the first-order look.
- `train_distance.py` normalises box features with KITTI-360's image size (1408 x 376). For this camera the real size
  (1280 x 720) should be used.
- A model trained on one focal length will not transfer cleanly to another: apparent size scales with focal length, so keep
  the 1x lens and the 16:9 width-preserving crop for all real captures.
