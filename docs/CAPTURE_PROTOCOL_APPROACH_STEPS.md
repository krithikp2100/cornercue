# Capture protocol B: step-counting (no tape on the ground)

Same goal and test as [CAPTURE_PROTOCOL_APPROACH.md](CAPTURE_PROTOCOL_APPROACH.md), but distance is measured by counting steps instead of laying out chalk marks. **1 step = 0.25 m.** This is faster, and it matches how the model would really be used (a person walking up to a corner), but the distances are less exact than a tape.

**Corner definition (unchanged):** the kerb line of the cross street along your walking path, where the sidewalk meets the cross street. Distance is positive before it, 0 at it, negative after it. 5 ft = 1.52 m, so the threshold is about **6 steps** (6 steps = 1.50 m, 7 steps = 1.75 m).

## 1. Calibrate your step (once, before you start)
A 0.25 m step is a short heel-to-toe step, shorter than a normal stride.
1. Lay a tape measure out 5 m on a flat sidewalk.
2. Walk it with your heel-to-toe step and count. It should take **20 steps**.
3. If you get 19 or 21, shorten or lengthen the step and repeat until three tries in a row give 20 steps.
4. Repeat on a 10 m stretch: it should be 40 steps (error under 0.25 m, i.e. one step).

Re-check the calibration at each corner on a few steps against the tape, because the step drifts with fatigue.

## 2. Camera setup (matches the training data)
| Setting | Value |
|---|---|
| Camera | iPhone 15 **1×**, Photo mode, no digital zoom |
| Height | 1.45–1.75 m, note the actual height per session |
| Pitch | Level within about ±1° (use Grid and Level overlay), do not tilt down |
| Heading | Looking straight along the sidewalk toward the cross street |
| Exposure/focus | Tap to lock AE/AF on the far end of the sidewalk |

## 3. Procedure: walk back from the kerb
Start at the kerb and count steps **backwards**, so the 0 m point is always exact and step errors build up on the far photos, where the model matters least.

1. Stand with the **toes of your leading foot on the kerb line** (0 steps). Take 2 photos (hold the phone directly above your toes, re-level between them).
2. Optional "past the kerb" photos: only if the corner ramp or sidewalk continues past the kerb line and there is no traffic, take 2 photos at **-2 steps (-0.5 m)**. Never step into the road for this; skip it if you cannot do it on the sidewalk.
3. Walk straight back **away** from the corner, counting steps. Stop and take 2 photos at each of these step counts:

| Steps from kerb | Distance (m) | Note |
|---|---|---|
| 0 | 0.00 | At the kerb |
| 1, 2, 3 | 0.25, 0.50, 0.75 | |
| 4, 5 | 1.00, 1.25 | |
| 6 | 1.50 | Just inside 5 ft |
| 7 | 1.75 | Just outside 5 ft |
| 8, 9, 10 | 2.00, 2.25, 2.50 | |
| 12, 14, 16 | 3.0, 3.5, 4.0 | |
| 20, 24 | 5.0, 6.0 | |
| 32, 40 | 8.0, 10.0 | |
| 60, 80 | 15.0, 20.0 | |

That is 21 distances, about 42 photos per corner. The photo order is the walk order (closest first), so name or note the first photo number.

4. At the farthest point, walk **forward** counting steps back to the kerb as a check: you should arrive with the toes at the kerb line (within 1 step). If you are more than 2 steps off, redo that corner.

## 4. How many
- At least 4 corners: 2 residential (stop sign), 2 signalised or downtown.
- At least 1 corner in different light (low sun or overcast).
- 1 mid-block spot with no cross street ahead: 5 photos with 40 steps (10 m) between them. All should come out "none".
- About 170 photos in total (more photos than protocol A, because there are more distances, but no chalk marks to lay out).

## 5. Record sheet
CSV, one row per photo: `file, steps, dist_m, camera_height_m, light, notes`, where `dist_m = steps * 0.25`.

Example: `photo-014.jpg, 6, 1.50, 1.6, sun, no cars`

Save as `data/real_photos/<corner>/distance_ground_truth.csv`, one folder per corner, with the photos beside it (`photo-001.jpg` = farthest). Do not commit the photos.

## 6. Known error and how I will handle it
- Step length error of 2% gives 0.2 m at 10 m and 0.4 m at 20 m. It is small near the kerb (under 0.05 m at 2 m), which is where the 5 ft decision is made.
- The phone is above your toes, not above the foot that is trailing. Keep the same stance on every photo.
- I will report results the same way as protocol A (confusion matrix, within-5-ft precision and recall, "within 5 ft" rate by distance). Photos beyond 40 steps are used for the "approaching" vs "none" check only, not for distance error.

## Safety
Do this when the cross street is quiet. Never step off the kerb, and skip any negative-distance photo where it would put you in the road.
