# Capture protocol: real photos for testing the approach model

Goal: measure how well `approach_head.pt` tells "approaching" from "within 5 ft" of the corner, using real iPhone 15 photos with a known distance to the corner.

**Definition of "the corner" (must be used for every photo):** the kerb line of the cross street, where the sidewalk you are walking along meets the cross street, measured along your walking path. Distance is positive before it, 0 at it, negative after it. 5 ft = 1.52 m.

## Equipment
- iPhone 15, **1× camera** (not 0.5×, 2× or Portrait). Photo mode, 4:3 or 16:9 both fine (the pipeline reads EXIF). No digital zoom.
- Tape measure (5 m+) or a measuring wheel, and chalk or tape for marks. Sidewalk chalk is easiest.
- Grid/Level overlay on (Settings > Camera > Grid, Level) so you can keep the phone level.

## Camera setup (matches the training data)
| Setting | Value |
|---|---|
| Height | 1.45–1.75 m (eye or chest height). Note the actual height per session. |
| Pitch | Level, within about ±1°. Use the Level overlay. Do **not** tilt down to keep the kerb in view. |
| Heading | Looking straight along the sidewalk, toward the cross street. |
| Exposure/focus | Tap to lock AE/AF on the far end of the sidewalk. |

## Marking the distances (once per corner)
1. Find the kerb line of the cross street along your path. This is where the sidewalk ends and the gutter/road edge begins (with a ramp, the top of the ramp where the slope starts).
2. Mark it as **0 m** with chalk across the walking path.
3. Measuring back along the path from 0 m, mark: **20, 15, 10, 7.5, 5, 4, 3, 2.5, 2, 1.5, 1, 0.5 m**. Also mark **−1 m** and **−2 m** beyond the kerb if it is safe (no traffic; do not step into the road).
4. The 5 ft threshold is **1.52 m**, so the 1.5 m and 2.0 m marks are the most important: they sit on either side of it.

## Shooting
- Stand with the **phone lens directly above each mark** (hold the phone over the chalk line, not your feet).
- Take **2 photos per mark** (re-level between them).
- Shoot in order far to near, as if walking up.
- Wait for no cars/people in the way of the kerb if possible, but also take a few with traffic on purpose.
- Name files as you go, or note the first and last photo number per corner so the order can be matched to the marks.

## How many
- **At least 4 corners**, in these mixes: 2 residential (stop sign), 2 signalised or downtown.
- Include 1 corner in different light (low sun or overcast).
- Plus **1 mid-block location** with no cross street ahead: 5 photos at 10 m steps. These should all come out "none".
- A corner has 14–16 marks x 2 photos = about 30 photos. 4 corners + the mid-block spot = about 125 photos.

## Record sheet (CSV, one row per photo)
`file, dist_m, camera_height_m, light` (sun/overcast/low). For `dist_m` write `none` if there is no corner ahead, `unmeasured` if there is one but you did not measure it.

Example: `photo-012.jpg, 1.5, 1.6, sun`

Save it as `data/real_photos/<corner>/distance_ground_truth.csv`, one folder per corner, with the photos next to it (`photo-001.jpg` = farthest). Do not commit the photos (large, personal).

## What I will report
- Confusion matrix over none / approaching / within 5 ft / past.
- Within-5-ft precision and recall.
- Probability of "within 5 ft" by true distance (the 1.5 m and 2.0 m marks show the blur around the threshold).
- Error of the regressed distance at each mark.

## Safety
Do this when the cross street is quiet. Never step off the kerb to measure, and mark negative distances only where it is safe.
