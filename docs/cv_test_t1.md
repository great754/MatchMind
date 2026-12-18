# T1 · test_match ball coverage and possession

Run on the local `test/t1` branch with the existing M32 fine-tuned checkpoint. No training, cloud writes, Gemini calls or changes to the serving pipeline.

[Watch all 541 frames](../outputs/t1/tracking.mp4) · [Six annotated stills](../outputs/t1/inspection.jpg) · [Native frame data](../outputs/t1/tracks.json) · [Sparse label checks](../outputs/t1/development_check.json)

## Short ball occlusions in the Computer Vision library

Open [Test Match](http://127.0.0.1:5173/computer-vision?clip=test_match) and choose **Next estimate**. The dashed cyan ring shows a possible ball location. Green indicates a detector observation. Around 15.64 seconds, the tracker follows player 68 for one missed frame before detection resumes. The regenerated videos are local at `outputs/t1/library/<id>/tracking.mp4`.

T1 fits motion relative to the same tracked player's feet using the most recent observations, adjusting for changes in player position and size. After confirmed possession it can estimate for up to 0.60 seconds. Consistent proximity alone allows up to 0.32 seconds. Ambiguous control, a fast release, loss of the player, a large motion jump or excluded footage can prevent or end a prediction. An incompatible detection immediately after a gap can veto the estimate offline. Estimates live in `ball_estimate` and never advance the 40-frame possession counter or feed back into detections.

Across 23 clips, 5,370 of 7,827 gameplay frames had observed positions (68.61%). T1 added 132 estimates across 43 gaps in 16 clips, giving 5,502 frames with either kind of location (70.30%). Of those estimates, one followed confirmed possession and 131 followed close proximity. The remaining 2,325 frames have no position. Only three estimated frames had human references and two were within 1% of the image diagonal. This is insufficient to measure accuracy.

For an internal motion check, we hid detections for 0.2 seconds at a time. The tracker supplied an estimate for the whole window in 51 of 663 cases. On those same 51 windows, median endpoint error relative to the withheld detector output was 0.76% of the diagonal following the player, 1.32% holding still and 2.26% using camera translation alone. This checks agreement with the detector on selected windows. Real occlusions and player ID switches still need continuous human verification.

With the existing T1 library, run the following from the project root. The refresh regenerates local timelines and annotated videos. Verification covered 8,051 video frames. All 30 T1 Python tests, 191 frontend unit tests and five T1 browser tests passed.

```sh
python -m scripts.publish_t1_library --refresh-occlusions
python -m scripts.verify_t1_library
python -m scripts.check_t1_occlusions
python -m unittest tests.test_t1_occlusion tests.test_t1_camera tests.test_t1_pitch tests.test_cv_t1_library tests.test_cv_t1
npm --prefix frontend test -- --run
(cd frontend && node_modules/.bin/playwright test --config playwright.t1.config.ts)
```

## Measured output

The Azure archive matched the M25 source receipt by ETag, byte count and SHA-256. The source is a square 1080×1080 broadcast crop at 24000/1001 FPS. There are 538 qualifying gameplay frames out of 541. All passed the HSV grass test (minimum 53.49%). Frames 26–28 failed the person count or size test. They remain marked EXCLUDED in the review video to retain source timing. They cannot supply detections, temporal context, player continuity or possession.

**Observed ball coverage reached 457/538 (84.94%)** at the M32 operating score of 0.15. Counting excluded frames in the denominator gives 457/541 (84.47%). Coverage means the linker selected an actual detector box. False positives can still count. There is no prediction-only or gap-filled credit. The same candidates through the M26 Kalman tracker at 0.15 produced 350 observations (65.06%). Offline linking added 107 observations, a 19.89 percentage point difference. It can use later frames and has no live latency guarantee.

| Minimum score | At least one candidate | T1 selected a box |
| --- | ---: | ---: |
| 0.10 | 501 | 476 |
| 0.15 | 481 | 457 |
| 0.25 | 440 | 419 |

The longest eligible loss was frames 120–137. The video shows a green circle and a one-second camera-adjusted white trail, with breaks when tracking loses the ball. A triangle indicates sustained possession. Start around 13.2 seconds to see track 68 approach the 40-frame threshold. It stayed closest within 45 native pixels for 58 consecutive observations from frames 317–374. The rule assigned possession on frames 356–374 (14.85–15.64 seconds), one 19-frame spell. Exactly 40 frames here take 1.67 seconds. No earlier frames received retroactive possession credit.

## Methods and limitations

- The gate requires at least 50% HSV turf, at least three pitch-side person boxes, median height at most 18% and maximum height at most 32% of the image. Player size is a wide-angle heuristic.
- The existing OpenCV Zoo YOLOX-S is a general person detector. T1 filters by foot-region turf and height. Sideline people can pass. The separate M32 ball-only detector uses 960×540 letterboxing and the same three-frame, 15-channel M26 input. Both model hashes are checked. T1 caches the top five candidates down to 0.05 in source pixels.
- Median optical flow translates previous player boxes before Hungarian matching. The reported velocities are residual pixels per second. Zoom, perspective and player-dominated flow can bias them. The offline ball path charges 0.65 for a new segment, allowing repeated lower-scoring hits to support reacquisition. It compares positions after removing estimated camera translation. It can bridge up to three missed frames without inventing measurements.
- HSV votes from the upper torso use nine recent observations per ID. The footage shows red and yellow kits with grey officials. Cyan gets its own label. The separate `clasico` preset maps blue or garnet to Barcelona, white to Real Madrid and cyan to referee. Only color tests cover this preset. Applying it to this clip would create false team identities.
- The run emitted 4,525 person boxes across 110 short track IDs, including 35 IDs lasting three observations or fewer. IDs can fragment or switch. These counts do not represent unique players. Referee estimates are excluded from possession. A missing ball, tie, out-of-range foot, changed ID or filtered frame breaks the consecutive count. Proximity alone cannot verify control.
- Of 72 prior M32 training labels from this clip, 71 were eligible, including 69 visible balls and two absent. 67 selections were within 1% of the native diagonal (15.27 px), with two missed visible balls. The other 467 qualifying frames lack these references. On a separate check of all six M32 training boxes rounding to nine pixels wide, five top-1 boxes had IoU above 0.68 at 0.15. Southampton frame 601 had no qualifying hit. No validation boxes rounded to nine pixels. Continuous accuracy, player identities, possession accuracy and nine-pixel performance on unseen matches remain unverified.

## Reproduction

Run from the repository root with the existing M32 weights, YOLOX-S cache, FFmpeg, Azure CLI login and M32 training manifests for the optional sparse checks. Generated videos and data stay under the ignored `outputs/t1/` directory. The scripts read the hash-verified source from a temporary download when no local cache exists.

```sh
PYTHON="$HOME/Library/Caches/TactiqAI/backend-m17/bin/python"
"$PYTHON" -m scripts.prepare_t1
"$PYTHON" -m scripts.run_t1
"$PYTHON" -m scripts.check_t1_labels
"$PYTHON" -m unittest tests.test_cv_t1 tests.test_cv_m26 tests.test_cv_m34 tests.test_cv_m32 tests.test_cv_m30
open outputs/t1/tracking.mp4
```

All 26 tests passed locally. A second association replay reproduced the exported data. All 541 rendered frames decoded at native size and speed. Each selected ball was present in that frame's candidate list. Each possession assignment satisfied the preceding 40-frame rule including the current frame. The next check is continuous human review on footage held out of M32 training.

## Interactive Computer Vision library

Open [Computer Vision](http://127.0.0.1:5173/computer-vision) from the workspace header, first-run match setup or CV Lab. The library includes the four original short CV recordings and the separate M26, M28 and M33 cuts. Full matches and pre-annotated SoccerTrack recordings stay in Match Intelligence.

- Select a thumbnail to play. Use the previous and next frame controls, change playback speed, or drag along the color-coded timeline. Green means a detector box was selected, orange means a gap, grey means filtered footage and blue marks a possession spell.
- Click a player box to pause, inspect the temporary ID and jump to its first appearance. Use **Players**, **Ball**, **Trail** and **Candidates** to change the overlays. **Annotated MP4** downloads a silent H.264 copy with player boxes, IDs, possession markers and the ball trail drawn into the footage.
- **Next gap** and **Longest ball gaps** seek to failures to select a ball. These can include true absence. Open **Detection details** to see raw and linked counts at 0.10, 0.15 and 0.25.
- **Compare clips** shows the filtered library and sorts by coverage. Its aggregate divides the total selected boxes by total eligible frames. The 0.15 baseline is the existing Kalman tracker run on the same filtered candidates.
- **Human checks** scores only eligible, definite human decisions. Pink outlines show the reference box. **Next reviewed miss** seeks to a reviewed visible ball where the selection was missing or outside the 1% diagonal tolerance. A wrong location on a visible frame counts as both a miss and a false positive. M32 training and preliminary validation results are separate. The Giroud check uses the frozen, model-assisted M23 development review. The M33 clips have no scored continuous references in this view. The M34 review queue and all source labels remain unchanged.

### Reproduction

From the repository root, with the existing Azure login, M25 source registry, three upload receipts, model caches and FFmpeg, run the following commands. The first command resumes detection per clip. The second renders the interactive data and the annotated MP4 files. Add `--without-references` when preparing previews without the existing human-label snapshots. Later, `--refresh-checks` updates the sparse checks without rerunning inference.

```sh
PYTHON="$HOME/Library/Caches/TactiqAI/backend-m17/bin/python"
"$PYTHON" -m scripts.prepare_t1_library
"$PYTHON" -m scripts.publish_t1_library
"$PYTHON" -m scripts.verify_t1_library
"$PYTHON" -m unittest tests.test_cv_t1_library tests.test_cv_t1 tests.test_cv_m26 tests.test_cv_m34 tests.test_cv_m32 tests.test_cv_m30
npm --prefix frontend run build
```

To serve the results, start `scripts/start_backend_m23.sh` and `npm --prefix frontend run dev` in separate terminals. With both running, execute `cd frontend && node_modules/.bin/playwright test --config playwright.t1.config.ts` for the live browser checks.

Files are local to `outputs/t1/library/<recording_id>/`. The read-only API lists the clips at `/cv/t1/catalog` and serves four assets per finished clip under `/cv/t1/<recording_id>/` — `video.mp4`, `tracking.mp4`, `tracks.json` and `poster.jpg`. Local previews preserve native dimensions and the frame clock. Azure source bytes are hash-verified and temporary for downloaded clips. Existing M33 sources and YOLOX detections were reused after checking their source, detector and frame metadata. M33 cached boxes omit person scores. The adapter uses the original acceptance floor in an unused tracker field and reports no invented person score.

The original test_match run retains its own shirt preset. Other clips use neutral HSV shirt estimates. They can include officials and sideline detections, so the closest track is a possession hypothesis. Camera translation cannot fully account for zoom or parallax. Sparse checks can overstate generalization, especially on training clips. The system uses the unchanged M32 weights for offline analysis. No Gemini call or Azure upload is required.

### Verified library results · 2026-12-18

T1 selected a detector box in **5,370 of 7,827 gameplay frames (68.61%)**. The Kalman baseline selected 3,530 (45.10%). Of 8,051 total frames, the filter excluded 224. 18 of 23 clips reached 60% output coverage. The run produced 98,317 person boxes and one estimated possession spell lasting 19 frames. Both video files per recording were checked for frame count, dimensions and speed. Each selected ball had detector support on that frame. No possession assignment violated the proximity rule.

The last column counts center matches among reviewed visible balls in eligible frames. A dash means no scored labels. Training examples are useful for diagnosis only. The protected Giroud sample is separate from training and was previously reviewed with proposals. None of these counts measures continuous tracking accuracy.

| Clip | Observed / eligible | T1 | Kalman | Boxes | Track IDs | Spells | Human check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [test_match](http://127.0.0.1:5173/computer-vision?clip=test_match) | 457/538 | 84.94% | 65.06% | 4,525 | 110 | 1 | 67/69 M32 training |
| [team_goal](http://127.0.0.1:5173/computer-vision?clip=team_goal) | 371/500 | 74.20% | 66.40% | 5,437 | 55 | 0 | 59/64 M32 training |
| [giroud](http://127.0.0.1:5173/computer-vision?clip=giroud) | 196/450 | 43.56% | 20.00% | 5,763 | 80 | 0 | 9/31 M23 protected development |
| [southampton](http://127.0.0.1:5173/computer-vision?clip=southampton) | 419/660 | 63.48% | 32.12% | 8,712 | 64 | 0 | 60/69 M32 training |
| [m26_youtube_01_22_01_35](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_01_22_01_35) | 224/307 | 72.96% | 53.75% | 4,792 | 40 | 0 | 12/15 M32 training |
| [m26_youtube_02_10_02_20](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_02_10_02_20) | 150/248 | 60.48% | 37.10% | 3,411 | 24 | 0 | 13/15 M32 training |
| [m26_youtube_02_34_02_46](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_02_34_02_46) | 210/298 | 70.47% | 27.85% | 4,395 | 61 | 0 | 9/14 M32 training |
| [m26_youtube_04_06_04_15](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_04_06_04_15) | 89/180 | 49.44% | 7.78% | 2,102 | 42 | 0 | 5/7 M32 training |
| [m26_youtube_07_00_07_10](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_07_00_07_10) | 147/217 | 67.74% | 35.02% | 3,180 | 43 | 0 | 12/15 M32 training |
| [m26_youtube_04_56_05_10](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_04_56_05_10) | 181/336 | 53.87% | 43.45% | 5,419 | 54 | 0 | 12/14 M32 training |
| [m28_youtube_01_05_01_21](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_01_05_01_21) | 346/400 | 86.50% | 75.25% | 4,267 | 59 | 0 | 18/19 M32 training |
| [m28_youtube_02_03_02_16](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_02_03_02_16) | 214/304 | 70.39% | 56.91% | 3,074 | 47 | 0 | 13/18 M32 validation |
| [m28_youtube_02_51_03_05](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_02_51_03_05) | 306/340 | 90.00% | 78.24% | 3,360 | 47 | 0 | 20/20 M32 training |
| [m28_youtube_03_33_03_55](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_03_33_03_55) | 386/550 | 70.18% | 52.36% | 7,942 | 83 | 0 | 19/20 M32 training |
| [m28_youtube_04_24_04_43](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_04_24_04_43) | 292/475 | 61.47% | 42.11% | 5,496 | 62 | 0 | 10/15 M32 validation |
| [m28_youtube_05_23_05_36](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_05_23_05_36) | 217/311 | 69.77% | 42.44% | 3,251 | 62 | 0 | 14/15 M32 training |
| [youtube_aQds7_Drif0_07_28_07_40](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_07_28_07_40) | 194/300 | 64.67% | 32.67% | 4,261 | 38 | 0 | — |
| [youtube_aQds7_Drif0_08_40_08_52](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_08_40_08_52) | 169/238 | 71.01% | 32.77% | 3,676 | 53 | 0 | — |
| [youtube_aQds7_Drif0_09_20_09_25](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_09_20_09_25) | 101/125 | 80.80% | 42.40% | 1,430 | 15 | 0 | — |
| [youtube_aQds7_Drif0_09_32_09_39](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_09_32_09_39) | 90/175 | 51.43% | 21.71% | 2,199 | 39 | 0 | — |
| [youtube_aQds7_Drif0_10_31_10_41](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_10_31_10_41) | 199/250 | 79.60% | 50.80% | 3,076 | 30 | 0 | — |
| [youtube_aQds7_Drif0_16_36_16_46](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_16_36_16_46) | 200/250 | 80.00% | 59.20% | 2,902 | 40 | 0 | — |
| [youtube_aQds7_Drif0_19_20_19_35](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_19_20_19_35) | 212/375 | 56.53% | 18.13% | 5,647 | 57 | 0 | — |

### Verification and interpretation

All 32 Python tests, 189 frontend tests and three live browser tests passed. The production frontend build passed. Browser checks opened each of the 23 clips, sought to the middle frame, checked the displayed coverage and requested a byte range from each annotated MP4. The separate media verifier decoded all 46 videos.

Of the reviewed visible balls on eligible frames, T1 located 320 of 356 on training examples, 23 of 33 on the preliminary M32 validation examples and 9 of 31 on protected Giroud footage. Giroud had 13 selections across those 31 frames, including four outside the center tolerance. Use **Next reviewed miss** there to inspect errors. The seven M33 clips still need continuous human references to evaluate accuracy on that footage.


## Camera motion recovery · 2026-12-18

[Open Test Match](http://127.0.0.1:5173/computer-vision?clip=test_match) and seek to 00:06.46 (display frame 156). Select **Pitch lines** and expand the map. Amber marks a **Motion estimate**. The panel shows the nearest reference frame, elapsed time and estimated displacement of the view center in reference-image pixels. Positive x points right and positive y points down. This measures framing change, including pan and zoom. It does not measure physical camera travel. The map uses existing T1 player feet and ball centers.

The updated map covers **7,238 of 7,827 eligible gameplay frames (92.47%)**, up from 6,174 (78.88%). Every clip reaches at least 80%. Of the 7,238 mapped frames, 1,083 use the new motion estimates. The recovery pass rejected 19 previous fits in the M33 16:36–16:46 clip where the camera projected the players off the pitch. The net gain is 1,064 frames. Of 8,051 decoded frames, 224 are still filtered and 589 eligible frames are unmapped. The largest remaining Test Match gap spans zero-based frames 335–420. The source videos, annotations, T1 detections, possession and all other non-pitch timeline fields stayed unchanged.

The offline pass tracks static features on and around the field, excluding player boxes and common broadcast graphics. It checks forward and backward optical flow and estimates a robust translation, rotation and scale. It can retry with the T1 pan measurement as an initial guess. Each missing frame uses the accumulated inverse image movement from an existing reference, or the corresponding backward estimate from a later reference. Where both are available the estimates must agree over the visible field. A fresh estimate cannot reset its own time limit. Known cuts, unsupported motion, implausible geometry, excessive travel and conflicting estimates stop recovery. Slow motion can continue up to three seconds, or four with recent touchline support. Filtered frames never display positions.

### Simulated loss of camera fit

The check hides the camera fits after the first frame in windows with existing mappings and tests forward recovery. It compares projected player foot positions with the hidden last fit, taking the median within each frame and then across paired windows. The comparison excludes windows where recovery abstained. The hidden fits can themselves use motion and share model errors. These are internal agreement checks, with no independent metric ground truth.

| Gap | Recovered / tried | Holding the previous fit | Motion recovery |
| --- | ---: | ---: | ---: |
| 0.5 s | 428 / 437 | 2.070 m | 0.239 m |
| 1.0 s | 156 / 162 | 4.071 m | 0.297 m |

### Regenerate and verify

After preparing the T1 library, run the following from the repository root. Omit `--recompute-motion` to reuse the local camera cache. Add `--clip test_match` for a single clip. The analysis is available in the interactive map, with no change to the MP4 files.

```sh
PYTHON="$HOME/Library/Caches/TactiqAI/backend-m17/bin/python"
"$PYTHON" -m scripts.prepare_t1_pitch --device mps --recompute-motion
"$PYTHON" -m scripts.check_t1_camera
"$PYTHON" -m unittest tests.test_t1_camera tests.test_t1_pitch tests.test_cv_t1_library tests.test_cv_t1
npm --prefix frontend run build
npm --prefix frontend test -- --run
(cd frontend && node_modules/.bin/playwright test --config playwright.t1.config.ts)
```

All 24 focused Python tests, 191 frontend tests and four live browser tests passed. The production build passed with the existing bundle-size warning. Recomputing Test Match motion reproduced its cache byte for byte. Replaying the new recovery on the saved baseline reproduced all 23 published timelines. Chrome checked seeking and playback across the library, forward and backward estimates, a missing camera fit and a filtered frame.

| Clip | Previous mapped | Updated mapped / gameplay | Motion estimates | Coverage |
| --- | ---: | ---: | ---: | ---: |
| [test_match](http://127.0.0.1:5173/computer-vision?clip=test_match) | 269 | 431 / 538 | 162 | 80.11% |
| [team_goal](http://127.0.0.1:5173/computer-vision?clip=team_goal) | 456 | 462 / 500 | 6 | 92.40% |
| [giroud](http://127.0.0.1:5173/computer-vision?clip=giroud) | 442 | 450 / 450 | 8 | 100.00% |
| [southampton](http://127.0.0.1:5173/computer-vision?clip=southampton) | 600 | 632 / 660 | 32 | 95.76% |
| [m26_youtube_01_22_01_35](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_01_22_01_35) | 293 | 303 / 307 | 10 | 98.70% |
| [m26_youtube_02_10_02_20](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_02_10_02_20) | 246 | 248 / 248 | 2 | 100.00% |
| [m26_youtube_02_34_02_46](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_02_34_02_46) | 206 | 280 / 298 | 74 | 93.96% |
| [m26_youtube_04_06_04_15](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_04_06_04_15) | 94 | 147 / 180 | 53 | 81.67% |
| [m26_youtube_07_00_07_10](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_07_00_07_10) | 159 | 217 / 217 | 58 | 100.00% |
| [m26_youtube_04_56_05_10](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_04_56_05_10) | 180 | 310 / 336 | 130 | 92.26% |
| [m28_youtube_01_05_01_21](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_01_05_01_21) | 248 | 343 / 400 | 95 | 85.75% |
| [m28_youtube_02_03_02_16](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_02_03_02_16) | 237 | 299 / 304 | 62 | 98.36% |
| [m28_youtube_02_51_03_05](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_02_51_03_05) | 239 | 340 / 340 | 101 | 100.00% |
| [m28_youtube_03_33_03_55](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_03_33_03_55) | 456 | 506 / 550 | 50 | 92.00% |
| [m28_youtube_04_24_04_43](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_04_24_04_43) | 386 | 430 / 475 | 44 | 90.53% |
| [m28_youtube_05_23_05_36](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_05_23_05_36) | 219 | 273 / 311 | 54 | 87.78% |
| [youtube_aQds7_Drif0_07_28_07_40](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_07_28_07_40) | 262 | 267 / 300 | 5 | 89.00% |
| [youtube_aQds7_Drif0_08_40_08_52](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_08_40_08_52) | 199 | 227 / 238 | 28 | 95.38% |
| [youtube_aQds7_Drif0_09_20_09_25](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_09_20_09_25) | 125 | 125 / 125 | 0 | 100.00% |
| [youtube_aQds7_Drif0_09_32_09_39](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_09_32_09_39) | 175 | 175 / 175 | 0 | 100.00% |
| [youtube_aQds7_Drif0_10_31_10_41](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_10_31_10_41) | 250 | 250 / 250 | 0 | 100.00% |
| [youtube_aQds7_Drif0_16_36_16_46](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_16_36_16_46) | 135 | 216 / 250 | 100 | 86.40% |
| [youtube_aQds7_Drif0_19_20_19_35](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_19_20_19_35) | 298 | 307 / 375 | 9 | 81.87% |

## Original pitch mapping baseline · 2026-12-18

[Open a fully mapped example](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_09_20_09_25). The map sits beside the video on desktop and below the controls on small screens. Expand it with the arrows, select a player in either view, and enable **Pitch lines** to check the estimated geometry against the video. The light area shows the camera footprint on a 105 × 68 m pitch. Green segments below the map mark frames with a transform. **Next mapped frame** skips gaps and wraps at the end. The downloadable MP4 retains the original T1 overlays. The map is interactive in the browser.

The first pass mapped the pitch on **6,174 of 7,827 eligible frames (78.88%)** across all 23 clips. The in-bounds projections include 74,689 player observations and 4,030 ball detections. These figures measure availability. Independent metre-level accuracy is unknown. The map projects player feet and ball centers onto the ground. Airborne balls, boxes cut off at the frame edge, occlusion and camera drift can all cause errors. No projection fills a missing detection.

The four originals reuse frozen M8 camera matrices after source, clock and frame-file checks. The other 19 clips use the local TVCalib checkpoint on every twelfth preview frame and the final frame. Two initial camera poses are fitted to line and arc pixels with a projective correction for cropped broadcasts. The fit checks separate pixels from the same segmentation, consistency between starts and the visible footprint. Player-masked optical flow carries estimates for up to one second from each anchor. Missing motion support or conflicting forward and backward estimates leave gaps. No changes were made to the player, ball or possession results.

### Reproduce the pitch view

After publishing the T1 library, run these commands from the project root. The camera pass writes the optional pitch field into each local tracks.json. Existing previews, MP4 downloads, source annotations and frozen checkpoints are unchanged. Add `--clip test_match` for a single recording. The default device is CPU. The full run used Apple MPS for segmentation.

```sh
PYTHON="$HOME/Library/Caches/TactiqAI/backend-m17/bin/python"
"$PYTHON" -m scripts.prepare_t1_pitch --device mps
"$PYTHON" -m unittest tests.test_t1_pitch tests.test_cv_t1_library tests.test_cv_t1
npm --prefix frontend run build
npm --prefix frontend test -- --run
(cd frontend && node_modules/.bin/playwright test --config playwright.t1.config.ts)
```

The build passed with a bundle-size warning. All 17 focused Python tests, 191 frontend tests and four live browser tests passed. Chrome opened and sought every clip and checked that a mapped frame showed selectable players. The interactive test also checked pitch lines, shared selection, filtered frames and the jump to the next mapping.

| Clip | Mapped / gameplay | Coverage |
| --- | ---: | ---: |
| [test_match](http://127.0.0.1:5173/computer-vision?clip=test_match) | 269 / 538 | 50.00% |
| [team_goal](http://127.0.0.1:5173/computer-vision?clip=team_goal) | 456 / 500 | 91.20% |
| [giroud](http://127.0.0.1:5173/computer-vision?clip=giroud) | 442 / 450 | 98.22% |
| [southampton](http://127.0.0.1:5173/computer-vision?clip=southampton) | 600 / 660 | 90.91% |
| [m26_youtube_01_22_01_35](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_01_22_01_35) | 293 / 307 | 95.44% |
| [m26_youtube_02_10_02_20](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_02_10_02_20) | 246 / 248 | 99.19% |
| [m26_youtube_02_34_02_46](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_02_34_02_46) | 206 / 298 | 69.13% |
| [m26_youtube_04_06_04_15](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_04_06_04_15) | 94 / 180 | 52.22% |
| [m26_youtube_07_00_07_10](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_07_00_07_10) | 159 / 217 | 73.27% |
| [m26_youtube_04_56_05_10](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_04_56_05_10) | 180 / 336 | 53.57% |
| [m28_youtube_01_05_01_21](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_01_05_01_21) | 248 / 400 | 62.00% |
| [m28_youtube_02_03_02_16](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_02_03_02_16) | 237 / 304 | 77.96% |
| [m28_youtube_02_51_03_05](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_02_51_03_05) | 239 / 340 | 70.29% |
| [m28_youtube_03_33_03_55](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_03_33_03_55) | 456 / 550 | 82.91% |
| [m28_youtube_04_24_04_43](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_04_24_04_43) | 386 / 475 | 81.26% |
| [m28_youtube_05_23_05_36](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_05_23_05_36) | 219 / 311 | 70.42% |
| [youtube_aQds7_Drif0_07_28_07_40](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_07_28_07_40) | 262 / 300 | 87.33% |
| [youtube_aQds7_Drif0_08_40_08_52](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_08_40_08_52) | 199 / 238 | 83.61% |
| [youtube_aQds7_Drif0_09_20_09_25](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_09_20_09_25) | 125 / 125 | 100.00% |
| [youtube_aQds7_Drif0_09_32_09_39](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_09_32_09_39) | 175 / 175 | 100.00% |
| [youtube_aQds7_Drif0_10_31_10_41](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_10_31_10_41) | 250 / 250 | 100.00% |
| [youtube_aQds7_Drif0_16_36_16_46](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_16_36_16_46) | 135 / 250 | 54.00% |
| [youtube_aQds7_Drif0_19_20_19_35](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_19_20_19_35) | 298 / 375 | 79.47% |
