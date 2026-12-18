# T1 · test_match ball coverage and possession

Run on the local `test/t1` branch with the existing M32 fine-tuned checkpoint. No training, cloud writes, Gemini calls or changes to the serving pipeline.

[Watch all 541 frames](../outputs/t1/tracking.mp4) · [Six annotated stills](../outputs/t1/inspection.jpg) · [Native frame data](../outputs/t1/tracks.json) · [Sparse label checks](../outputs/t1/development_check.json)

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
