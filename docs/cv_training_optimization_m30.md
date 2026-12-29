# M30 — High-Resolution Ball Detection Training and Tracking Optimization

Status as of 2026-12-01: the controlled 640×360 and 960×540 high-resolution
experiments are complete. Neither M30 checkpoint is promoted or registered for
serving.

## Verified audit and root cause

All 315 eligible human-reviewed M22/M25/M27/M28 rows are retained. Gemini
labels are excluded. The M30 source/temporal audit passed: zero exact duplicate
images, zero duplicate recording/frame keys, and zero shared temporal input
frames between 298 clip-disjoint training rows and 17 validation rows. Only
Tottenham–Arsenal has independently recorded match identity, so this is a
preliminary clip-disjoint result, not independent generalization.

M29's 160×96 preprocessing directly stretched mixed source shapes and reduced
many balls to about one to three model pixels. This explains its zero box IoU:
correct-ish centers could not yield meaningful boxes. M30 now preserves aspect
ratio by letterboxing at 640×360 or 960×540, maps native boxes through that
transform, and inversely maps detections before native-coordinate scoring.

## Sanity experiments completed

Both 16-sample human-visible overfit tests use the unchanged M26 15-channel
ResNet-18/FPN architecture and pinned ImageNet ResNet-18 weights. They train
for 50 epochs, first freezing the backbone except the 15-channel input layer,
then fine-tuning later layers. The successful results prove that the revised
preprocessing, heatmap/offset/size targets, decoding and box regression can
learn ball boxes:

| resolution | selected epoch | precision | recall | F1 | mean IoU | CPU FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 640×360 | 50 | 1.000 | 1.000 | 1.000 | 0.774 | 11.63 |
| 960×540 | 46 | 1.000 | 1.000 | 1.000 | 0.793 | 6.03 |

These are memorization checks, not generalization measurements. MPS is built
into the cached PyTorch runtime but unavailable on this host; runs correctly
use CPU rather than silently changing runtime or buying compute.

## Completed full-data resolution comparison

Both runs used the same 315 human-reviewed labels, the same clip-disjoint
298/17 partition, the pinned ImageNet initialization, threshold (0.15),
native-coordinate scoring, and checkpoint-selection rule (F1, then IoU, then
validation loss). Each is therefore a controlled preliminary comparison, not
an independent match-generalization result.

| full human-only run | selected epoch | validation loss | precision | recall | F1 | mean IoU | mean center error (native px) | top-5 center recall | reported CPU FPS | training duration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640×360 `full_640_v1` | 15 | 0.16142 | 0.786 | 0.647 | 0.710 | 0.437 | 5.288 | 0.706 | 2.57 | 40.2 min |
| 960×540 `full_960_v1` | 35 | 0.14969 | 1.000 | 0.588 | 0.741 | 0.512 | 2.930 | 0.588 | 5.62 | 138.0 min |

The completed 960×540 run improves F1 by 0.031, mean IoU by 0.075 and mean
center error by 2.36 native pixels relative to the completed 640×360 run. Its
recall is lower by 0.059 (one fewer accepted true-positive at the fixed
threshold) and it takes 3.43 times as long to train. The 960 selected
checkpoint is `2e7b5e094aeb0fad257e10b89e282df05ebbf98ce13855603ee961b9999c355d`.
The reported FPS values are per-result evaluation measurements, not a
whole-pipeline real-time guarantee.

The 960×540 annotated held-out output was decoded after generation: 17 frames,
960×540, 2 FPS, with human boxes in green and top-five candidates in blue.
Both configurations substantially improve on M29's 0.303 F1 / 0.0 IoU, but
neither reaches the 80% precision, recall and F1 target. The higher-resolution
checkpoint remains an experimental candidate only; it is not served,
auto-selected, or represented as independently validated.

## Full-clip raw/tracking inspection

M30 now renders raw top-five candidates separately from the trajectory-linked,
camera-motion-estimated Kalman track. Azure bytes are ETag/SHA-256 pinned
before decoding. The first 13-second validation clip (325 frames) produced
both complete raw and tracked MP4s. Raw candidates occur in 269 frames. The
first linked-path-only attempt yielded one observation; the corrected causal
Kalman association considers the complete current candidate pool and produced
18 observed frames, 13 bounded predicted frames and 294 explicit lost frames.
No interpolation is relabelled as observation. This is a diagnostic state
count, not continuity accuracy: continuous ground truth is unavailable.

The second complete validation clip (475 frames) also has raw/tracked MP4s.
Its first conservative association had 392 raw-candidate frames but one
observed track frame, which motivated the corrected association. The corrected
renderer is the path for future clips. These local experimental videos are not
yet registered into frontend serving because no M30 checkpoint meets the
promotion target.

## Remaining evaluation work

The completed full-data training ran on CPU because the training runtime did
not expose MPS. The successful 960×540 overfit check does not substitute for
an independent test. More independently identified matches, human-reviewed
continuous ball trajectories, and a sealed match-disjoint test partition are
needed before claiming reliable cross-match detection or tracking performance.
The local raw/tracked diagnostic videos remain deliberately outside frontend
serving until a candidate has met the promotion criteria and a serving
integration has been separately verified.

## Commands and tests

```sh
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python \
  -m scripts.audit_cv_m30

/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python \
  -m scripts.train_cv_m30_highres --resolution 960x540 --epochs 50 \
  --output outputs/m30/full_960_v1

/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python \
  -m unittest tests.test_cv_m30 tests.test_cv_m29 tests.test_cv_m29_training
```

Focused M30 geometry/partition tests, M29 tests and M29 training tests pass
(seven tests). The M30 implementation preserves
observed versus predicted/interpolated/lost tracking states in the existing
M26 tracker; quantitative continuous tracking evaluation remains unavailable
without continuous human ground truth.
