# M29 — Temporal Ball Detector Training and Evaluation

Verified 2026-11-29. M29 uses the existing M26 ResNet-18/FPN temporal detector;
the architecture, serving model, canonical analytics and Azure artifacts were
not changed.

## Dataset and split audit

| authoritative latest human source | frames |
| --- | ---: |
| M22/M25 prior audited inventory | 216 |
| completed M27 review | 48 |
| completed M28 review | 60 |
| **total** | **324** |

The 324 latest decisions are 300 visible-ball frames, 15 confirmed
not-visible frames and nine uncertain frames. Uncertain observations are
preserved but excluded from fitting, leaving 315 eligible rows. All latest
M27/M28 decisions have valid native-coordinate state/box semantics and ordered
past-only three-frame context.

Only Tottenham–Arsenal has independently recorded original-match identity, so
this cannot be independently validated generalization. The preliminary split
uses 298 train rows and 17 validation rows. Validation contains complete M28
clip units `m28_youtube_02_03_02_16` and `m28_youtube_04_24_04_43`; all other
clip units train. It has zero shared recording IDs and zero shared temporal
input frames.

## Preliminary human-only training result

The unchanged `m26-past-only-rgb-motion-resnet18-fpn64-centre-offset-size-v1`
loaded its pinned ImageNet ResNet-18 SHA-256
`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.
Unverified Gemini labels were excluded. At 96×160 on CPU, epochs 1–2 froze the
backbone except the modified 15-channel input layer while fitting FPN/heads
(LR 0.0005); epochs 3–6 fine-tuned layer3/layer4 (LR 0.0001). Training-only
augmentation used shared-stack brightness/contrast, blur, JPEG compression and
occlusion.

| epoch | phase | train loss | validation loss | precision | recall | F1 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | frozen | 0.20976 | 0.17369 | — | 0.0000 | — |
| 2 | frozen | 0.14380 | 0.15233 | 0.3333 | 0.1176 | 0.1739 |
| 3 | fine-tune | 0.12870 | 0.14615 | 0.2500 | 0.1765 | 0.2069 |
| 4 | fine-tune | 0.12588 | 0.14299 | 0.3333 | 0.2941 | 0.3125 |
| 5 | fine-tune | 0.12066 | 0.14664 | 0.2667 | 0.2353 | 0.2500 |
| 6 | fine-tune | 0.11950 | **0.14066** | **0.3125** | **0.2941** | **0.3030** |

Epoch 6 was selected by validation loss. At fixed threshold 0.25 and eight
model-pixel center tolerance, it produced 5 TP, 11 FP, 12 FN; its mean
true-positive center error was 4.96 model pixels and CPU inference 11.82 FPS.
Mean true-positive box IoU was **0.0**, so box-size regression is a material
failure. The run took 112.42 seconds.

Ignored local artifacts are `outputs/m29/preliminary_clip_disjoint_v3/`:
`best.pt` SHA-256 `480df7e1455fda1ae1d0cddcb855d74898dd0a510eaab86d4bfd77eb7999e09b`,
`history.json`, `loss_curve.svg`, and an opened 17-frame 960×540/2-FPS
annotated MP4. Human boxes are green and predictions blue.

## Gemini provenance and quality gate

M28 has 45 current raw Gemini box proposals. They are review aids, not
training targets. Fifty-one human decisions were proposal-assisted, but a
reviewer's acceptance creates a human-verified label—not an automatic
pseudo-label. There are **zero** quality-controlled Gemini pseudo-labels for
the future second configuration.

The initial M28 run made 60 Gemini requests, 44 with valid boxes, at estimated
standard usage $0.99198. Eight full-outer-edge correction requests followed a
partial-box report. The local cache contains 75 response records with estimated
cumulative standard usage **$1.252128**. On those eight regenerated,
human-reviewed examples, mean IoU was 0.7713 (six at IoU >= 0.50), mean center
error 0.96 native pixels and median predicted/human area ratio 1.00. That is a
diagnostic subset, not independent calibration and not automatic acceptance.

## Diversity and split gate

Only `external_vibuxer_z4ny0atm95s8` (Tottenham–Arsenal) has recorded
independent match identity. M22 short clips and M26/M28 YouTube sources remain
explicitly unknown; six M28 clips are one video, not six matches. Giroud stays
protected from fitting. The completed full M27 audit found zero exact
duplicate source frames/images and 122 pairs within two source frames; random
or adjacent-frame splitting is prohibited. A cross-source M28 duplicate
comparison is still required before fitting.

Three independently identified matches at minimum for train/validation/sealed
test (ten remain targeted), 176 more human-reviewed frames to reach 500, and a
held-out Gemini calibration gate remain future dataset and independent-
evaluation goals. They did not block this declared preliminary fit.

## Verified command and remaining work

`.venv/bin/python -m scripts.audit_cv_m29` writes ignored evidence to
`outputs/m29/readiness_audit_v1.json`. The cached project runtime performed the
fit above. Nine focused M27/M29 tests passed. No serving change or promotion
was made.

1. Supply permissioned normal broadcast footage from at least nine more
   independently identified original matches, with stable match provenance.
2. Add at least 176 more human-reviewed, time-diverse frames, preserving native
   boxes and three-frame context.
3. Calibrate Gemini against held-out human data with predeclared visibility,
   localization, IoU and false-positive gates.
4. Re-audit and create fixed match-disjoint partitions; then compare the
   human-only and quality-controlled Gemini configurations on real unseen-match
   detection/tracking/FPS metrics and side-by-side videos.
