# M33 — Independent Video Evaluation and Ball Tracking

## Scope and verified inputs — 2026-12-17

M33 evaluated seven user-permitted, receipt-pinned Azure clips from YouTube
source `aQds7_Drif0`. They are separate 1920×1080, 25 FPS clips in
`https://tactiqaistorage.blob.core.windows.net/soccertrack-v2`; their verified
total is **53,913,437 bytes**. The source is not a confirmed original match
identity and has no proven overlap with M29–M32 training/validation footage.
It is therefore diagnostic unfamiliar footage, not independently labelled
held-out data.

No Gemini call, training run, model architecture change, Azure overwrite or
new Azure upload occurred during evaluation. Every clip was re-read against
its saved ETag, byte count and SHA-256 receipt. M30, M32 ImageNet and M32
M30-finetuned checkpoints used identical 960×540 letterbox preprocessing,
top-5 candidate decoding and thresholds 0.10/0.15/0.25.

## Automated comparison — no ground-truth accuracy claim

| frozen checkpoint | frames | top-5 candidate coverage | linked-path coverage | observed / predicted / interpolated / lost | inference FPS | longest lost gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M30 960 baseline | 1,775 | 71.66% | 17.80% | 42.25% / 28.06% / 4.90% / 24.79% | 15.94 | 81 frames |
| M32 ImageNet | 1,775 | 59.44% | 11.89% | 7.77% / 4.45% / 0.39% / 87.38% | 14.32 | 345 frames |
| M32 M30-finetuned | 1,775 | **82.99%** | **23.49%** | 36.90% / 22.87% / 5.18% / 35.04% | 11.53 | 148 frames |

Coverage is not precision, recall, F1, IoU or tracking accuracy. Candidate
boxes may be players, markings or other incorrect objects. A tracker state is
explicitly visual observation, prediction, interpolation or loss; it is not a
verified ball path. The first M33 v2 run accidentally omitted the decoder
score-to-tracker-confidence adapter, preventing strong-candidate reacquisition;
it remains preserved only as an invalid diagnostic. The corrected v3 table
above is the sole M33 tracking result.

### Per-clip M32 fine-tuned diagnostic

| clip range | frames | ≥0.15 candidate coverage | observed / lost | longest lost gap |
| --- | ---: | ---: | ---: | ---: |
| 07:28–07:40 | 300 | 73.3% | 117 / 89 | 30 |
| 08:40–08:52 | 300 | 65.7% | 73 / 142 | 84 |
| 09:20–09:25 | 125 | 94.4% | 56 / 9 | 6 |
| 09:32–09:39 | 175 | 61.7% | 38 / 89 | 43 |
| 10:31–10:41 | 250 | 84.8% | 138 / 12 | 12 |
| 16:36–16:46 | 250 | 90.8% | 138 / 35 | 31 |
| 19:20–19:35 | 375 | 64.3% | 95 / 246 | 148 |

## Visual evidence and interface

Open the **CV Lab** at `http://127.0.0.1:5173/?evaluation=m33`. The comparison
player uses the original 1920×1080 video with frame-synchronized overlays.
The ball trail shows up to two seconds of history and stops at a lost frame.
Solid white shows detection-supported segments. Dashed amber shows predicted
or interpolated segments. Player boxes and the trail are on by default.
Top-K candidate boxes are available through a toggle.

The existing YOLOX-S person detector and short-term tracker produced 23,514
image-space boxes across all 1,775 frames. The numbered IDs are temporary
tracks. Officials and other visible people can appear, and an ID can change
after occlusion. The seven new clips have unknown metric pitch positions.
Match Intelligence and the M31 annotation dataset have their own entry points.

The original 21 annotated comparison exports remain available under
`outputs/m33/azure_aqds7_drif0_v3/{model}/{recording_id}.mp4`. The synchronized
player reads the hash-verified source and the person overlay cache under
`outputs/m33/azure_aqds7_drif0_v3/overlays/{recording_id}/`.

Chrome verification covered playback, frame seeking, overlay toggles, keeping
the current playback time when changing models, and switching clips. All 21
model/clip timelines and seven source-video range responses were verified.
The frontend production build and 10 M30–M32 regression tests passed.

## Accuracy review requirement

None of the seven clips has valid independent continuous ball ground truth.
Consequently precision, recall, F1, box IoU, center error, correct tracking
coverage, false associations and reacquisition delay are **unmeasured**. The
next review batch must sample short sequences across all seven clips, record
frame-by-frame visible/not-visible/uncertain state and full-ball boxes, and
preserve interpolation solely as review assistance—not a label.

## Reproduction

```sh
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python \
  -m scripts.evaluate_m33_azure_clips

/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python \
  -m scripts.prepare_m33_overlay

scripts/start_backend_m23.sh
npm --prefix frontend run dev -- --host 127.0.0.1
```

## M34 recommendation

Prioritize a human-labelled continuous-sequence review set from these clips,
then measure confidence calibration and candidate selection/reacquisition.
The fine-tuned detector has more candidates than M30 but loses long tracks;
without labels we cannot distinguish genuine recall improvement from extra
false candidates. Do not retrain, promote or change production tracking until
that review establishes detection and association error separately.
