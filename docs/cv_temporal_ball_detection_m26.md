# M26 — CourtVision temporal ball-detection adaptation

Status updated: 2026-11-29. Status: **six Azure CV recording units verified and run end-to-end; one M27 development-only optimization epoch completed, while real cross-match evaluation remains blocked by labelled-data coverage.** This milestone does not change serving, canonical analytics, possession, passes, GSR alignment, Azure artifacts, or the promoted detector.

## CourtVision audit and boundary

The inspected read-only source was [CourtVision](https://github.com/aiden-guan/courtvision), commit `581f67e82c9e271751baffb62046cee4e1e94902` (2026-11-15), under its MIT License. The inspection covered `perception/student.py`, `ball.py`, `tracker.py`, `ball3d.py`, and the architecture/training/benchmark documentation.

Useful high-level patterns are: past-only temporal frames, a centre heatmap plus sub-cell offset, and keeping tracking uncertainty separate from observations. M26 is a new isolated TactiqAI implementation; it does not copy CourtVision code, load CourtVision weights, download its data, alter that repository, or use basketball training data.

CourtVision-specific components are unsuitable for this task: basketball people/rim/court semantics, shot/possession rules, gravity and monocular 3D assumptions, and court calibration. M26 intentionally implements no 3D ball trajectory or metric height claim.

## Implemented M26 components

- `src/vision/temporal26/sampling.py`: configurable source-FPS spacing, three frames `t-2,t-1,t`, no future image, and epoch-boundary repeat semantics.
- `src/vision/temporal26/model.py`: a lazy 15-channel ResNet-18/FPN heatmap/offset/size definition. Inputs are three RGB frames plus two *past-only* RGB differences. The motion channels start at zero when ImageNet initialization is used; no model is silently downloaded.
- `src/vision/temporal26/supervision.py`: visible-ball heatmap and offset/size targets. Human `uncertain` has zero positive and zero negative supervision; only human-confirmed `not_visible` creates full-frame negative loss.
- `src/vision/temporal26/linking.py`: offline dynamic-programming links of actual visual candidates with optional median feature-translation compensation. It creates no visual box.
- `src/vision/temporal26/tracking.py`: six-state image-space Kalman tracker, Mahalanobis gate, player-box occlusion allowance, explicit strong-candidate reacquisition and bounded two-sided offline gap interpolation.
- `src/vision/temporal26/evaluation.py`: separate detection/localization and track metrics. Predicted and interpolated points cannot count as detections.
- `src/vision/temporal26/visualize.py`: baseline/temporal/tracker panel with observed green, predicted amber, interpolated blue and lost red provenance. It is ready for a qualified experiment; no misleading panel was generated from an untrained model.
- `src/vision/temporal26/dataset.py` and `scripts/audit_cv_m26.py`: consume only latest completed M25 human revisions, reject proposal targets, retain uncertain rows without negative supervision, keep Giroud protected, and enforce whole-original-match splitting.

The M26 model definition was smoke-run locally with a zero input: `1×15×96×160` produced heatmap `1×1×24×40`, offset `1×2×24×40`, and size `1×2×24×40`. That verifies tensor compatibility only, not detection accuracy.

## Actual data audit

`python -m scripts.audit_cv_m26` produced:

| Measure | Actual result |
| --- | --- |
| Latest human M25 revisions | 32 |
| Visible / not-visible / uncertain | 27 / 4 / 1 |
| Original-match groups | 1: `external_vibuxer_z4ny0atm95s8` (Tottenham–Arsenal) |
| Proposal boxes used as training targets | No |
| Uncertain rows used as negatives | No |
| Giroud rows in M26 fitting | 0 |
| Cross-match split / A–E experiment | Blocked |

M26 requires at least three independently original-match groups for whole-match train, development, and sealed test. After the explicit M27 request, one non-evaluated CPU development epoch optimized the architecture on 220 eligible human rows at 96×160 (mean training loss 0.203766); its local checkpoint is ignored and unregistered. It has no validation/test metric, baseline comparison, configuration A–E comparison, localization/track metric table, qualitative output, pass comparison, model selection, deployment, or promotion. The earlier M25 same-match candidate remains historical development-only evidence, not an M26 result.

## Verified Azure YouTube evaluation clips

With the user's stated permission, the permitted YouTube source ID `VzpDt1JsASw` was downloaded once to a private temporary directory, then six exact re-encoded clips were made and uploaded **create-only** to `tactiqaistorage / soccertrack-v2`. The full source was not uploaded and was automatically deleted when preparation ended. Every clip was full-readback SHA-256 and ETag verified before the receipt was written locally under ignored `outputs/m26/`.

| Requested source time | Frames / format | Bytes | SHA-256 prefix |
| --- | --- | ---: | --- |
| 01:22–01:35 | 325, 1920×1080, 25 FPS | 7,820,521 | `8089c61578a0` |
| 02:10–02:20 | 250, 1920×1080, 25 FPS | 6,812,998 | `5a39d401e0b2` |
| 02:34–02:46 | 300, 1920×1080, 25 FPS | 6,672,947 | `9382ea3d41a` |
| 04:06–04:15 | 225, 1920×1080, 25 FPS | 6,929,283 | `bf64ed177946` |
| 07:00–07:10 | 250, 1920×1080, 25 FPS | 8,891,514 | `947c06876b7` |
| 04:56–05:10 | 350, 1920×1080, 25 FPS | 8,768,199 | `89efa15bd3cf` |

Total: **six clips, 68 seconds, 1,700 frames, 45,796,462 bytes**. A read-only operational evaluation re-downloaded each ETag-pinned blob temporarily, rechecked its hash, decoded all 1,700 frames, and ran three real-frame probes per clip (18 probes). The frozen M25/M22 *development-only* proposal source yielded 174 raw candidates, 49 of which passed its existing visual gates. Those counts are neither detections nor football statistics: the clips have no human ground truth. M26’s untrained architecture path accepted all 18 inputs and yielded its expected `1×1×270×480` heatmaps plus offset/size heads. It has not been trained, selected or promoted.

All six requested windows are from one source video and therefore form **one candidate source group, not six independent matches**. Its underlying original-match provenance must be recorded before it can count toward a match-level split. They improve evaluation coverage after human review but do not satisfy the M26 three-match split requirement by themselves.

The six clips are nevertheless registered as **six distinct M26 CV recording units** in `configs/training/cv_m26_youtube_sources.json`: `m26_youtube_01_22_01_35`, `m26_youtube_02_10_02_20`, `m26_youtube_02_34_02_46`, `m26_youtube_04_06_04_15`, `m26_youtube_07_00_07_10`, and `m26_youtube_04_56_05_10`. They are intentionally excluded from serving and supervised fitting until human review is complete.

### Full M26 architecture run

The newly created M26 model was run over **all 1,700 frames** of the six distinct recording units at a 640×360 inference view on MPS. Media SHA/ETag checks and full decode completed for every unit. This is an operational success, but a semantic failure by design: the untrained architecture's heatmap peak was ≥0.05 on **every one of 1,700 frames** (per-clip means 0.674–0.713). These activations do **not** identify footballs, and no candidate, tracker, pass, goal or statistic was generated from them. This run proves the model path works and proves that it must be trained only from human labels before it can be evaluated as a detector.

## Verification run

```sh
.venv/bin/python -m unittest tests.test_cv_m26
.venv/bin/python -m scripts.audit_cv_m26
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python -c \
  "import torch; from src.vision.temporal26.model import build_model; print({k:tuple(v.shape) for k,v in build_model()(torch.zeros(1,15,96,160)).items()})"
```

Result: 12 focused tests passed. They cover past-only boundaries, context spacing, RGB-motion construction, human-label uncertainty, heatmap targets, camera-compensated linking, Mahalanobis gating, bounded occlusion prediction, explicit reacquisition, state-preserving interpolation, metrics, protected data, and the match split gate.

The verified importer and read-only operational check are:

```sh
.venv/bin/python -m scripts.prepare_m26_youtube_clips --url 'https://www.youtube.com/watch?v=VzpDt1JsASw&t=9s'
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python -m scripts.evaluate_m26_youtube_clips
```

The importer refuses an existing receipt or blob overwrite. The evaluator makes no Azure writes and creates no labels.

The full six-recording operational run is reproducible with:

```sh
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python -m scripts.run_m26_youtube_full
```

## Required next step

Human-review gameplay frames from at least two additional known original matches. Keep each source match distinct, hold one entire match out until the end, and do not use Giroud for fitting, tuning, or model selection. Then run the M26 training/evaluation configurations against the untouched match-level holdout, inspect the generated qualitative panels, and retain the current serving detector unless the new candidate improves reviewed false positives as well as recall.
