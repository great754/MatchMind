# M26 — CourtVision temporal ball-detection adaptation

Date: 2026-11-28. Status: **research infrastructure implemented; real cross-match experiment blocked by labelled-data coverage.** This milestone does not change serving, canonical analytics, possession, passes, GSR alignment, Azure artifacts, or the promoted detector.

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

M26 requires at least three independently original-match groups for whole-match train, development, and sealed test. Consequently, no real M26 training, configuration A–E comparison, localization/track metric table, qualitative output, pass comparison, model selection, deployment, or promotion has been claimed. The earlier M25 same-match candidate remains historical development-only evidence, not an M26 result.

## Verification run

```sh
.venv/bin/python -m unittest tests.test_cv_m26
.venv/bin/python -m scripts.audit_cv_m26
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python -c \
  "import torch; from src.vision.temporal26.model import build_model; print({k:tuple(v.shape) for k,v in build_model()(torch.zeros(1,15,96,160)).items()})"
```

Result: 12 focused tests passed. They cover past-only boundaries, context spacing, RGB-motion construction, human-label uncertainty, heatmap targets, camera-compensated linking, Mahalanobis gating, bounded occlusion prediction, explicit reacquisition, state-preserving interpolation, metrics, protected data, and the match split gate.

## Required next step

Human-review gameplay frames from at least two additional known original matches. Keep each source match distinct, hold one entire match out until the end, and do not use Giroud for fitting, tuning, or model selection. Then run the M26 training/evaluation configurations against the untouched match-level holdout, inspect the generated qualitative panels, and retain the current serving detector unless the new candidate improves reviewed false positives as well as recall.
