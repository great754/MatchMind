# M27 — Soccer Ball Dataset Expansion & Preparation

Status updated: 2026-11-29. **Dataset audit and temporal export are implemented; numerical frame target is met from existing human evidence, but the required independently identified match diversity and new-clip review are not yet met. One explicitly requested development-only M26 optimization pass completed; cross-match training, evaluation, selection and promotion remain blocked.**

## Reused preparation contract

M27 reuses the existing M25/M22 contract instead of making another annotation system:

- Native source pixels and source-coordinate `[x, y, width, height]` boxes.
- M25 append-only latest-human-revision handling, autosave, proposal overlays, accept/correct/reject, confirmed absence and uncertainty states.
- M22 three-frame human-only temporal context and source hash checks.
- Existing M22 and Gemini proposal provenance policy: proposals are suggestions, never targets.
- Existing Azure create-only, ETag and SHA-256 verification for the six M26 source clips.

`src/vision/dataset27/audit.py` consumes the consolidated M22 human dataset only once, consumes only each M25 task's latest human revision, and records the six M26 source units as unreviewed. It excludes M22 weak labels, Gemini/M22 proposal boxes, uncertain rows from supervised loss, and protected Giroud fitting.

## Actual audit result

`python -m scripts.audit_cv_m27` produced the following verified state after the first five M27 human decisions:

| Measure | Count |
| --- | ---: |
| Unique human-reviewed source frames | 221 |
| Visible ball | 208 |
| Confirmed not visible | 12 |
| Uncertain | 1 |
| Eligible human training rows | 220 |
| Duplicate source frames / duplicate images | 0 / 0 |
| Nearby source-frame pairs (≤2 frames apart) | 122 |
| M26 source recording units / source frames | 6 / 1,700 |
| Prepared M27 frames still awaiting review | 43 |

Human-label composition:

| Recording unit | Human-reviewed frames | Identity status |
| --- | ---: | --- |
| `test_match` | 62 | Unknown original match |
| `team_goal` | 61 | Unknown original match |
| `southampton` | 61 | Unknown original match |
| `tottenham_arsenal_long` | 32 | Identified: Tottenham–Arsenal |
| `m26_youtube_01_22_01_35` | 5 | Unknown original match |

The 184 M22 rows are 34 original model-blind human references plus 150 completed human-assisted review decisions. The 32 M25 rows are latest revisions, not all revision-history entries. The five M27 rows are latest human decisions, not Gemini or M22 proposals. The M26 YouTube clips are six distinct recording units from one source video with unverified underlying-match provenance; 43 prepared frames remain unreviewed.

## Prepared M27 review batch

The existing M25 review interface now also serves a separate **M27 six-clip human review** batch at [http://127.0.0.1:5173/?review=m25&dataset=m27](http://127.0.0.1:5173/?review=m25&dataset=m27). It contains **48 frames**: eight source-time-diverse frames from each of the six permitted M26 recording units. Every frame has its exact past-only `t-2`, `t-1`, `t` context. M22 supplied 121 suggestions on 45 frames. Gemini 3.1 Pro was then run for all **43 frames that were still unreviewed**, producing 29 valid box proposals; the five already-saved human reviews were deliberately left unchanged. Actual response-metadata usage totalled **$0.217174**. There is no M27 Gemini spending ceiling configured, and no suggestion is a label.

The backend was restarted and verified on 2026-11-29: `/health`, `/ready`, `/cv/m25/batches`, and `/cv/m25/batch?dataset=m27` all returned 200. The batch route reported 48 frames and is explicitly marked ready. Review decisions continue to use the existing automatic-save, automatic-next, back/correction and append-only revision history workflow. The five saved M27 decisions are now included in the current audit.

## Development-only M26 optimization attempt

Following an explicit request to try training, `scripts/train_cv_m26_development.py` completed one bounded CPU epoch on **220 eligible completed human rows** (208 visible and 12 confirmed not visible). It uses each row's stored past-only temporal pixels, excludes the uncertain row, excludes Giroud, and excludes every M22/Gemini proposal from supervision. The CPU-only runtime used a fixed 96×160 input view and completed **110 steps in 13.78 seconds**.

| Measured optimization value | Result |
| --- | ---: |
| Mean total training loss | 0.203766 |
| Mean heatmap classification loss | 0.171888 |
| Mean offset loss | 0.099094 |
| Mean size loss | 0.219688 |

The resulting checkpoint is an ignored local development artifact at `outputs/m26/m27_development_fit_v1/last.pt`. It has no validation score, no test score, no comparison against a baseline, no model-selection decision, no serving registration and no promotion. Training loss is not detector accuracy or evidence of generalization.

## Split and quality decision

The audit passed box, exact duplicate, stored past-only temporal-context and proposal/uncertainty-separation checks. It correctly **blocks** the match-level split: there is one independently identified match group, while M27 requires at least three for the minimum train/development/sealed-test experiment and targets five. Unknown clip names do not count as separate matches. The 122 nearby-frame pairs also mean a later diversity-aware selection is required; random frame splitting is prohibited. The one local optimization pass does not remove this block.

An ignored local export is written to `outputs/m27/temporal_human_only_v1.json`. Every exported row has three past-only source-context frames. No M26 training, threshold selection, model promotion, serving change, or analytics change occurs.

## Commands and tests

```sh
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python -m scripts.audit_cv_m27
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python -m unittest tests.test_cv_m25 tests.test_cv_m26 tests.test_cv_m27
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python -m scripts.train_cv_m26_development --epochs 1
npm --prefix frontend run build
```

On 2026-11-29 the focused M25/M26/M27 backend run completed **29 tests successfully**, and the frontend production build completed successfully. The live M27 image route also returned a 1920×1080 PNG (HTTP 200) for a prepared review frame. These checks do not turn model proposals into labels or authorize training.

## Remaining work before M26 training

1. Record verified original-match provenance for usable existing sources, without guessing identities.
2. Obtain permitted footage from at least two additional independently identified matches.
3. Prepare a M25-style human review batch from each source, retaining proposal provenance and temporal context.
4. Have a human review the frames; do not count suggestions or unreviewed clips.
5. Re-run the audit and assign whole original matches to train, development and sealed test.

Until those conditions are satisfied, the existing 221 reviewed frames are a valuable human-label inventory but not a valid cross-match M26 training/evaluation dataset.
