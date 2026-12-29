# M31 — Large-Scale Gemini-Assisted Dataset Expansion

Status as of 2026-12-06: the immutable Azure extraction completed and the
180-frame human calibration queue is open. It contains only frames curated as
`broadcast_gameplay`; the original conservative screen evidence is retained.
Gemini work is resumable from cache; no pseudo-labels are accepted or
materialized.

## Implemented, not yet claimed as data

`scripts/prepare_cv_m31_dataset.py` defines three restart-safe dataset-only
phases:

1. `prepare` reads immutable Azure blobs under their recorded ETag and
   SHA-256, extracts exactly 1,000 unique native-dimension candidates, and
   saves each candidate's ordered `t-2`, `t-1`, `t` context. It uses a 700 / 20
   allocation: 700 samples from the existing long Tottenham–Arsenal broadcast
   and 20 samples from each of the other 15 existing non-Giroud recording
   units. The current context image is reused as the annotation image, avoiding
   a fourth duplicate file.
2. `gemini` sends only cached three-frame requests to Gemini 3.1 Pro. It asks
   for current-frame visibility, full-outer-edge box, uncertainty and a 0–1
   confidence score. Raw responses, token usage, response hashes and estimated
   cost are retained. Proposals are explicitly not labels.
3. `report` compares latest human corrections with Gemini's exact accepted
   full-ball proposal. A confidence band needs at least 30 reviewed examples
   and measured 95% full-box precision before it is *eligible*. Even then this
   script materializes zero pseudo-labels: enabling use requires a later,
   separately audited decision.

The existing review UI exposes only the representative 180-image slice
(`?review=m25&dataset=m31`), not all 1,000 candidates. It is open: Gemini
completed proposals for all 180 review frames. The queue is curated to
`broadcast_gameplay` after the initial conservative green-coverage screen put
ten normal broadcast frames in `uncertain`; the preserved `selection_screen`
field records that earlier automation. The UI preserves append-only human
revisions, proposal acceptance/rejection, manual redraw, visibility decisions
and source/frame filtering.

## Verified source inventory and limits

There are 16 permitted, non-Giroud Azure recording units used by M31:
the existing long Tottenham–Arsenal broadcast, three existing short clips,
six M26 clips and six M28 clips. Giroud is excluded and remains protected for
later evaluation. Only Tottenham–Arsenal has a confirmed original-match
identity. M26 and M28 each come from one unverified source video, while the
three existing short clips have unresolved match identity. This is visual
source breadth, not a valid match-disjoint validation/test partition.

The wide-gameplay screen records pitch-green coverage and routes low-coverage
frames to an `uncertain` review state. It is a conservative triage signal, not
a replay/close-up classifier and cannot replace human review. M31 preserves
native decoded dimensions and native-coordinate boxes, but caches JPEG files
at quality 97 to remain within the currently measured local disk capacity.

## Actual execution results

| item | verified result |
| --- | --- |
| M31 candidate images extracted | 1,000 / 1,000 |
| M31 review images ready | 180 / 180, all served as broadcast gameplay |
| source allocation | 700 Tottenham–Arsenal long broadcast; 20 each from 15 other units |
| source groups / confirmed original matches | 6 / 1 (Tottenham–Arsenal only) |
| gameplay-screened / uncertain triage | 924 / 76 |
| manifest-linked Gemini progress | 287 / 1,000 calls; 184 schema-valid boxes; $4.505034 estimated standard cost; job is not currently running |
| M31 review proposals | 180 / 180 complete; review is unlocked |
| saved M31 human corrections | 180 / 180 distinct frames; 0 review questions remaining |
| calibration result | 0.9–1.0 band: 62 / 133 full-box matches (46.62%); no eligible groups |
| pseudo-labels accepted or materialized | 0 / 0 |
| training / serving / Azure writes | none |

The initial generic credential path could not access the Azure CLI session in
the sandbox. M31 now uses the already verified `AzureCliCredential` directly.
It completed ETag- and SHA-256-pinned reads before writing the manifest. The
remaining Gemini requests must be resumed sequentially from the same immutable
cache. The recorded cost is an estimate, not an invoice or spending cap. The
latest local M31 calibration report has 180 distinct human corrections, no
remaining review questions, zero eligible pseudo-labels and zero automatic
labels. The observed 46.62% full-box agreement in the only adequately sized
band is substantially below the 95% automatic-acceptance gate.

## Commands to resume after Azure authentication is available

```sh
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python \
  -m scripts.prepare_cv_m31_dataset prepare

# Resumable. The 180-frame review queue is complete. Omit --limit to resume
# the remaining background candidates after ensuring only one worker is running.
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python \
  -m scripts.prepare_cv_m31_dataset gemini --limit 10

/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python \
  -m scripts.prepare_cv_m31_dataset gemini

scripts/start_backend_m23.sh
npm --prefix frontend run dev
# Open http://127.0.0.1:5173/?review=m25&dataset=m31

/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python \
  -m scripts.prepare_cv_m31_dataset report
```

## Verification

`.venv/bin/python -m unittest tests.test_cv_m31` completed 5 tests, including
broadcast-only queue selection and auditable existing-queue curation. The
running API served `180` M31 frames, all `broadcast_gameplay`, with HTTP 200.
that is an environment permission failure, not a successful build claim.

## Remaining work

1. Resume the Gemini cache job until `gemini_complete` is true in
   `m31_large_1000.json`.
2. Run `report` again if more representative human comparisons are collected.
   Keep all confidence bands manual unless their completed
   review sample is at least 30 and measured exact accepted full-box precision
   is at least 95%.

M31 stops at dataset preparation. No model architecture, weights, detector
training, evaluation, checkpoint promotion, football analytics, or serving
default changed.
