# TactiqAI Current Pipeline Status

## Clean-source T1 match analysis · 2026-12-29

[Open Tottenham v Arsenal at 8 minutes](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=480). The 51:39 recording now uses the clean Azure source, full-match Ask and filters for team and event type. Across 86,722 gameplay frames, ball coverage excluding estimates rose from 49.57% to 62.72%. Direct control increased from 230.52 to 373.22 seconds. T1 estimated 129 completed passes (69 A, 60 B), up from 54. Three crossed processing boundaries. It also flagged one interception and eight shot candidates.

The revised transfer rules retained 55 completions on 23 short clips. Only 2 of 7 reviewed passes met the strict timing check in each run. Replays, false shots, missed transfers and fragmented player IDs remain. Independent generalization is unmeasured. Reproduce with `python -m scripts.t1_clean_scan`, `python -m scripts.t1_match_visual`, `python -m scripts.t1_rebuild_match` and `python -m scripts.check_t1_fusion`. 110 Python tests, 15 Chrome tests and the frontend build passed. See [results, tests and limitations](cv_test_t1.md).

## Previous unified match playback · 2026-12-29

[Open the recording at 8 minutes](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=480). A single 51:39 timeline now serves all 87 enhanced windows with match-wide Ask, event jumps and stats. T1 estimated 54 completed passes, 19 shots and 230.52 seconds of direct control. The 423 cross-boundary links left 6,053 distinct track fragments. A player can have several IDs after cuts. See [identity limitations and verification](cv_test_t1.md).

## Earlier Tottenham v Arsenal processing run · 2026-12-29

[Open analyzed footage](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&section=tottenham_arsenal_long_023530) · [Run, resume and monitor](cv_test_t1.md)

The 51-minute match now has progressive section analysis alongside the original tracking-only timeline. All 87 gameplay sections are complete, including the enhanced ball scan. The run reused cached detections and produced 83,783 mapped frames across 86,722 gameplay frames, or 96.61% pitch coverage. Player and team assignments reset between sections. Full-match accuracy and final event totals remain unverified. The API, pitch, pass navigation and focused Ask passed live checks.

## T1 player questions and ball recovery · 2026-12-28

[Inspect a recovered Giroud ball](http://127.0.0.1:5173/computer-vision?clip=giroud&t=12.8) · [Ask about Southampton #16](http://127.0.0.1:5173/computer-vision?clip=southampton&t=20.43) · [Full results, missed frames and commands](cv_test_t1.md)

Select a player on the video or pitch, then use **Ask TactiqAI** under the player controls. Questions and replays follow the current track. The local interpreter was tested on all 23 short clips. Cloud providers are optional and were not called. T1 uses model estimates. The pre-annotated SoccerTrack analytics are unchanged. The original recording list was identical after restart, with 16 recordings reported by `/ready`. The Azure profile now checks migrated assistant evidence against verified manifest sizes and SHA-256 hashes.

- **Giroud** gained 70 frames with detector boxes, from 247/450 (54.89%) to 317/450 (70.44%). With estimates, positions cover 389/450 frames (86.44%). Selected centers matched 25/31 visible human references, up from 11/31. All six remaining misses lacked a nearby candidate across the saved scans.
- **23 short clips** gained 129 detection frames, from 6,269/7,827 (80.09%) to 6,398/7,827 (81.74%). With estimates, coverage reached 92.88%. On 437 mixed development frames, selected centers matched 387/420 visible balls within 1% of the frame diagonal, up from 372/420. This is a sparse development check. Continuous tracking, box overlap and event accuracy need independent review.
- **Updated event estimates** include 55 completions, two interceptions, 22 shots, 21 possible goals and 2,501 frames of direct control. Southampton and Team Goal each retain nine Team B completions and zero interceptions.
- **[Tottenham v Arsenal](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=480)** is ready with 154,954 frames and 1,298,297 player boxes. The earlier manifest mismatch is resolved. Player sightings and ball coverage are available. Long-match pitch maps and event statistics remain unavailable. The initial timeline download is large.

Run `python -m scripts.verify_t1_library --ball-report` to score cached exports. To regenerate, run `python -m scripts.rescan_t1_ball --wide`, `python -m scripts.publish_t1_library --refresh-ball` and `python -m scripts.verify_t1_library` with the existing CV runtime. The frozen M32 detector processed 1,275 high-resolution windows. All 23 exports verified. Python passed 173 tests with one optional video skip. The build, 191 frontend unit tests and 14 Chrome tests passed.

## Earlier T1 passes, possession and shots run · 2026-12-28

[Southampton finish](http://127.0.0.1:5173/computer-vision?clip=southampton&t=20.43) · [Team Goal finish](http://127.0.0.1:5173/computer-vision?clip=team_goal&t=19.09) · [Per-clip event table and commands](cv_test_t1.md)

Reprocessed all 23 short Computer Vision clips using cached T1 detections and the original previews. Southampton and Team Goal each report **nine Team B completions, zero interceptions and one shot flagged as a possible goal**. The two totals supplied by the reviewer were development checks. The same rules ran across all clips.

- The 8,051-frame library has 52 completed passes, two interception candidates, 22 shot candidates across 22 clips and 21 possible goals. The previous export had 28 completions, 21 interceptions and 12 shots. The follow-up check tracks small moving objects against the net and rejects cutbacks that return to play. M33 09:32–09:39 ends before a measurable shot flight. M28 05:23–05:36 ends during a shot. Gold outlines show the estimated goal mouth. Only image-space evidence can support a possible goal. No official score is inferred.
- There are 2,437 direct control frames and 35 linked returns. Unnumbered team-player control frames fell from 35 to 10. A tilde marks a temporary ID. The tracker uses nearby players’ displacement when recovering a missing track. Ambiguous identities and same-kit crossings remain difficult.
- The contact filter suppressed 59 frames locked to penalty marks and chose 272 alternate detector boxes. It retained 6,102 selected observations across 7,827 eligible frames. On mixed development labels, selected centers matched 372 of 420 visible balls, versus 369 before filtering. Continuous event accuracy needs independent labels. Pre-annotated analytics and model weights are unchanged.
- Run `python -m scripts.publish_t1_library --refresh-possession`, `python -m scripts.verify_t1_library` and `python -m scripts.check_t1_continuity` from the repository root with the existing CV runtime. The frontend build, 191 unit tests and 13 Chrome tests passed. Python had 125 passes and one skip. The separate Tottenham recording was excluded from these numbers.


## T1 short-clip upgrade · 2026-12-27

[Open Computer Vision](http://127.0.0.1:5173/computer-vision) · [Results, examples and full commands](cv_test_t1.md)

Regenerated and verified the 23 short clips using the existing M32 detector inside T1. Of 7,827 gameplay frames, 6,269 have detector boxes (80.09%, previously 78.63%) and 7,068 have a position including estimates (90.30%, previously 89.41%). Local zoom recovered 83 more boxes and reverse-time inference recovered 32. Pitch coverage increased from 7,740 to 7,813 frames (99.82%), including 1,651 estimated poses. Motion-adjusted map jumps above 3 m went from ten to zero. Fourteen frames still lack a reliable fit.

Selected players now have separate estimated positions across supported gaps. Two player returns were added and two were declined, leaving 32 linked returns. In a simulated 0.4 s dropout, 5,443 of 5,590 gaps were reconstructed with a median foot error of 0.0484 player heights. The transfer verifier checks separation and directional motion through brief obstructions. It reported 28 completed passes and 21 interceptions, with observed-frame counts on the video. Player and ball estimates do not create control.

The sparse development checks matched 369 of 420 visible ball centres, up from 367. Only 9 of 19 reviewed ball estimates matched. Continuous identity, pass and pitch accuracy remain unverified. Next review Giroud losses, player crossings and changed pass endpoints. The separate long match and production SoccerTrack analytics were unchanged.

From the project root with the CV Python environment, run `python -m scripts.rescan_t1_ball --reverse`, `python -m scripts.rescan_t1_ball --local`, `python -m scripts.publish_t1_library --refresh-occlusions`, `python -m scripts.verify_t1_library` and `python -m scripts.check_t1_continuity`. The verifier decoded all 8,051 frames in each video set. The targeted suite passed 113 Python tests with one optional local-video skip, 191 frontend tests and 10 Chrome tests. The frontend build and Python lint checks passed.

## T1 player recovery and roster numbers · 2026-12-23

Across 23 regenerated short clips T1 linked 32 additional returns after gaps and removed a false pass in Team Goal. The viewer and annotated downloads use up to 11 fixed numbers per team. Internal tracks fell from 1,078 to 1,046. Of team-classified boxes, 93.35% received a number. This measures assignment coverage. Continuous identity accuracy remains unknown. [Examples, verification and reproduction](cv_test_t1.md).

## T1 Computer Vision · 2026-12-23

Refreshed and verified 23 short clips. The new same-team crossing check corrected one visually inspected ID swap in Giroud. Across 7,827 gameplay frames, ball coverage with detector boxes rose from 78.31% to 78.63%, or 88.05% to 89.41% with estimates. Pitch coverage rose from 97.01% to 98.89% with 147 extra marking-supported estimates. Continuous identity and position accuracy remain unmeasured. The full-match job was excluded. [Examples, limitations, commands and checks](cv_test_t1.md).

## M34 — continuous tracking review ready — 2026-12-18

### Full-match Computer Vision run started 2026-12-19 · completed

The registered Azure `tottenham_arsenal_long` recording is now included in the
Computer Vision catalog. It is a 1280×720, 50 fps, 154,954-frame recording
(approximately 51.6 minutes). Its T1 player and ball export is available under
`outputs/t1/library/tottenham_arsenal_long/`. The source is under
`outputs/full_cv/tottenham_arsenal_long/`.

### M34 review windows

All seven M33 clips have verified five-second review windows. Start with the
125-frame pilot at `/?review=m34`. The initial benchmark has 375 development
frames, including the pilot, and 125 sealed frames. An additional 375 frames
are staged. The local review supports native-coordinate boxes, visibility,
frame stepping, explicitly confirmed suggestions and interpolation, and
automatic saving. The failure dashboard includes the exact Kalman decision
for each retained candidate.

The frozen replay reproduced the saved M33 tracks. On the 375 development
frames, fine-tuned M32 reported 91 lost frames. At 76 of these frames it had
candidates and all fell short of the 0.65 reacquisition requirement. Human
accuracy remains pending at 0 reviewed frames. Reacquisition is the first
hypothesis to test with those labels. The fixture audit corroborated three
matches and retains diagnostic provenance for all windows.
[M34 metrics, visual evidence, commands, and limitations](cv_ground_truth_tracking_m34.md).

## M33 — seven Azure clips evaluated; accuracy not yet measurable — 2026-12-17

M33 evaluated the frozen M30 baseline and both M32 checkpoints on seven
receipt-pinned Azure clips (1,775 frames at 1920×1080 and 25 FPS). The M32
fine-tuned checkpoint had 82.99% top-5 candidate coverage and 23.49% linked-path
coverage. Its tracker reported loss on 35.04% of frames, with a longest gap of
148 frames. Ball accuracy remains unmeasured pending independent human labels.

The **CV Lab** player at `/?evaluation=m33` presents all seven original clips
with seek-synchronized ball trails and 23,514 YOLOX-S person boxes across 1,775
frames. The overlay distinguishes detected, predicted, interpolated and lost
states. Player identifiers are temporary image-space tracks. The 21 original
comparison exports remain on disk.
[M33 per-video results, commands, and limitations](cv_independent_video_evaluation_m33.md).

## M32 — expanded human-only 960×540 experiments running — 2026-12-06

M32 consolidated **483** durable human annotation records, retaining **465** after withholding **nine conflicting duplicate source-frame groups (18 records)** rather than selecting between inconsistent human labels silently. It uses **421 visible** and **44 confirmed-absent** rows; all uncertain observations, unverified Gemini proposals and protected Giroud are excluded. The clip-disjoint preliminary split has **432 training / 33 validation** rows and zero shared temporal input frames, but it is not match-disjoint generalization because several source identities remain unconfirmed. The first overfit diagnostic failed (F1 0.476) and is retained. The corrected explicit 8-M31/8-legacy resolvable-box plumbing gate passed at 960×540: **1.000 precision, 1.000 recall, 1.000 F1, 0.740 mean IoU and 4.06 native-pixel center error**. The completed ImageNet run selected epoch 11: **1.000 precision, 0.606 recall, 0.755 F1 and 0.480 IoU**. The completed M30-initialized comparison selected epoch 1 and is better: **0.958 precision, 0.697 recall, 0.807 F1, 0.492 IoU, 3.31 native-pixel center error and 10.03 FPS**. Both ran 24 epochs through validation-based stopping, and neither meets M32's recall/F1/IoU targets; neither is promoted or served. MPS was unavailable. Gemini remains paused and no pseudo-labels were used. [M32 audit, complete preliminary comparison and limitations](cv_expanded_training_m32.md).

## M31 — broadcast-gameplay calibration queue open; pseudo-label gate not met — 2026-12-06

M31 completed ETag/SHA-256-pinned reads of permitted Azure footage and created **1,000** native-dimension candidates with exact `t-2`, `t-1`, `t` context: 700 temporally spaced long Tottenham–Arsenal frames and 20 from each of 15 other non-Giroud recording units. The **180**-frame review queue is complete and serves **180 / 180 broadcast-gameplay frames**. Ten conservatively screened `uncertain` rows were curated to broadcast gameplay at the user's request; the prior screen evidence, Gemini proposals and all human revisions remain in the manifest history. Gemini has **287 / 1,000** recorded calls, **184** schema-valid boxes and **$4.505034** estimated standard cost; all 180 review proposals are complete. The latest report has **180 / 180 human corrections and zero remaining questions**. The 0.9–1.0 confidence band has only **62 / 133 (46.62%)** full-box matches, so no confidence band passes the **≥95%** gate and zero pseudo-labels are accepted automatically. Human corrections remain authoritative. No M31 training, serving-model change or Azure write occurred. Only Tottenham–Arsenal has confirmed match identity, so M31 does not create a valid match-disjoint test. [M31 implementation, actual counts, commands, tests and limitations](cv_dataset_expansion_m31.md).

## M30 — high-resolution optimization completed; no model promoted — 2026-12-01

M30 verified that M29's 160×96 direct resize collapsed many balls to 1–3 model pixels and distorted mixed source aspect ratios, explaining its 0.0 IoU. The new M30 runner preserves aspect ratio through letterboxing, uses native-coordinate inverse mapping, excludes Gemini labels, and passed the all-data duplicate/temporal-leakage audit: 315 human rows, zero exact duplicate images/recording-frames, 298 clip-disjoint train rows and 17 validation rows with zero shared temporal inputs. 16-sample overfit gates passed at both 640×360 (F1 1.000, IoU 0.774) and 960×540 (F1 1.000, IoU 0.793). The completed 640×360 run selected epoch 15: **78.57% precision, 64.71% recall, 70.97% F1 and 0.437 IoU**. The completed 960×540 run selected epoch 35: **100.00% precision, 58.82% recall, 74.07% F1, 0.512 IoU and 2.93 native-pixel mean center error**. It improves localization and F1 over 640×360, but recall falls and it took 138.0 CPU minutes; neither run reaches the 80% precision/recall/F1 promotion target. M30 raw/tracked full-clip diagnostic videos are generated locally, but no checkpoint is served or promoted. [M30 audit, root cause, commands and completed experiment evidence](cv_training_optimization_m30.md).

## M29 — preliminary clip-disjoint M26 training completed; not promoted — 2026-11-29

M29 uses **all** retained latest human ball decisions: 216 from the prior M22/M25 inventory, 48 completed M27 decisions and 60 completed M28 decisions—**324 total** (300 visible, 15 confirmed not visible, nine uncertain; 315 eligible for fitting). Every latest M27/M28 decision has valid native box/state semantics and ordered past-only three-frame context. Both M27 and M28 review batches are complete.

The unchanged M26 ResNet-18/FPN loaded verified ImageNet ResNet-18 weights and completed a human-only preliminary experiment: 298 clip-disjoint training rows, 17 clip-disjoint validation rows, zero shared temporal input frames, no Gemini pseudo-labels. Two epochs trained the modified input/FPN/heads with the remaining backbone frozen; four then fine-tuned layers 3–4 at lower learning rate. Epoch 6 selected by validation loss: **0.14066 loss, 31.25% precision, 29.41% recall, 30.30% F1, 11.82 CPU FPS** (5 TP, 11 FP, 12 FN at fixed threshold 0.25). Its box IoU is 0.0, so the model is not suitable for serving. A 17-frame annotated validation video and loss curve were generated locally. This is not independent generalization: existing provenance still identifies only Tottenham–Arsenal as an original match. The 500-review target, identified-match diversity and Gemini calibration are future expansion/evaluation goals, not blockers to this explicitly preliminary run. No serving change or promotion occurred. [Full M29 report, commands and artifacts](cv_training_evaluation_m29.md).

Run the evidence-only gate with `.venv/bin/python -m scripts.audit_cv_m29`. It uses all retained human data and never trains as a side effect.

## M28 — M26 + Gemini dataset expansion is in progress — 2026-11-29

### Verified source import

The user-authorized YouTube source `ZOlPfrLRV4A` was downloaded with an isolated current extractor, then only the six requested intervals (01:05–01:21, 02:03–02:16, 02:51–03:05, 03:33–03:55, 04:24–04:43 and 05:23–05:36) were re-encoded and uploaded create-only to `soccertrack-v2`. Each upload received an ETag-pinned full SHA-256 readback verification. The verified total is **six clips, 2,425 frames at 1920×1080/25 FPS, 67,283,274 bytes**. The public-safe source registry is `configs/training/cv_m28_youtube_sources.json`; the Azure blob receipt remains ignored locally.

These are six recording units from **one** source video with unknown underlying-match identity. They improve visual and review coverage, but do not count as six independent matches, ground-truth labels, validation data, or a basis for model promotion.

### Current dataset-generation run

`scripts/prepare_cv_m28_review.py` created **60 distinct M28 review windows**: ten source-time-diverse windows from each Azure clip. Every window has exact stored past-only `t-2`, `t-1`, `t` frames. The current one-epoch M26 development checkpoint supplied a raw proposal for **all 60** windows; these are explicitly marked as uncalibrated model proposals, never labels.

Gemini 3.1 Pro completed all **60/60** initial structured temporal proposal requests, with **44** valid Gemini box proposals and recorded estimated standard usage of **$0.99198**. After the reported partial-ball-box issue, eight full-outer-edge correction requests were recorded; the 75-response cache has $1.252128 estimated cumulative standard usage. All **60 M28** frames are now human reviewed. Gemini output remains provenance, never an automatic label.

### What happens next

1. Add permitted, independently identified normal-broadcast footage from at least nine additional original matches. Existing material has only one identified match (Tottenham–Arsenal); the M22 short clips and both YouTube sources have unknown match identity.
2. Add 176 more human-reviewed, time-diverse frames to reach 500, preserving native boxes and temporal context.
3. Calibrate Gemini on held-out human evidence before any pseudo-label acceptance. No confidence threshold will auto-accept raw Gemini output.
4. Re-audit duplicate/temporal integrity and create valid whole-match partitions before independent M29 evaluation or promotion. No model may be served without a valid match-level holdout.

### Commands

```sh
# Continue or resume Gemini proposals from cache
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python -m scripts.prepare_cv_m28_review gemini

# Recreate the current human-only M27 audit snapshot
# (M28 rows are added only after their completed reviews are ingested.)
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python -m scripts.audit_cv_m27

# Start the API and frontend review environment
scripts/start_backend_m23.sh
npm --prefix frontend run dev
```

M28 has **not** run another training epoch, selected a model, changed serving, or promoted a checkpoint.

## M27 — historical pre-completion snapshot; superseded by M29 audit above — 2026-11-29

The completed M27 audit now contains **264** latest human-reviewed frames (243 visible, 15 confirmed not visible, six uncertain; 258 eligible) and **zero** unreviewed M27 batch frames. Its source integrity check passes, with zero exact duplicates and 122 nearby pairs. The paragraph below records the earlier five-review snapshot and must not be used as the current total.

M27 now audits and exports the existing human evidence through `src/vision/dataset27/audit.py` and `scripts/audit_cv_m27.py`; it reuses the M22 consolidated human rows, M25 latest-revision semantics, three-frame past-only contexts and existing M26 source registry. The real audit reports **221 unique human-reviewed source frames**: **208 visible, 12 confirmed not visible and one uncertain**. It finds zero exact duplicate source frames/images, but **122 pairs within two source frames**, so later sample selection must not treat neighbouring frames as independent.

By recording unit: test_match 62, team_goal 61, southampton 61, identified Tottenham–Arsenal 32, and one unknown M26 YouTube clip 5. The six M26 Azure clips contain 1,700 source frames; **43 prepared M27 frames remain unreviewed**. A new M27 review batch is ready at [the local review page](http://127.0.0.1:5173/?review=m25&dataset=m27): **48 frames**, eight per M26 unit, with past-only context. It contains 121 M22 suggestions across 45 frames and Gemini 3.1 Pro suggestions for all 43 frames that were unreviewed when Gemini ran; 29 Gemini proposals are valid boxes. Five already-saved human M27 reviews were preserved. Recorded Gemini usage is **$0.217174**; no M27 spending ceiling is configured. Suggestions remain suggestions. The live backend exposes it successfully (`/health`, `/ready`, batch list and M27 batch all returned 200). Only Tottenham–Arsenal has recorded independent match identity; the three historic M22 source clips and the M26 source video are explicitly unknown rather than guessed. The match-level train/development/sealed-test split is therefore correctly **blocked**: one identified group exists, at least three are required (five targeted). The human-only temporal export now has **220 eligible rows**, but is not approved for a valid cross-match fitting/evaluation experiment. [M27 audit, counts, commands and required next sources](cv_dataset_expansion_m27.md).

Verification: **29 focused M25/M26/M27 backend tests passed**, the frontend production build passed, and an actual M27 review image was served as a 1920×1080 PNG (HTTP 200). Saved M27 reviews are now in the audit; unreviewed frames remain excluded.

**Explicit development fit, not evaluation:** one CPU-only M26 epoch was completed at a fixed 96×160 input view on the 220 eligible human rows. It ran 110 steps in 13.78 seconds, with mean total training loss **0.203766** (heatmap 0.171888, offset 0.099094, size 0.219688). The local checkpoint remains ignored and unregistered. There is **no validation/test score, baseline comparison, selection, serving change or promotion**. The match-level split stays blocked and M26 is not ready for a valid training/evaluation experiment.

## M26 — six CV recordings run; cross-match experiment blocked — 2026-11-29

M26 completed a read-only CourtVision source/license audit (MIT, commit `581f67e82c9e271751baffb62046cee4e1e94902`) and implemented a **separate, isolated** soccer research package: past-only FPS-aware RGB/motion inputs, heatmap/sub-cell-offset/size model definition, human-label masking, camera-motion-aware candidate linking, conservative Kalman tracking, provenance-preserving interpolation, evaluation metrics and qualitative-panel tooling. It uses no CourtVision code, weights, data, basketball/rim logic, gravity model or 3D reconstruction. It has no serving or canonical-analytics integration.

**Actual readiness result:** the latest human M25 records total **32 decisions: 27 visible, four not visible and one uncertain**, all from exactly one original match (`external_vibuxer_z4ny0atm95s8`, Tottenham–Arsenal). M26 correctly refuses a whole-match train/development/sealed-test split because it requires at least three original-match groups. No model was trained, selected, promoted or evaluated cross-match; no A–E configuration score, pass result, visual comparison or generalization claim exists. Giroud remains excluded. The M26 module smoke run has compatible output tensors and its **12 focused tests passed**. [Full M26 audit, commands and next step](cv_temporal_ball_detection_m26.md).

**Next step:** human-review gameplay frames from at least two additional known original matches, keep an entire third match sealed, then run the M26 experiment and inspect its visual panels. Do not add more Tottenham–Arsenal frames as a substitute, tune on Giroud, or deploy a candidate beforehand.

**New M26 Azure source, 2026-11-28:** the user-authorized YouTube source `VzpDt1JsASw` produced six exact, content-addressed Azure clips (01:22–01:35, 02:10–02:20, 02:34–02:46, 04:06–04:15, 07:00–07:10 and 04:56–05:10). All were create-only uploaded to private `soccertrack-v2`, then ETag/full-SHA-256 readback verified: **68 seconds, 1,700 frames at 1920×1080/25 FPS, 45,796,462 bytes**. Read-only operational evaluation redownloaded and hash-checked every clip, decoded all frames and ran 18 temporal probes. The frozen development proposal source produced 174 raw / 49 gate-eligible proposals; those are not reviewed detections, goals, passes or statistics. M26 tensor inference succeeded on all probes. The six clips are one candidate source group—not six independent matches—and its underlying original-match provenance needs recording before it can count toward the split. Human review plus further independent footage are still required. [Exact clip receipt format, results and commands](cv_temporal_ball_detection_m26.md).

The six clips are also now six distinct M26 CV recording IDs in `configs/training/cv_m26_youtube_sources.json`. The new M26 architecture completed a full **1,700/1,700-frame** MPS pass across them. It is untrained: heatmap activation exceeded the diagnostic 0.05 threshold on all 1,700 frames, proving these values cannot be treated as ball detections. This is a successful execution test and a rejected semantic result; no events, stats, tracking result or training target was generated.

## M25 — separate Gemini Pro + M22 review batch ready — 2026-11-28

A second, isolated 20-image long-broadcast collection is prepared after inspection of 32 Azure source candidates. It uses **only** M22 temporal proposals and Gemini 3.1 Pro proposals—no M16/M21/M23 boxes and no reused human labels. Gemini Pro completed all 20 frames: 18 valid proposed boxes, two valid no-box/uncertain results; recorded estimated standard usage is **$0.092312** under the $1 cap. The existing cached project runtime supplied PyTorch 2.15.0, so M22 completed all 20 frames without an install or a deletion. The batch contains 60 M22 boxes plus 18 Gemini Pro boxes across the 20 images and is open for review at [the Pro batch](http://127.0.0.1:5173/?review=m25&dataset=pro).

**Training run, 2026-11-28:** the completed M25 reviews supplied 32 latest human decisions (27 visible, four not visible, one uncertain). An eight-epoch M22-style **development-only** candidate used 26 time-separated same-match rows for fitting and six visible frames for holdout. Its selected epoch-6 holdout result was **4 TP / 1 FP / 2 FN, F1 0.727** (Wilson 95% precision interval 0.376–0.964) versus frozen M22 **3 TP / 2 FP / 3 FN, F1 0.545** on the identical six frames. The checkpoint (`d29a3841…0a59b5`) is ignored local output only. Since all rows come from Tottenham–Arsenal, this is not independent evaluation: **no production promotion, serving integration or cross-match performance claim**. [M25 report and exact limits](cv_dataset_preparation_m25.md).

**Next step:** create a human-reviewed set from at least two known, different original matches; audit a whole-match train/development/sealed-holdout split before the next fit. Do not add more Tottenham–Arsenal frames to this experiment or deploy the candidate. The next decision is based on an untouched match-level holdout: keep the serving model unless the candidate improves without increasing reviewed false positives.

## M25 — 20-image pilot ready for human review — 2026-11-23

[Open M25 dataset review](http://127.0.0.1:5173/?review=m25). **Eight exact previously verified short-clip labels plus 12 frames from the long Tottenham–Arsenal Azure broadcast** are prepared. The long source is **51:39.08, 1280×720, 50 FPS**; its selected images span 120–2,979.08 s. Thirty-eight source-only candidates were inspected; zero near-duplicate flags. Only the 20 pilot images entered annotation. No persistent original MP4, training or M26 work.

**Gemini completed:** all **12 unverified full-frame images returned schema-valid box proposals**, with **14,268 input / 540 output tokens** and estimated standard-rate usage **$0.0056304**, within the $1 pilot cap. These are proposals, not verified-correct detections. The eight trusted labels were never sent. The initial monthly spending cap was fixed by the user; one later connection reset resumed from cached results. No successful image was resent. Cache-only reruns with network calls forbidden passed. Historical error/interruption billing is not available from usage metadata.

M16 proposals cover 11 long-source images, source-FPS-aware M22 proposals cover all 12, and frozen M21/M22/M23 short-source candidates remain available. **19/20 pilot images have CV proposals.** Every model output remains separate; overlap groups do not approve labels. Original human evidence is unchanged; source pixels for all eight imported labels match frozen references exactly.

The existing annotation editor supports per-model overlays, accept/reject, native-coordinate redraw, uncertainty/absence, automatic save/next and back/correction. It opens at the first unreviewed image. All seven shot types can be corrected with separate history; replay/close-up/uncertain exclusions block new ball labels while preserving evidence. Source filtering remains a conservative camera/geometry screen plus actual preparation inspection, not a validated automatic replay classifier. Match overlap/split assignment remains to be audited; Giroud stays protected.

Verified: **1,175 backend run / 1,174 passed / one skip**, ten focused M25 tests, **189 frontend tests**, TypeScript/build and actual Gemini-backed M25 Chrome. Browser writes were intercepted; **zero new real human labels**. Health/ready/batch are 200 and both servers remain running; prior four-clip tracking/grounded Local Ask and canonical Azure view/Ask/media regressions pass. Start `scripts/start_backend_m23.sh`; frontend `npm --prefix frontend run dev`.

**Historical pilot note:** its initial review phase is complete enough for the documented development-only experiment. The current required step is now independent match-level review and split audit—not more same-match fitting or deployment. [M25 report, next-step plan, sources, commands and limitations](cv_dataset_preparation_m25.md) · [Aggregate evidence](evidence/cv_m25_preparation.json).

---

## Four CV source clips moved to Azure; local originals deleted — 2026-11-23

**giroud, southampton, team_goal and test_match now play from Azure** in `tactiqaistorage / soccertrack-v2 / cv/clips/<recording>/<SHA-256>.mp4`. Each original was uploaded create-only and fully downloaded/SHA-256 verified, then all four were reverified before deleting **16 matching local copies** from the project, Downloads and M23/M24 caches (47,012,905 logical bytes; hard links mean freed storage is smaller). Original video hashes, models, labels, manifests and derived analyses are preserved; only the local source-video files were removed.

The backend was restarted **after deletion** and successfully loaded all four through the pinned Azure media registry. Browser playback uses ETag-conditioned byte ranges; source-frame reviews, M24 comparisons and highlight jobs use automatically removed private temporary decode files. No persistent original is recreated. Metadata/catalog report `media_storage: azure`; these remain CV analytics with Azure media, independently of canonical artifact readiness. Offline reprocessing that requires physical video files must explicitly restore the pinned Azure bytes to a working path.

Verified after the fresh restart: `/health`, `/ready`, `/recordings` **200**, readiness **16**; all four video ranges **206**, matching Azure ETags; M24 source images/heatmaps/video and saved-review images **200**; all four M23 frame/reference/grounded Local Ask paths still pass. Canonical Azure `118575_clip` view remains **200 / 481 events**, grounded Local Ask **200 / 14 evidence facts**, video range **206**. Actual Chrome checks passed for completed Giroud review/playback and the four-source M24 benchmark, with labels unchanged. Backend regressions: **1,165 run / 1,164 passed / one skip**, including nine new cloud-source/deletion-safety tests. Both servers remain running.

**No user configuration change is needed.** Start `scripts/start_backend_m23.sh` and, separately, `npm --prefix frontend run dev`. Keep the local models, labels and result caches; the four original videos no longer need to stay downloaded. [Media locations, verification, deletion receipt and recovery commands](cv_azure_media.md) · [Aggregate evidence](evidence/cv_azure_media_results.json). Older statements that these source videos must remain local describe the pre-migration setup.

---

## M24 — FootAndBall benchmark complete, checkpoint rejected as upgrade — 2026-11-23

The official pretrained **198,840-parameter** detector processed **all 2,151 native frames** from Giroud, test_match, team_goal and southampton, plus the one predefined **450-frame 2× Giroud diagnostic**. Safe checkpoint loading, original-code attribution, aspect-preserving padding, source coordinate mapping and CPU/MPS parity are verified. Raw inference has no temporal/tracker inputs. Original sources, all human labels and M21–M23 outputs are preserved.

At the frozen **1%-diagonal center criterion / official 0.7 threshold**, FootAndBall scores **0 correct / 0 false / 31 missed on Giroud**; precision is undefined, recall/F1 zero. Same-frame M21 and M23 each score **2/5/29**, precision 28.6%, recall 6.5%, F1 0.105. Fixed raw temporal M22, a separately labelled secondary reference, scores **6/7/25**, 46.2% precision / 19.4% recall. Original M19 references: FootAndBall **1/0/30**, recall 3.2%, versus M23 **22/6/9**, recall 71.0%. Completed M22 references: FootAndBall **2/0/143**, recall 1.4%, versus M23 **110/15/35**, recall 75.9%. Reference protocols stay separate; native IoU results remain separately available and no synthetic FootAndBall boxes are scored.

FootAndBall top-five candidate recall is **2/31 Giroud, 9/31 original, 31/145 completed M22**. The full-heatmap/ranking audit covers every miss; nine real example figures were inspected, with unknown causes left uncertain. Size bins and 0.5%/1.5% tolerance sensitivities are reported. The 2× diagnostic still finds no Giroud ball. Measured native Giroud throughput is **71.10 FPS**, including video decoding and compressed evidence writes; warm MPS inference mean **11.30 ms** versus CPU **20.04 ms**. These are detector measurements, not whole-pipeline real-time claims.

[Open M24 — FootAndBall Detector Benchmark](http://127.0.0.1:5173/?benchmark=m24&recording=giroud). It has original footage, side-by-side frozen M23 comparison, ranked confidence markers, mapped heatmaps, read-only human references and case navigation. M14 remains default; no tracking integration, fine-tuning, pass-rule change, Azure upload, new dataset, new annotation campaign or M25 work. The recommendation is to keep the existing model; any later fine-tuning feasibility experiment must exclude Giroud and audit original-match leakage first.

Verified: **1,156 backend tests run / 1,155 passed / one skip**, plus **13 focused M24 tests**; **189 frontend tests**, strict TypeScript and production build; actual M24 and legacy completed-Giroud Chrome checks. Initial sandbox socket-fixture failures and an ambiguous browser test locator were resolved and documented. Live `/health`, `/ready`, `/recordings` are **200**, readiness **16** (12 canonical Azure-ready analytics plus four local CV). All four legacy M23/Local Ask/media checks pass; Azure `118575_clip` view **200 / 481 events**, grounded Local Ask **200 / 14 evidence facts**, video range **206**. Both servers remain running.

Start backend: **`scripts/start_backend_m23.sh`**. Frontend: **`npm --prefix frontend run dev`**. Existing Azure settings suffice. Keep the local short-clip/model/evidence cache; M24 is a local optional benchmark, and its absence does not prevent normal startup. No additional review or configuration change is needed here.

[Full M24 report, sources, commands, limitations and next-step recommendation](cv_footandball_benchmark_m24.md) · [Aggregate evidence](evidence/cv_m24_results.json) · [Verified interface](evidence/cv_m24_workspace.jpg). Older sections below retain their original criteria and historical verification dates.

---

## Giroud review received and evaluated — 2026-11-21

**40/40 actual human answers received:** 31 visible, nine uncertain, zero absent; 16 accepted proposals, 15 manually drawn visible boxes and 49 rejected regions. All pass source/proposal validation and are preserved in an immutable snapshot.

Against the frozen outputs at unchanged **IoU ≥ 0.25**, **M23 and the same-source M21 control both score 1 correct / 6 false / 30 missed: precision 14.3%, recall 3.2%, F1 0.053**. Nine uncertain frames are excluded. Source-spread subset: 0/2/24; diagnostic subset: 1/4/6. This is assisted, temporally correlated development evidence, not independent final-test accuracy.

The misses split into **12 with no matching retained candidate, four below the fixed visual gate, 12 complementary-only matches not admitted by the primary-anchor gap policy, and two eligible primary matches lost by association**. The matching candidate pool covers 19/31 visible frames, with eligible matches in 15/31; these are diagnostic counts. Next priorities are safe complementary-track acquisition, small-ball proposal coverage and false-positive rejection. No additional review is needed now to establish those priorities.

The Giroud page now displays the completed-review scores and warns if later label edits make the frozen snapshot stale. Serving rechecks source/model/annotation hashes and reproduces both score rows. Tests: **26 targeted backend, 186 frontend, typed build and real completed-review Chrome check**. Live health/ready/catalog are 200, with 16 usable recordings; all four M23 sources and Azure view/Local Ask/media still pass verification. Original labels and predictions are unchanged; no neural inference, training, threshold change or Azure upload. M24 has not begun.

[Open results](http://127.0.0.1:5173/?recording=giroud&ball_pipeline=m23) · [Full completed-review report and commands](cv_giroud_completed_review.md) · [Aggregate evidence](evidence/cv_giroud_completed_results.json) · [Verified results display](evidence/cv_giroud_completed_workspace.jpg). Earlier sections retain historical verification snapshots.

---

## Giroud ball review — ready 2026-11-21

[Open the review](http://127.0.0.1:5173/?review=m23&recording=giroud): **40 ball-only questions**, with 32 source-spread sequence frames plus eight post-hoc diagnostics, and at most two actual M23 proposals per frame. Both source-only preview sheets were inspected before publication. Use Accept proposal / Not the ball, draw a correction if needed, or choose Ball not visible / Can't tell. Completed decisions **save and advance automatically**; back/correction, failed-save retry, resume and 40/40 completion are verified. An optional original-video player provides context. Giroud analysis now has a **Review the ball** link.

Labels are isolated under `outputs/m23/giroud_v1/human_review/`; none were created by setup or automated tests. The original M19/M21/M22 label files remain byte-identical. This is assisted development review, not independent final evaluation. No model inference, retraining, threshold change or Azure upload occurred.

Verified: all 40 image endpoints, tasks/previews/export, **45 backend tests**, **183 frontend tests**, typed build, two Giroud Chrome checks and both legacy M22 review Chrome checks. Browser saves were mocked. A clean legacy retry used isolated temporary artifacts after missing trace files in the initial attempt. Both servers remain running; readiness is 200 / 16 recordings.

[Step-by-step guide and storage details](cv_giroud_review.md) · [Verification evidence](evidence/cv_giroud_review_results.json) · [Review screenshot](evidence/cv_giroud_review_workspace.jpg).

---

## Giroud — full existing-model run verified 2026-11-21

**`giroud.mp4` is processed and available in the frontend.** All 450 frames (18 s, 25 fps, 640×360) ran through fresh people/semantic perception, existing M8/M9 camera/player stages and the current M23 ball/pass pipeline. [Open Giroud with M23 selected](http://127.0.0.1:5173/?recording=giroud&ball_pipeline=m23).

**Ball quality is poor on this clip:** 67/450 frames (14.9%) have a selected current neural detection, with 14 predicted-only, 137 ambiguous and 232 unknown frames. Inspected selections include advertising, crowd and player false positives. Zero completed-pass estimates and zero transfer candidates qualify. Goals, shots and pass accuracy remain unavailable. There are no Giroud human labels, precision/recall/F1 scores or promotion claims. The original three-source evaluation is unchanged.

Person layer: 5,763 observations, 36 anonymous identity hypotheses and eight reconnection hypotheses. Camera acceptance: 442/450 frames (98.2%), mostly propagated geometry; 5,542/5,763 person observations projected (96.2%). These are internal coverage/hypothesis counts, not independent accuracy or a verified roster. Fresh ball inference took 244.949 seconds (1.84 processing FPS); playback remains 25 fps.

Verified: 116 targeted backend tests, 182 frontend tests, final 11 focused frontend checks, typed production build, one focused Chrome playback/overlay/comparison/Ask case and eight byte-identical cached reproduction artifacts. Live health/ready/catalog return 200; `/ready` reports **16 usable recordings**: 12 Azure analytics plus four local CV. Giroud and all three previous M23 clips pass metadata/detail/reference, video-range and grounded Local Ask checks. Azure `118575_clip` view/Ask/video remain verified (200/200/206). No hosted-LLM call, neural training or Azure upload occurred.

The new source runner preserves strict artifact validation, M19 event rules and frozen evaluation sources. The frontend labels Giroud as unlabelled inference and omits fabricated accuracy tables. Start the backend with `scripts/start_backend_m23.sh`; no Azure setting change is needed. Keep the local CV cache. Twelve completed intermediates from this run were losslessly archived after decompression-hash verification to reclaim 358 MB; original data and active artifacts are retained.

[Full Giroud results, exact commands, qualitative failures and remaining work](cv_giroud_m23.md) · [Portable evidence](evidence/cv_giroud_m23_results.json) · [Diagnostic frames](evidence/cv_giroud_m23_samples.jpg) · [Verified frontend](evidence/cv_giroud_m23_workspace.jpg). The sections below describe earlier verification snapshots. M24 has not begun.

---

<!-- M23 CURRENT START -->
## M23 — unified intelligent ball tracking, verified 2026-11-21

**Opt-in implementation and three-clip evaluation complete; targets not met; no promotion.** New 150-frame development review: **107 / 18 / 38 TP / FP / FN**, **85.6% precision, 73.8% recall, F1 0.793**, versus frozen M21 95/14/50 and F1 0.748. Correct balls rise by twelve; false detections rise by four. The separate original sample remains 17 correct with eleven false, a regression from M21's nine false. **One of seven reference passes is preserved, with zero false completed passes in the 18.012 exhaustively reviewed seconds.** Other full-clip estimates remain unverified.

M21 temporal pixels, M20 IMM/crops, optional current-verified M22 gap evidence and M21 DAG are integrated, with M9/M19 football gates unchanged. M22 cannot replace the primary path or reinforce its own causal search memory. Observations, predictions, ambiguity, reconstructions and historical evidence stay distinct. The first bad-feedback integration was rejected after visual inspection. M14 remains default; independent generalization is unverified.

Open [team_goal](http://127.0.0.1:5173/?recording=team_goal) and select **Ball review → M23 — Intelligent Ball Tracking**. The same mode is installed for test_match and southampton, with synchronized strongest-M21 comparison, per-clip original/new metrics, search/uncertainty/history, rejection reasons, reference-case navigation and version-isolated grounded Local Ask. Ordinary metadata lists configuration separately from validation, avoiding eager optional M23 validation.

Verified backend **1,122 run / 1,121 passed / one skip**; frontend **181 passed**; TypeScript and production build passed. The three-clip M23 Chrome case passed. Broader browser verification: **11 distinct Chrome cases passed targeted checks; latest complete isolated-browser run: 7 passed and 4 timed out; combined suite is not all-green**. Live standard-port evidence: **verified; see the report and evidence JSON**.

Start with `scripts/start_backend_m23.sh`; frontend `npm --prefix frontend run dev`. Existing Azure account/container settings and `MATCHMIND_*` names remain. M23's three source videos, weights and sidecars are local, cached outside iCloud; existing canonical SoccerTrack analytics/media remain Azure-backed. No Azure upload, dataset/model download, new labels, paid compute or full-match CV. No M24 work.

[Full report, commands and limitations](cv_intelligent_ball_tracking_m23.md) · [Measured evidence](evidence/cv_m23_results.json) · [Verified UI](evidence/cv_m23_workspace.jpg). Earlier sections are historical verification snapshots.

<!-- M23 CURRENT END -->

---

## M22 completed-review retraining — verified 2026-11-20

**150/150 reviews received, preserved and used in a fresh training revision.** Your decisions provide 145 visible balls, five absent frames and 372 rejected regions. The same three-frame ResNet-18/FPN/CenterNet architecture was trained in three source-excluded fits and run on all 1,701 approved short-clip frames. No extra review work is required for this development run.

On the **new 150 assisted development frames**, retrained M22 gives **64 / 27 / 81 correct / false / missed**, precision **70.3%**, recall **44.1%**, F1 **0.542**. Initial M22 on those same frames was 21/110/124, 16.0% precision and 14.5% recall. On the original sample, retrained M22 scores **14 / 7 / 17**, **66.7% / 45.2% / 0.538**, with **1/7 pass matches**. Combined known frames: **78 / 34 / 98**, **69.6% / 44.3% / 0.542**. Original and new comparisons stay separate; these labels are development evidence, with no independent final test or promotion.

Open [team_goal](http://127.0.0.1:5173/?recording=team_goal), choose **Ball review → M22 — Temporal Football Detector**, and expand **Results from your completed M22 review**. test_match and southampton are available too. M14 remains default; M20 stays the control. The new model pins checkpoints/report hashes and isolates Ask by checkpoint/ball/event revision. Negative-region crop masking and iCloud input resumption are fixed without weakening validation, observation thresholds or pass rules.

Verified: **1,092 backend tests run / 1,091 passed / one skip; 173 frontend tests passed; typed production build; 12 distinct Chrome cases passed across the suite and focused rechecks; all three strict M22 sidecars; 12 reproduced primary artifact hashes; completed resume verified all three selected checkpoints**.

Fresh Azure-backed `/health`, `/ready` and `/recordings` return 200. Readiness reports **15 usable recordings** (12 canonical analytics and three local CV). `118575_clip` view returns 200 / 481 events; grounded Local Ask returns 200 / 14 facts; video range returns 206 / 16 bytes. All three new M22 metadata/frame/grounded Local Ask requests return 200 and carry the selected checkpoint revision. Both servers remain running.

Keep the three local CV videos/checkpoints/sidecars downloaded; canonical SoccerTrack media and analytics remain Azure-backed. No Azure account/container change, upload, external dataset download, paid compute or full-match CV was needed. Verified operational cache copies now live outside iCloud; use the updated startup command in the report. Remaining: recover the measured pass evidence stages and obtain independently labelled, explicitly selected unseen football footage. M23 has not started.

[Full report, checkpoint hashes, commands and limitations](cv_temporal_football_detector_m22.md) · [Measured aggregate evidence](evidence/cv_m22_reviewed_results.json) · [Current UI](evidence/cv_m22_reviewed_workspace.jpg). Earlier sections are historical verification snapshots.

---


## Historical UI verification — automatic save and next (2026-11-20)

The [M22 review](http://127.0.0.1:5173/?review=m22&recording=team_goal) now keeps one source frame and enlarged proposal previews visible. Keep using **Accept proposal** / **Not the ball**; after all proposals have been reviewed, the complete decision **saves automatically and advances only after the server confirms it**. There is no Save button or per-frame confirmation checkbox. Go back to correct choices; corrections save automatically. Optional context, notes, examples and settings are collapsed. Incomplete browser drafts survive navigation. Failed saves keep the current question and offer Retry; no repeated automatic error requests.

All 150 original tasks remain. **Six existing M22 labels, 60 original M19 reviews and 20 saved withdrawn M21 records are byte-identical.** Rejecting proposals alone never becomes an absent-ball label, and unreviewed model suggestions are never saved as truth. This UI change performed no training, task regeneration or Azure write.

Verified: **171 frontend tests, 21 focused backend tests, typed production build and two Chrome cases (15.0s)** covering all three clips, back/correction, automatic advancement, failure recovery and desktop/mobile layouts. Six mocked browser payloads passed real backend validation without saving test labels. Live readiness is 200 / 15 usable recordings; both servers remain running. [Evidence](evidence/cv_m22_review_simple.json) · [Simpler UI](evidence/cv_m22_review_simple.jpg). The broader M22 model results and original verification snapshot follow.


## Historical initial M22 detector — accuracy regression (2026-11-20)

**TRAINING, THREE-CLIP INFERENCE, EVALUATION AND M22 FRONTEND VERIFIED / ACCURACY TARGETS NOT MET / NO PROMOTION.** One three-frame ImageNet ResNet-18 + 64-channel FPN + CenterNet detector ran on all **1,701 frames** of test_match, team_goal and southampton. It reuses the fixed M21 offline DAG and unchanged M19 pass rules. The approved official ResNet-18 initialization download was 46,830,571 bytes. No new dataset, paid compute, Azure write or full-match CV was performed.

| Development system | Ball correct / false / missed | Precision / recall / F1 | Completed passes matched |
|---|---:|---:|---:|
| Frozen M20 control | 10 / 4 / 21 | 71.4% / 32.3% / 0.444 | 1 / 7 |
| M21 offline DAG | 11 / 2 / 20 | 84.6% / 35.5% / 0.500 | 0 / 7 |
| M21 temporal + offline | 17 / 9 / 14 | 65.4% / 54.8% / 0.596 | 0 / 7 |
| Final trained M22 + fixed DAG | **8 / 22 / 23** | **26.7% / 25.8% / 0.262** | **0 / 7** |

M22 per-clip ball TP/FP/FN: **8/4/3, 0/10/11, 0/8/9**. It repeatedly follows incorrect objects on team_goal and southampton despite high model-observation coverage; that coverage is not accuracy. The initial strong-only model scored 0/1/31. The same architecture's final bounded campaign adds 120 existing organizer-labelled SoccerNet triplets as **weak positive-only supervision, weight 0.15**; no unknown background becomes negative truth. Each of three fits excludes its target recording from human training/validation. Only 34 known human ball frames exist across the three sources. All original 60 reviews remain unchanged development data, with no untouched independent final test. Original-match overlap with external weak material is not fully established. M14 stays default; M20 remains the control.

**150 source-inspected development review frames are ready (50 per approved clip).** Open [M22 football training review](http://127.0.0.1:5173/?review=m22&recording=team_goal), inspect/accept/correct proposals or mark absent/uncertain. Once all proposals are reviewed, the page automatically saves and advances after server acknowledgement. Model suggestions are not truth. New labels have their own versioned store; none were fabricated. The withdrawn 48-task M21 page now shows a notice and rejects POST with 410; historical labels/exports remain preserved. Do not review that withdrawn set.

At [the clip workspace](http://127.0.0.1:5173/?recording=team_goal), choose **Ball review → M22 — Temporal Football Detector** for M20/M22 playback comparison, source heatmaps, observed/inferred diagnostics, per-clip results, all seven pass failure traces, model provenance and review controls. Chrome verified playback, seeking, heatmaps and checkpoint-isolated grounded Local Ask on all three clips with no page errors. M22 Ask explicitly describes experimental pass estimates, not verified match totals. Two whole-test_match estimates remain unreviewed; zero matches in the seven reviewed references is the accuracy result. Unsupported goals/shots/tackles/accuracy/possession remain unavailable.

**Verified:** 1,082 backend tests run / 1,081 passed / one skip; 164 frontend tests; typed production build; all three strict M22 sidecars; 12 primary cached-analysis rerun hashes match; completed-training resume verifies all three checkpoints. All 11 final Chrome cases passed in one 2.4-minute run, including Azure full-half playback, goal compilations, player focus, all existing CV modes and both M22 workflows. Earlier overlapping runs had timeouts; existing iCloud-offloaded artifacts/small caches were restored and the final checks followed processing completion and a clean restart. No frozen input was replaced.

Live Azure-backed health/ready/catalog return 200, readiness has **15 usable recordings**, existing 118575_clip view returns 200 / 481 events, grounded Local Ask 200 / 14 facts, video range 206. All three M22 metadata/frame/Local Ask endpoints return 200. Canonical Azure analytics and media remain Azure-backed; M22 inference outputs and these three CV videos remain local and must stay downloaded. No Azure setting change is needed. Next: collect source-verified ball corrections/hard negatives, retrain this architecture, and obtain explicitly chosen useful unseen footage before independent acceptance. M23 has not started.

[Full M22 report, checkpoint hashes, exact commands and limitations](cv_temporal_football_detector_m22.md) · [Aggregate measured evidence](evidence/cv_m22_results.json) · [Verified M22 UI](evidence/cv_m22_workspace.jpg). Sections below are historical verification snapshots.


## Historical M21 review correction;  next milestone proposal (2026-11-19)

**DO NOT COMPLETE THE CURRENT 48 M21 REVIEW TASKS.** The user reports no relevant player/ball action in the selected excerpts and says the Azure full-match source was not selected for M21 review. The tasks are withdrawn from the evaluation plan. Selecting fixed offsets without a source-suitability check was an error: playback/form tests did not verify useful football content. This correction records the user's report; no new visual audit or model run is claimed.

Keep the old task manifest, source excerpts, acquisition record and any saved M21 labels as an audit trail. The original **60 short-clip reviews remain unchanged development evidence**. The withdrawn tasks were not used for M21's published development accuracy, so those measurements remain applicable with their existing limits. **No independent final test or replacement review set is ready.** This documentation update does not disable the old review route.

**Recommended next milestone: M22 — Reliable small-ball detection and pass recovery.** Start with `test_match`, `team_goal` and `southampton`; check source content before proposing any new review windows; improve actual visual detection and false-positive rejection; diagnose each missed pass; preserve evidence gates and previous annotations. Additional sources, especially the uploaded full match, require an explicit user selection. More labels from existing development videos must not be called independent cross-match validation. Complex 3D and full-match processing are deferred. **M22 is proposed, not started.**

[Read the updated next-milestone document](next_milestone_m22.md). No training, inference, replacement task generation, label changes or Azure writes occurred in this correction. Earlier engineering test counts and live-service results below are the previous verification snapshot, not new checks of source relevance.


## M21 advanced perception experiments (2026-11-19)

**20 CONFIGURATIONS EXECUTED / OPT-IN UI VERIFIED / MAJOR ACCURACY UPGRADE NOT ESTABLISHED.** Read the completed human evaluation first, then prioritized small-ball inference, cross-clip behavior and false-positive rejection. Fresh inference processed all **1,701 frames** of test_match, team_goal and southampton. Compared dense/current-pixel detection, deterministic and source-separated learned temporal verification, past-frame fusion with current-pixel re-detection, Viterbi and skip-edge DAG optimization, matched IMM ablations, alternate player association, camera smoothing and additional pass verification.

| Development result | Ball TP / FP / FN | Precision / recall | Completed passes matched |
|---|---:|---:|---:|
| M20 control | 10 / 4 / 21 | 71.4% / 32.3% | 1 / 7 |
| Offline DAG | 11 / 2 / 20 | 84.6% / 35.5% | 0 / 7 |
| Multi-frame + matched IMM | 15 / 8 / 16 | 65.2% / 48.4% | 0 / 7 |
| Temporal + offline | 17 / 9 / 14 | 65.4% / 54.8% | 0 / 7 |

New inference finds four of team_goal's 11 reviewed visible balls, but adds five false detections. Higher recall alone does not satisfy the combined ball/pass selection policy: **M21 selects M20 control; ordinary M14 remains default.** An isolated second-stage check preserves M20's one pass and adds none. Player alternatives do not beat M9 on the three matched continuity pairs (nine unmatched; no negative pairs). Camera smoothing worsens internal feature residuals and was not adopted. Real 3D remains unavailable without verified full camera geometry; no physical heights/speeds or inferred points enter football facts. Existing analytics/possession/GSR and validation gates are unchanged.

The original **60 labels remain byte-identical and are development evidence**. The 48 tasks created from the two Azure excerpts are **withdrawn following the user's source-relevance and source-scope correction above**. Their historical acquisition and interface checks did not establish a suitable evaluation set. Independent evaluation and training-source overlap checks remain pending. No large download, full-match CV run, hosted LLM request, Azure upload or video deletion occurred.

Open a short clip at localhost:5173 and select **Ball review → M21 Advanced Perception · opt-in**. Side-by-side source video, experiment metrics, candidate diagnostics and experiment-isolated grounded Ask are available. The prior M21 review is withdrawn; see the [next-milestone proposal](next_milestone_m22.md). **1,062 backend tests run / 1,061 passed / one skip; 159 frontend tests, typed production build and nine Chrome cases passed.** All 60 sidecars validated and 240 primary rerun hashes match. Live Azure-backed `/health`, `/ready`, `/recordings` return 200, readiness has **15 usable recordings**, existing Azure view/grounded Local Ask return 200 and video ranges 206. Servers are running; no Azure settings change is needed. Keep the local CV videos and sidecars. [Full M21 report, exact commands, confidence intervals and remaining work](cv_advanced_perception_m21.md) · [Aggregate evidence](evidence/cv_m21_results.json). Sections below are historical verification snapshots.


## Completed human-review evaluation (2026-11-18)

**ALL 60 REVIEWS RECEIVED / FROZEN OUTPUTS EVALUATED / ACCURACY ACCEPTANCE NOT ESTABLISHED.** Each short clip has 20 saved reviews. Eligible references are 34 known ball frames (31 visible), six exhaustive pass windows containing seven completed passes, and 12 same-person continuity pairs. Two uncertain ball frames and six uncertain/incomplete pass windows are excluded and counted.

| Version | Ball correct / false / missed | Ball precision / recall | Pass matches / reference passes |
|---|---:|---:|---:|
| Original M14 | 6 / 3 / 25 | 66.7% / 19.4% | 0 / 7 |
| Original M16 | 9 / 2 / 22 | 81.8% / 29.0% | 0 / 7 |
| M19 | 9 / 2 / 22 | 81.8% / 29.0% | 1 / 7 |
| M20 | 10 / 4 / 21 | 71.4% / 32.3% | 1 / 7 |

M20 gains one correct ball and two false detections over M19; it misses all 11 reviewed visible balls on team_goal. The sole matched pass is the existing test_match event, with no pass improvement over M19. Only three of 12 continuity pairs match unique model boxes; all three agree, but nine excluded pairs and no different-person negatives prevent an overall identity-accuracy claim. One reviewer, sparse development samples and wide intervals do not establish generalization. **M14 remains default; M20 stays opt-in.**

Live annotations remain byte-for-byte identical to the private evaluation snapshot. No raw labels/reviewer details, source videos or weights are published. No training, threshold change, Azure upload or long-video processing occurred. **82 focused backend tests passed; frontend/health/recordings 200; ready 200 / 15 usable recordings.** No Azure configuration change is needed. [Evaluation, per-clip findings and commands](cv_human_evaluation_2026_11_18.md) · [Aggregate evidence](evidence/cv_human_evaluation_2026_11_18.json). Earlier label counts and pending statuses below describe their original verification snapshots.

## Review save validation fixed (2026-11-18)

The review form now blocks incomplete submissions and shows **To save this task** guidance before any request. Both player boxes are required for same/different continuity labels; visible balls require valid boxes; pending releases, same-frame/reversed/out-of-window pass marks and invalid reviewer fields cannot be submitted. A browser timestamp precision bug that could turn pass-window start frame 31 into frame 30 is corrected. The exact field behind the user's original 422 is not available from the console trace alone; these client-side failures were independently reproduced.

Specific backend validation errors now appear beside Save; failed requests keep edits, duplicate in-flight saves are blocked, and success clears when fields are edited again. Save requires the server's positive acknowledgement. There is no automatic save or retry while editing. Server validation and human-reference semantics remain unchanged. **All 17 existing saved annotations are byte-for-byte unchanged.** Verification: **155 frontend tests, eight existing backend annotation-validation tests, typed build and three Chrome cases passed**. Browser writes were mocked; two captured valid payloads passed the real validator without saving. [Results](evidence/review_save_validation_2026_11_18.json).



## CV workspace startup routing (2026-11-18)

The backend was healthy (health/ready 200, 15 usable recordings), but a direct `?recording=test_match` link briefly mounted the analytics dashboard before recording capabilities arrived. That sent unsupported `/score` (404) and `/view` (503) requests for a CV-only recording. The frontend now waits for discovery before mounting a workspace and offers retry for unresolved nondefault links. Eight recording-router tests and the typed production build passed. A live Chrome check delayed discovery deliberately, loaded M20 and observed zero unsupported test_match score/view requests or page errors. No backend analytics availability or score semantics were changed.


## M20 trajectory-guided visual ball tracking (2026-11-18)

**ENGINEERING COMPLETE / OPT-IN EXPERIMENT / INDEPENDENT ACCURACY PENDING HUMAN REVIEW.** Fresh YOLO global/tiled inference ran on all 1,701 short-clip frames plus **1,199 actual trajectory-guided crop views**. A four-mode IMM reuses M8 camera transforms and M19 one-to-one association/pass gates. Direct observations against the same-input M19 control: **408→410 / 541**, **6→30 / 500**, **96→147 / 660** (test_match/team_goal/southampton). Qualified pass estimates remain **1/0/0**, candidates **9/0/2**; the one estimate is the existing unreviewed M19 source event. Predictions and ambiguity never count as observed flight.

The result is mixed: track-change proxies worsen **11→17** and **11→21** on test_match/southampton; M14 still has better coverage on two clips. Motion-only ablation gives **402/7/90** observed frames, showing a contribution from real crop detections. Neither higher coverage, covariance probabilities nor a higher-resolution model establishes independent accuracy. No training, large checkpoint download, Azure upload, canonical analytics change or long-video processing occurred.

Select **Ball review → M20 Trajectory Tracking · opt-in**. The synchronized overlay distinguishes observations, predictions/covariance, search crops, rejected candidates and motion hypotheses; comparison, seeking, player focus and version-isolated assistant facts work. M14 remains the default. **33 original-file hashes**, including four saved annotations, remain unchanged; 15 replay output hashes match. **1,028 backend run / 1,027 passed / one skip; 130 frontend passed; typed build and seven Chrome cases passed.** Real Azure-backed readiness is **200 / 15 usable recordings**; source ranges 206, existing grounded Ask/view 200. No Azure settings change is needed. [M20 report, architecture, measured failures and commands](cv_trajectory_tracking_m20.md) · [Portable results](evidence/cv_m20_results.json). Earlier sections are historical snapshots.


## Review control visibility fix (2026-11-17)

The independent review page now uses explicit dark button/input/textarea surfaces, readable enabled and disabled text, separated field labels and responsive action rows. This fixes inherited pale text on browser-default white controls. Verified in Chrome at 1440px and 390px widths: ten controls have a minimum measured text contrast of 7.83:1, no horizontal control overflow and no page errors. Both existing review form tests and the typed production build pass. No human annotations were written. [Verification](evidence/review_control_visibility_2026_11_17.json).


## Current M19 tracking and independent review workflow (2026-11-15)

**OPT-IN EXPERIMENT IMPLEMENTED / HUMAN ACCURACY EVALUATION PENDING.** All three clips processed reproducibly; 30 output hash comparisons match and 18 original video/world/ball/model/upstream hashes remain unchanged. M19 on frozen M16 detections changes direct observations **393→408**, **6→6**, **77→96** (test_match/team_goal/southampton). Qualified pass estimates: **1/0/0**, review candidates **9/0/2**. The one test_match estimate uses direct ball frames 66–75,79,83 and unchanged pass gates. It is unreviewed. M14 remains the default; M14 has better coverage on two clips and its M19 association has worse fragmentation. A matched shorter-TTL ablation removes the new estimate. No measured player-ID/team accuracy improvement is claimed; conservative player links remain zero.

**60 model-independent source tasks are ready**, with original-frame boxes, continuity pairs and exhaustive pass/non-pass windows. User confirmed no labels; none were fabricated. Precision/recall/F1 remain undefined. Select a CV clip, then **Ball review → M19 association · opt-in**, or open [independent review](http://127.0.0.1:5173/?recording=test_match&review=m19). Version changes reset assistant context/video and keep source/manual identity provenance. No local CV video deletion or Azure upload is needed. Readiness remains **200 / 15 usable recordings**. Backend **989 run / 988 passed / one skip**, frontend **125 passed** and typed build passed. Six Chrome integration cases passed, including opt-in assistant video, model-blind review and existing full-match/player-focus regressions. [M19 report and commands](cv_tracking_passes_m19.md) · [Portable measured results](evidence/cv_m19_results.json). Earlier sections are historical snapshots.


## Current short-clip CV pass review (2026-11-13)

**NEW PASS STAGE EXECUTED / UPSTREAM CV SNAPSHOTS VALIDATED AND REUSED / LIVE FRONTEND VERIFIED.** All 1,701 frames of test_match, team_goal and southampton passed through the new experimental pass layer after source/world/M14 ball hash/schema/clock validation. This reused existing neural inference; no new training, frame sampling, Azure publication or canonical SoccerTrack artifact was created.

|Clip|Completed-pass estimates meeting all gates|Possible transfers for review|Ball directly observed|
|---|---:|---:|---:|
|test_match|0|5|214/541 (39.56%)|
|team_goal|0|1|39/500 (7.80%)|
|southampton|0|2|163/660 (24.70%)|

**Eight candidates are not eight confirmed passes.** Sparse ball observations, ball-track breaks, identity/team uncertainty and missing visible release/flight prevent reliable totals. Zero qualified detections does not mean no passes occurred. Goals, shots, tackles, attempts and accuracy remain unavailable/null. M16 comparison uses unchanged gates and yields 8/0/2 candidates, also zero qualified passes; default M14 remains active.

Refresh localhost:5173 and select a CV clip. **Pass analysis** adds player summaries, source-linked candidate review and review-video creation. Videos visibly say **POSSIBLE TRANSFER — NEEDS REVIEW** and mark the focused player before the event. New JSON/CSV tables and frame evidence are in `outputs/world_model/cv_passes_v1/<clip>/`. Optional event corruption is rejected without removing valid video/CV recordings. Experimental events do not grant canonical artifact/football-Ask readiness; ordinary CV Ask stays 503, while the unified assistant exposes limited pass facts.

**949 backend run / 948 passed / one expected skip; 122 frontend tests and typed build passed;five Chrome cases passed.** Real Azure-backed health 200,ready 200/**15 usable recordings**,three CV event endpoints 200,existing Azure view/grounded Ask 200 and video 206. All prior clip/full-half score/maps/goal/sprint regressions passed. Original source/world/M14 ball hashes were independently rechecked unchanged. Long-video processing was deferred at the user's request. [Current report, reproduction, results and limitations](cv_pass_detection_v1.md) · [Portable evidence](evidence/cv_passes_v1_results.json).


## External match source video uploaded (2026-11-13)

**RAW VIDEO UPLOADED / SIZE VERIFIED.** The user-provided Tottenham vs Arsenal MP4 was streamed to `tactiqaistorage/soccertrack-v2/external_matches/vibuxer_z4ny0atm95s8/full_match.mp4`: **759,278,077 bytes**, 91 ordered 8-MiB-or-smaller blocks, content type `video/mp4`. The full source video was not saved on the Mac. Source-stream SHA-256 is stored as blob metadata; per-block content-MD5 checks and a final size check passed. This is a video-source upload only: no analytics run, canonical artifact bundle or new frontend registration is claimed.

The script now accepts exported `VIDEO_URL`, `.env` or `--url`, gives a clear missing-input error, rejects incomplete/non-video responses and protects existing blobs using a create-only commit. A completed-stream checkpoint preserves ordered blocks/checksum for commit retries. An initial commit failed because an added redundant `etag` argument is incompatible with this SDK's `IfMissing` condition; that was fixed, the stream was sent again and the corrected upload passed. Eight focused regression tests pass, including actual SDK serialization and commit recovery. No previous video or analytics was overwritten. The first and last 4,096 source/Azure bytes match; the source-stream SHA-256 matches blob metadata. [Upload guide and exact command](stream_video_to_azure.md) · [Verified upload evidence](evidence/external_video_upload_2026_11_13.json). Earlier application readiness results below retain their original verification dates.


## Current player focus and video experience (2026-11-11)

**IMPLEMENTED / REAL AZURE AND CHROME VERIFIED.** Selecting a player now puts the page and assistant into explicit **Player focus**. New player selections clear stale context; bare questions stay scoped to that player. **Back to match** clears focus. Only the latest question/answer/video remains visible, and unfinished replaced videos are cancelled. Normal video answers hide timestamp lists, detailed metrics/illustrations and raw evidence behind an off-by-default **Developer mode** toggle. Player summaries use readable shots/goals/pass-completion/tackle/interception sentences.

Player-specific videos automatically mark the selected player during available lead-in frames. Full halves use hash-verified original image-foot coordinates with exact actor/clock joins; clip/CV boxes retain their checked mappings. Missing, overlapping or off-screen observations suppress the marker. Actual Player D pass: **241 marked frames, 90 before the event**. Actual fastest measured run: **7.50 m/s one-second mean**, 213 marked frames including 120 before it. This run did not meet the unchanged sustained sprint criteria and is explicitly labelled as a run. No single-frame peak or fabricated sprint is substituted.

Goal buildup is shorter: **15 seconds before/five after normally; 20 before/five after when buildup is requested**. Actual three-goal compilation: **75.021333 seconds**, down from the earlier 120-second example. Score remains recorded **0–3**. Health/readiness remain 200; readiness has **15 usable recordings**.

**920 backend run / 919 passed / one expected skip; 119 frontend tests and typed production build passed; four Chrome cases passed.** Live checks include marked pass/run video creation, playback, current-player synchronization, one-result replacement, developer toggle, shorter goals, both full halves, existing team_goal viewer and mobile layout. No new hosted LLM call, Azure upload, model training or video deletion. Existing Azure settings and startup command remain valid; refresh localhost:5173. [Current report, actual images and limits](player_focus_update.md) · [Portable results](evidence/player_focus_results.json). Earlier durations, stacked-conversation screenshots and test counts below are historical.


## Current match experience — score, goal videos and player reports (2026-11-11)

**IMPLEMENTED / LIVE AZURE AND CHROME VERIFIED.** Refresh http://127.0.0.1:5173. The simpler workspace shows the recorded score, original video, pitch and one Ask TactiqAI input. Click a player to open complete statistics, an observed-position heatmap and a filterable pass endpoint map. Team summaries and detailed evidence remain available behind tabs/inspectors. No third-party ratings, portraits or unconfirmed jerseys are invented.

The loaded 118575 halves report **Team A 0–3 Team B**, deduplicating overlapping clips. “Show me all the goals with buildup” now generates a real full-half MP4, including when requested from the second half. Actual verified compilation: **three goals, 33.96 s before / 6.04 s after each, 120.021333 s total**. Goal timeline buttons open 30 s before the event where source footage permits. Buildup is bounded lead-in footage, not a reconstructed possession claim.

Full-half rendering uses an ETag-conditioned, bounded Azure range gateway: **196,608,887 bytes read** from the 3,550,087,937-byte first-half source, without caching the entire video. Source clocks, canonical artifact validation and final output hashes remain strict. Stream manifests explicitly distinguish ETag source identity from a whole-video SHA-256. Full-half player portraits remain unavailable without validated boxes.

The configured LLM is now the primary interpreter, followed by closed-plan validation and deterministic evidence services. **Two live Gemini interpretations passed; one explicitly approved contextual follow-up used the visible local fallback and still produced all three goals and a completed video.** This is not universal natural-language accuracy. Player R's first-half report was verified: shots 1, goals 0, completed passes 22/31 attempts (estimated 70.97%), tackles 1, inferred interceptions 5; heatmap observed 2,869.32 s and 30 valid pass-map arrows. Tracked minutes and transfer statistics retain their coverage/estimate limitations.

**905 backend run / 904 passed / one expected skip; 116 frontend tests and typed production build passed. Three Chrome cases passed, followed by one focused pitch-click/goal-lead-in recheck.** Health 200, readiness 200 / **15 usable recordings**, all12 Azure analytics sources and three local CV reviews available. Full-half streaming/seeking, ordinary grounded Ask, player-stat chat, real compilation playback/seeking, source navigation and mobile overflow passed. Workspace payload62,731,201→12,263,480 bytes (~80.45% smaller); full evidence responses remain unchanged.

No Azure setting change, upload, video deletion or model training was required for this update. Azure stores/streams SoccerTrack media; application/rendering compute remains on this Mac. Keep local CV originals. [Current feature report, exact commands, actual results and limits](match_experience_update.md) · [Portable results](evidence/match_experience_results.json). This section supersedes earlier highlight/UI limitations and historical test counts below.


## 118575 full match — active Azure halves (2026-11-11)

**PROCESSED / AZURE-VERIFIED / FRONTEND-VERIFIED.** Select **118575_h1** (47:54, 71,850 frames) or **118575_h2** (48:57, 73,425 frames) at localhost:5173. Both panorama videos are 4096×1080 at 25 FPS and remain in Azure; neither multi-gigabyte video was downloaded. The existing full-half GSR analytics ran locally, using the compact full-half cache and Azure-matching BAS/ball inputs. No detector retraining or new independent accuracy claim.

Recorded goals: **3 + 0**; shot-category entries: **10 + 11**; completed transfer estimates: **301 + 297 = 598**. Tracked identities across each half: **22 / 29**, not simultaneous-player counts. Existing possession, tactical and alignment rules remain unchanged.

Both create-only canonical bundles are published in `tactiq-artifacts`, 23 blobs each, and passed fresh-download/hash/schema/readiness/view/grounded-Ask verification. Small-block retry completed the uploads after initial attempts failed before manifest publication. Explicit panorama routing preserves private authorization, ETags and byte-range seeking. Current configuration includes both halves; no user Azure setting change is needed.

Final health/readiness/catalog and half views/Ask are available; readiness **200 / 15 usable recordings**. Both Ask responses are grounded with 14 evidence rows; video ranges206. Chrome verified full-half playback, seeking to25:00, tactical synchronization and301/297 answers; the existing team_goal viewer also passed after restoring a transient local file-read timeout. One complete-validation retry now handles that timeout, while corruption and repeated timeout remain rejected.

**892 backend run /891 pass /one expected skip;113 frontend tests and typed build pass; full-half and restored team_goal Chrome cases pass.** At this initial full-match verification, generated compilations were unavailable; the current update above enables bounded full-half rendering. Full-half photo cards still require validated boxes; short-clip player boxes are never reused on the full-half clock. Existing ten clips and all three CV recordings remain available.

[Full-match report, exact startup/reproduction commands and limitations](full_match_118575.md) · [Portable actual results](evidence/full_match_118575_results.json). Processing and application compute remain on the Mac; Azure stores/streams the videos and validated analytics. M18 remains the latest product milestone.


## M18 — Unified AI match assistant and visual player setup (2026-11-11)

**Implemented locally / source-verified / experimental measurements clearly labelled.** One **Ask TactiqAI** conversation now handles factual questions, player action/count queries, rankings, comparisons, combined pass explanations/video, sustained-run highlights and same-match follow-ups. M17 rendering/Ask tools/providers are reused. Detailed IDs and JSON remain in a collapsed inspector. Gemini returned one user-approved live structured plan without fallback; Microsoft structured planning is contract-tested, not newly live-verified.

Match setup provides 22 source-player cards and 66 candidate images on 118575_clip, alternatives/zoom, colour swatches, explicit number/name/team/role confirmation and undo. Identity is source-, session-, recording- and time-scoped; duplicate same-team/time numbers are rejected and uncertain CV segments are not merged. Old browser names are drafts until confirmed. No raw tracker ID is promoted to a jersey number.

|Verified check|Result|Limit|
|---|---|---|
|Local language / identity resolution|50/50 requests; 25/25 identity fixtures|Development labels, not independent 95% accuracy|
|Raw source events / actor attribution|50 TP / 0 FP / 0 FN; 50/50 actors|Annotation fidelity, not independent jersey truth|
|Player pass counts / rankings|220/220 attempts; 220/220 completions; 20/20 rankings|Existing coverage-qualified exports|
|Crop / moving marker consistency|66/66 crops; 169/169 drawn boxes|Pixel/source association; not human readability or field accuracy|
|Chat audit|16/16 code-free responses; 8/8 explicit numeric consistency checks|Small development audit|
|Preserved prior inputs|199/199 hashes unchanged|No M8–M17 research/model recomputation|

118575_clip has one qualifying default sustained run: **Player B, 171.00–172.36 s, estimated highest one-second mean 9.001 m/s**. Its MP4 marks 169/250 frames and suppresses 81 for missing/overlapping/truncated boxes. Smoothing 15/25/35 frames produces 1/2/6 qualifying runs and fastest estimates 9.001/8.812/8.770 m/s; same player wins. Raw sample-and-hold jumps remain audited. **Independent sprint boundaries/speed error and human jersey readability remain unknown. The 80% readability target is not established.** Real player7 requests ask for confirmation rather than fabricate an identity/count; browser manual-identity demonstrations use explicit test annotations.

**Tests:** 887 backend run / 886 passed / one expected skip; 113 frontend tests and typed build pass. All 24 current Chrome cases are verified across the full run and focused rechecks: initial full run 21 passed/three failed; all three and the unified demonstration passed a four-case recheck. Optional M16 revalidation, metadata wait and expected source-clock rejection are documented. All ten Azure source clips play/seek; final health/ready/catalog/view/ordinary Ask return 200, readiness **13**, Azure range **206**, grounded ordinary Ask **14 evidence rows**. M14 remains default; M16 review is available after validation.

**Known media limitation:** 132877_clip MP4 has 5,958 decoded frames versus 6,000 expected analytics frames. Existing source-clock validation correctly refuses generated clips; original playback and analytics remain inspectable. No video was retimed/replaced or uploaded. No Azure settings change is needed; keep local CV videos. No 118575_h1 entry exists in the current 13-entry catalogue and no availability is claimed for it.

From the repository root, reusing the existing Azure `.env` and CLI login:

```sh
AZURE_TOKEN_CREDENTIALS=AzureCliCredential MATCHMIND_ARTIFACT_STORE=azure \
MATCHMIND_PROVIDER=local MATCHMIND_CACHE=outputs/cache/azure_m17 \
MATCHMIND_HIGHLIGHT_CACHE=outputs/highlights_m18 \
TACTIQAI_BACKEND_PYTHON=/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python \
scripts/start_backend.sh
```

Frontend: `npm --prefix frontend run dev`; open http://127.0.0.1:5173. Existing source-cache capacity, download rights, manifest/schema/hash/clock checks and `MATCHMIND_*` names remain intact. No upload, video deletion, training or Git push occurred during M18. [Full M18 report, actual demonstrations, exact tests, commands, failures and limitations](unified_match_assistant_m18.md) · [Portable evidence](evidence/unified_match_assistant_m18_results.json). **Stopped at M18.** Earlier sections retain historical results; M17's two-input interface is superseded.


## M17 — AI Highlight Creator: implemented locally; general language coverage experimental (2026-11-08)

Ask for a video through **AI Highlight Creator** or the existing **Ask TactiqAI** form at http://127.0.0.1:5173. Supported recorded events produce real MP4s with source-linked moments, playback/seeking, original-footage links, more/shorter context and session-scoped follow-ups. Gemini interpreted a live request; local fallback and Microsoft structured-plan contracts are implemented. Live Microsoft M17 calls are not verified. Existing ordinary Ask grounding and M8–M16 analytics/model snapshots remain unchanged; no CV retraining or Azure upload occurred.

Event capabilities across ten Azure clips: **2 BAS goals, 13 BAS shots, 21 BAS crosses, 14 BAS tackles, 250 coverage-qualified tracking-estimated passes**. Unconfirmed shot/possession events require explicit review. The three CV-only videos have no verified football events. Jersey/home-away identities, validated shot speeds and chance quality remain unavailable. Buildup uses bounded fixed context, not a reconstructed attacking sequence; recap priority is a declared heuristic.

|Measured check|Result|Limit|
|---|---|---|
|Development language / follow-ups|50/50 labelled-component cases; 4/4 follow-ups|Development regression, not independent full-plan accuracy|
|Fresh language requests|18/20 (90%)|**95% target not achieved**; two idioms remain missed|
|Supported/unsupported evidence cases|20/20|Small labelled corpus|
|BAS event retrieval|50 TP / 0 FP / 0 FN|Fidelity to original source annotations, not new human adjudication|
|Longest recorded pass ranking|10/10 clips|Tracking-derived endpoint distance; not surveyed metric truth|
|Controlled media|15/15 fixtures|Audio/silent, aspect, rate, origin, rotation; does not establish 99% general reliability|
|Real examples|6 unique playable MP4s|13/13 source intervals bounded; 19/19 event provenance links|

Live examples: `118575_clip` has one annotated goal (21.05 s highlight), longer goal context (26.05 s), a 44.0 m recorded pass estimate (11.29 s) and a ≤60 s recap (about 50.72 s). `117093_clip` produces a three-shot compilation (about 30.02 s). `128058_clip` produces an explicitly unconfirmed-shot review (about 10.89 s). No second goal, verified home-team filter or CV-only goal is fabricated. All timings refer to the actual rendered files; AAC container duration includes packet granularity.

**Verified:** 845 backend tests run / 844 passed / one expected skip, including 34 new M17 tests; 109 frontend tests and typed build pass; 23 current Chrome application tests pass plus a final highlight recheck. Both archived world/ReID viewers pass. The historical M5 test retains its fixture mismatch (expects m5, current service correctly returns m8). Final health/ready/catalog return 200, readiness 13, Azure ranged playback 206, existing grounded Local Ask status ok / six evidence rows, wrong-match/session context 404. Default ball pipeline remains M14.

A persistent runtime replaces the lost temporary CV environment. From the repo root:

```sh
AZURE_TOKEN_CREDENTIALS=AzureCliCredential MATCHMIND_PROVIDER=local \
MATCHMIND_CACHE=outputs/cache/azure_m17 \
TACTIQAI_BACKEND_PYTHON=/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python \
scripts/start_backend.sh
```

Frontend: `npm --prefix frontend run dev`. Existing Azure configuration is reused. Keep local CV videos. Downloads are off unless the operator confirms rights and enables `MATCHMIND_HIGHLIGHT_DOWNLOADS=1`. Private clips/caches remain ignored local outputs; jobs expire and old session URLs do not survive restart. [Full M17 capability matrix, real examples, failures, limits and commands](ai_highlight_creator_m17.md) · [Portable evidence](evidence/ai_highlight_creator_m17_results.json). Stopped after M17; earlier milestone sections retain historical results.


## CV Milestone 16 — improved held-out detection; production targets NOT achieved (2026-11-03)

**IMPLEMENTED / LOCALLY VERIFIED / REFERENCE-EVALUATED / EXPERIMENTAL. M14 remains the default.** M16 adds soccer-fine-tuned YOLO11s, actual temporal image-crop CNN research, additive local recovery and multi-hypothesis tracking experiments. Validation selects the new detector at 640 / confidence .35 with the existing causal Kalman tracker; multi-hypothesis, local search and learned verification remain disabled. No post-TEST retuning. M8 camera, M9 players, M10–15 checkpoints/references, SoccerTrack analytics and Ask grounding are preserved.

Data: 3,040 organizer-positive training frames / 3,078 boxes, 288 VAL frames, and 1,073 fresh TEST frames from two unseen matches. Whole matches and source hashes are disjoint; old final TEST never enters training. These are **not independently visibility-certified positives**. There are 24 reviewed negative candidate regions, no verified full-frame negatives, and no independent ground-ball references. The user confirmed no additional ground references. The source-only local audit has 40 clear boxes and is not externally adjudicated.

|Identical 1,073-frame TEST|Frozen M14|Frozen M15|M16 selected|
|---|---:|---:|---:|
|TP / FP / FN|208 / 182 / 865|141 / 283 / 932|498 / 272 / 575|
|Precision / recall|53.33% / 19.38%|33.25% / 13.14%|64.68% / 46.41%|
|F1|28.43%|18.84%|54.04%|
|Accepted center-consistent observations|161/220|75/164|452/530 (85.28%)|
|GT-inconsistent predictions|202/325|43/60|55/150 (36.67%)|
|Independently validated pitch ball|0|0|0|

Correct-reference observed coverage increases from 15.00% to 42.12%, but true visible-ball coverage is unestablished. **85% F1, 95% tracking consistency, ≤5% incorrect predictions and validated ground-coordinate targets are not achieved.** Historical M14/M15 benchmarks remain separate protocols. Only two TEST matches support exploratory whole-match bootstrap intervals, not broad generalization claims. The external multi-view geometry audit maps 11/18 near-ground reference views (median 1.102 m / p90 1.714 m), using supplied calibration; it does not validate physical contact or camera estimation on user videos.

|Local source|Observed M14 → M15 → M16 / total|M16 predicted only|M16 processing FPS|
|---|---:|---:|---:|
|test_match|214 → 163 → 393 / 541|63|9.71|
|team_goal|39 → 60 → 6 / 500|9|37.18|
|southampton|163 → 134 → 77 / 660|56|7.26|

Coverage is not accuracy. On 40 source-only clear references, correct observations are 14 / 7 / 17 for M14 / M15 / M16. M16's improvement concentrates in test_match; team_goal and southampton regress. Unsupported pitch coordinates remain withheld. All 1,701 original world frames are unchanged outside the additive ball layer; M8 accepted-camera counts remain 269 / 456 / 600. Peak real-processing process RSS was ~2.22 GiB. End-to-end processing is not generally source-rate real time.

**Verified:** 811 backend tests run / 810 passed / one expected skip (31 new M16 tests), 105 frontend tests, production build, 22 current Chrome application tests, including Azure, all ball versions, smoothing, grounded Ask, pending-catalog fixture and event playback; standalone historical world/ReID viewers also pass. The historical M5 browser test fails its obsolete fixture expectation (`m5` required, current authoritative service `m8`); this is recorded separately, not treated as a passing regression. Direct schema-preserving frame serialization improves the measured local response latency without dropping evidence. Live health/ready/catalog return 200; ready includes 13 usable recordings. All ten Azure clips pass playback/analysis regression; Azure view 200, ranged video 206 / 1,024 bytes, grounded Local Ask 200 / status ok / six evidence rows. Three local CV sources expose explicit M14/M15/M16 metadata and frame requests.

At http://127.0.0.1:5173 choose a local CV recording, then **Ball review → M16 experimental**. Keep local CV videos. No Azure or environment changes are required. Start the backend from the repo root:

```sh
AZURE_TOKEN_CREDENTIALS=AzureCliCredential MATCHMIND_PROVIDER=local \
MATCHMIND_CACHE=/tmp/matchmind-azure-startup-cache \
TACTIQAI_BACKEND_PYTHON=/tmp/tactiq-cv-m1/bin/python scripts/start_backend.sh
```

Frontend: `npm --prefix frontend run dev`. [M16 report, reproduction, failures and figures](cv_ball_tracking_m16.md) · [Portable results](evidence/cv_m16_results.json). M16 remains experimental; no possession/passing/shooting/commentary changes. Earlier sections retain historical results.


## CV Milestone 15 — evaluated experiment; overall detection and metric targets NOT achieved (2026-11-02)

**IMPLEMENTED / LOCALLY VERIFIED / REFERENCE-EVALUATED / EXPERIMENTAL. M14 REMAINS THE DEFAULT BALL REVIEW.** M15 adds a separately selectable detector/motion experiment, bounded soccer YOLO fine-tuning, GRU and logistic verification trials, confidence calibration, uncertainty-guided local/global search, explicit predicted/observed provenance and synchronized comparison UI. M8 camera/M9 player authority, SoccerTrack analytics, Azure and grounded Ask are unchanged. No possession/passing/shots/commentary changes.

Fresh match-disjoint M15 dataset:240train/160VAL/200TESTframes, new nonadjacent SoccerNet clips in the same three publicly available games; original M14 TEST not tuned against. Additional source-only Codex annotation:27clear boxes/14uncertain exclusions across your3videos, not external adjudication or surveyed metric truth. Frozen original M14 metrics reproduce exactly. Same fresh200frame comparison:

|Metric|M14 frozen|M15 selected|
|---|---:|---:|
|Detector precision / recall|76.84% /36.50%|75.00% /24.00%|
|Detector F1 / FP per frame|49.49% /.110|36.36% /.080|
|Observed tracker center-consistency≤12px|66/80 (82.50%)|37/39 (94.87%)|
|GT-inconsistent predictions|28/52 (53.85%)|0/15 (upper Wilson95%20.39%)|
|Observed / predicted coverage|40.0% /26.0%|19.5% /7.5%|
|Independently validated metric ball|0|0|

This demonstrates a precision/coverage tradeoff, **not better overall detection or solved tracking**. Historical M14 F1=57.66% is a different200frame protocol. The fine-tune regresses VAL; generic YOLO11n320tiles/confidence.65 ties frozen M14 on VAL and is retained as the measured experiment. GRU, learned verifier and local search each regress the selection criterion and are disabled. No better-looking TEST ablation is promoted afterward. Nominal GRU regions are excessively broad;100%containment is not good calibration. Prospective visual confidence Brier .05636→.04518 improves.

|Real video|M14→M15 observed|M14→M15 predicted only|Supported metric|
|---|---:|---:|---:|
|test_match|214→163 /541|199→51|0|
|team_goal|39→60 /500|98→18|0|
|southampton|163→134 /660|181→44|0|

Coverage is not accuracy. Actual sidecars on27clear source-only reference frames:8/27M14 versus6/27M15correct observations;wrong predictions4/8versus0/2. The main video accuracy/metric targets remain **NOT ACHIEVED**. M14 had zero near-foot contacts; new perspective/foot cues do not independently resolve height. Ground/airborne calibration and independent metric references are missing, so pitch coordinates remain withheld. **PLANNED / NOT IMPLEMENTED:**reliable learned zero-height estimator, nonzero independently validated metric trajectories and predicted pitch markers.

**Verified:**780backend run/779passed/one expected skip (37newM15),102frontend tests,production build;all11Chrome application suites pass plus separate M14 ball browser test. All1,701preexisting world frames identical excluding the additive ball layer;camera counts269/456/600 unchanged. Live health/ready/catalog200,ready13;both ball versions queryable;Azureview200/range206/grounded Local Ask 200/statusok/6evidence;CV Ask 503. Fresh processing89.64/38.50/103.62s (~6.04/12.99/6.37fps),not source-rate real time. Research~236MiB plus~43MiBball sidecars before final reports/logs;peak RSS unmeasured.

At http://127.0.0.1:5173 select a CV recording, then **Ball review → M15 experimental**. Default stays M14;`?ball_pipeline=m15` is explicit API opt-in. Keep local CV videos. No environment or Azure change required. [Full M15 results, failed components, figures, source audit, commands and limitations](cv_ball_tracking_m15.md) · [portable results](evidence/cv_m15_results.json). Stopped at M15;earlier sections below retain historical verification.


## CV Milestone 14 — experimental image-ball evidence; metric reconstruction unproven (2026-11-02)

**IMPLEMENTED / LOCALLY VERIFIED / REFERENCE-EVALUATED / EXPERIMENTAL.** Real pretrained Faster R-CNN MobileNetV3 detector, small overlapping tiles, bounded ball-head fine-tuning comparison, causal Kalman association, M8 camera compensation, physical gates, explicit ambiguity/occlusion hypotheses and expiring predictions. Separate VIDEO_CV canonical ball sidecars attach to the synchronized frontend for test_match, team_goal and southampton. Original M8 camera/M9 player fields are unchanged across all 1,701 frames; SoccerTrack analytics, Azure and Ask grounding retain their semantics.

Match-disjoint original SoccerNet image-ball GT:124train/160validation/200TESTframes. Validation-only sealed selection chose generic256tiles/confidence0.5 rather than the fine-tune. Held-out IoU.25 precision60.0%,recall55.5%,F1.5766;480tiles precision98.1%/recall25.5% is a reported tradeoff, not a post-TEST selection. Fine-tune precision27.81%/recall75.5% has excessive false positives. Physical constraints improve accepted center-consistency82.79%→85.19% while reducing coverage; camera compensation worsens prediction consistency. Installed tracker predictions are GT-inconsistent34/50times on this small reference protocol. This is not production-grade tracking.

|Real video|Direct image observations|Predicted only|Supported metric ball frames|
|---|---:|---:|---:|
|test_match|214/541 (39.56%)|199/541|0|
|team_goal|39/500 (7.80%)|98/500|0|
|southampton|163/660 (24.70%)|181/660|0|

Coverage is not accuracy; these three videos have no independent ball GT. **NOT DEMONSTRATED: reliable real-video metric ball reconstruction (acceptance criterion5).** Conditional M8 ground-contact mapping is implemented/tested, but no real frame passes; airborne/unknown-height points never become authoritative pitch balls. **NOT IMPLEMENTED:**true3D height, ball possession/passes/shots/commentary or CV football Ask. **PLANNED:**independent visibility/height labels, stronger tiny-ball localization and prediction calibration.

**Verified:**743backend tests run/742passed/one expected skip (55newM14);96frontend tests;production build;all11Chrome application suites passed in a settled full run, including10Azure clips and3CVsources. Initial browser run hit502 during backend restart and was interrupted. Health/ready/catalog200,ready13;Azureview200/video 206/grounded Local Ask 200/statusok/6evidence rows. Neural offline end-to-end338.48/88.39/502.38s for the three videos;not real time. Research root~1.62GiB plus~57.9MiBball sidecars;MPS snapshots are not peak memory.

Use http://127.0.0.1:5173 and select a CV recording;refresh to see Ball evidence/navigation. No environment setting change or Azure upload required. Keep local CV videos for playback. [M14 architecture, source audit, metrics, failures, commands and limits](cv_ball_tracking_m14.md) · [portable verified results](evidence/cv_m14_results.json). Originalregistry:`configs/serving/cv.json`;optionalballregistry:`configs/serving/cv_ball.json`. Earlier sections below retain historical verification. Stopped at M14.


## CV Milestones 12–13 — expanded-data pilot evaluated; M8/M9 remain active (2026-11-02)

**M13 DOES NOT BEAT M10 UNDER THE LOCKED ACCEPTANCE GATE. Integration is not justified.** IMPLEMENTED / LOCALLY VERIFIED / EXPERIMENTAL. Public SoccerNet Tracking data expanded training from5,361crops/51annotated identities to6,592/75 (+47.1%identities). New validation535crops/11identities; new TEST966/21, with8/20eligible retrieval identities. Original M10/M11 TEST/results are preserved historical benchmarks, never reallocated for selection.

**Source/legal/split limits:** audited SoccerNet Tracking/ReID/GSR, SportsMOT and further SoccerTrack availability before large payloads. Used a bounded public SoccerNet Tracking sample under research-only source scope; no full archives/cloud writes/deployment. Original within-clip GT and same-game numeric team/jersey alias guards; no tracker pseudo-labels or OCR. Match/identity-key/team-scope/crop/source-hash checks pass; repeated white-blue club excluded from validation. **Independent worldwide physical-player split certification is NOT VERIFIED**, because no global registry/rosters were supplied. This strict acceptance guarantee is not claimed complete. Green-uniform bias in an inherited HSV quality filter was found and fixed uniformly before training; provisional extraction archived.

|Identical fresh broadcast TEST|Crop same-team Rank-1|Crop mAP|Weighted tracklet mAP|
|---|---|---|---|
|M9 generic OSNet|26.67%|27.06%|47.21%|
|M10 Soccer-OSNet|38.33%|39.88%|66.57%|
|M11 best ViT|23.33%|28.78%|50.91%|
|M13 old-data control|33.33%|37.31%|63.38%|
|M13 expanded triplet|48.33%|45.92%|68.67%|
|M13 selected contrastive x0.25|38.33%|44.11%|63.42%|
|M13 alternative x1.0|50.00%|47.90%|73.92%|

Fresh VAL selected contrastive x0.25epoch6 and quality-weighted aggregation, before TEST. Added data improves its controlled triplet comparison, but the selected model fails the combined crop/tracklet gain rule. x1.0 scores better on TEST but is not promoted post hoc. Learned pooling does not help. New one-game broadcast evaluation shows partial crop transfer; consistent reassociation/broad generalization is unproven. Original historical protocols are reported separately. Selected model VAL-calibrated TEST precision57.14%/recall4.44% is not deployment-grade calibration.

**Actual shadow accepted / ambiguous / rejected targets:** test_match M9=1/1/85,M10=1/3/83,M13median=2/0/85,M13selectedpool=1/2/84; team_goal1/4/30,2/2/31,1/2/32,2/2/31; Southampton6/1/28,8/0/27,5/2/28,4/3/28. Accepted totals8/11/8/7. Original M8 geometry/M9 teams/physical gates/global assignment/uncertainty retained. Zero measured duplicate/impossible accepted links is not identity accuracy. All26existing references compared;9changed connections visually reviewed, with indeterminate cases and an internally conflicting source fragment retained explicitly. Independent incorrect-reconnect accuracy unavailable.

**Verified:**688backend tests run/687passed/one expected skip, including22M12/M13tests;86frontend tests and TypeScript/build pass. **All10Chrome application suites passed in one run (2.1min)**, including all10Azure clips and all3CVsources. Live health/ready/catalog200,ready13;Azure 118575view200/range206/grounded Ask 200with6evidence rows. CV metadata remain cameraM8/playerM9;CV Ask 503. Baseline hashes preserve M8/M9 and frozen M10/M11 inputs. Visual selection343.13s on MPS;294.32straining/44.13svalidation timers. ~0.4GBresearch artifacts at report generation; peak memory unmeasured.

Use http://127.0.0.1:5173; **no setting change required**. Production stays M8/M9. [M12 source permissions, identity/quality/split audit and dataset commands](cv_soccer_reid_m12_dataset.md) · [M13 models, hashes, ablations, protocols, shadow review and startup/reproduction commands](cv_soccer_reid_m13_training.md) · [portable results](evidence/cv_m13_results.json) · [changed-connection review](evidence/cv_m13_changed_connections.json). Offline code:`ml/reid13`; heavy artifacts remain ignored. **PLANNED:** registry-certified physical identities, more independent games/validation, prospective broadcast GT and validation-only calibration. **NOT INTEGRATED:**Soccer-ReIDv2. Stopped after M12–M13; no ball,tactics,camera retraining,commentary,face recognition,jersey OCR or unrelated features. Earlier sections below retain historical verification.


## CV Milestone 11 — temporal multi-cue experiment complete; M9 remains active (2026-11-02)

**M11 DOES NOT BEAT M10.** IMPLEMENTED / LOCALLY VERIFIED / EXPERIMENTAL. Trained a pretrained DINO ViT-S/16 candidate on tracklets, a quality-aware temporal Transformer and an interpretable multi-cue logistic reassociation model. No M11 model is activated; production remains M8 camera/M9 player world. Frozen M10 datasets/checkpoints/results and deterministic production code remain unchanged.

|Same-team retrieval on identical 8–12-frame tracklets|Rank-1|mAP|
|---|---|---|
|M9 generic OSNet|58.14%|70.14%|
|M10 Soccer-OSNet|86.05%|91.03%|
|M11 pretrained ViT|58.14%|69.41%|
|M11 soccer-fine-tuned ViT|60.47%|74.50%|
|M11 temporal|58.14%|73.26%|
|M11 temporal + geometry proxy|58.14%|73.26%|
|M11 temporal + learned scorer|58.14%|72.95%|

Original M10 weighted 10–30-frame tracklet mAP93.69% remains unchanged;91.03% above uses the new matched observations. Fine-tuning improves its ViT baseline, but temporal attention and learned scoring add no successful improvement. No TEST-driven retraining or threshold tuning followed the result.

**Data and limits:** all10official MOT sequences audited. The66eligible raw train sequence IDs correspond to51unique registered players, already covered by M10 anchors. No additional disjoint supervision verified without weakening match/player/team isolation. Retained5,361train crops/51identities and294training tracklets; validation3,612/32, TEST4,867/44. Retrieval43paired identities. Actual camera uncertainty and visibility are missing in training; explicit missingness is preserved. Supplied pitch calibration is a proxy, not independent geometry truth. Substantial identity-count expansion was not achieved.

**Real-video shadow accepted / ambiguous:** test_match M9=1/1, M10=1/3, temporal=1/1, temporal+scorer=0/2; team_goal1/4,2/2,1/2,1/1; Southampton6/1,8/0,2/2,1/0. Totals8→11→4→2accepted. Zero measured duplicate/impossible accepted metric links; independent incorrect-reconnect accuracy remains unavailable. Learned evidence cannot override physical/epoch/team constraints, and global assignment stays deterministic. Identity/team/position uncertainty remains explicit in the unchanged app.

**Verified:**666backend tests run/665passed/one expected skip, including24M11tests;86frontend tests and TypeScript/ build passed. Nine CV Chrome suites passed; Azure initially hit a first-video readiness timeout, then the unchanged isolated retry passed all10clips (36.4s). Live health/ready/catalog200, ready13usable; all3CV metadata m8/m9. Azure 118575view200, range206, grounded Local Ask 200/6evidence rows. Frozen-baseline hashes pass. Model-selection wall86.14s on MPS, plus84.40s total prefix inference across splits (separate phases); peak memory unmeasured.

No settings change required. Continue using http://127.0.0.1:5173 with M9. [Full M11 architecture, checkpoints/hashes, commands, failures and integration decision](cv_temporal_soccer_reid_m11.md) · [portable results](evidence/cv_m11_results.json). Research code is offline-only in `ml/reid11`; heavy artifacts remain ignored under `outputs/ml/soccer_reid_m11`. More legitimate identities, fresh broadcast labels and missing-cue supervision are future work, not completed. **Stopped after M11.** No ball perception, camera retraining, analytics, commentary, face recognition or jersey OCR changes. Earlier milestone sections below retain historical verification and baseline context.


## CV Milestone 10 — Soccer-ReID research complete; M9 remains active (2026-11-02)

**SOCCER-ReID v1 BEATS GENERIC OSNET BUT INTEGRATION IS NOT YET JUSTIFIED.** Dedicated OSNet fine-tuning and independent recording-level retrieval evaluation are complete. No production model, M8 camera, M9 player snapshot, team/fusion logic, analytics or Azure configuration was changed by M10.

|Held-out same-team metric|Generic M9 OSNet|Soccer-ReID v1|
|---|---|---|
|Crop Rank-1|28.68%|37.98%|
|Crop mAP|33.71%|43.88%|
|Quality-weighted tracklet mAP|71.13%|93.69%|
|Pair false-nonmatch rate at unchanged cosine 0.82|63.31%|87.08%|

**Measured scope:** 5,361 training crops/51 identities; 3,612 validation crops/32 identities; 4,867 test crops/44 identities from two unseen matches. Fixed retrieval uses 129 queries/43 identities. Tracklet metrics use annotation-defined temporal windows, not independently recovered player identities. Selected moderate-augmentation epoch 6 before TEST. Actual training 174 seconds, validation 95 seconds; configuration-to-selection wall time about 5m20s on M4/MPS.

**Integration withheld:** the preregistered representation gate passes, but similarity calibration changes materially at the frozen application threshold. Shadow-only accepted reconnects rise 8→11 while a plausible existing link becomes ambiguous; qualitative broadcast references are insufficient to establish improved identity accuracy. One erroneous historical reference label is transparently amended in the M10 report. M9 remains the active frontend authority. No threshold tuning against TEST, no new model serving, no ball perception.

**Verified:** 642 backend tests run, 641 passed/one expected skip (including 34 M10 tests); 86 frontend tests; TypeScript/build. Nine CV browser suites passed; the Azure suite initially timed out and passed on its isolated retry across all 10 clips. The separate research explorer passed Chrome verification. Live health/ready/catalog returned 200; ready reports 13 usable recordings. Azure 118575 view and grounded Local Ask returned 200 (14 evidence rows); CV Ask remains 503. Hash checks preserve baseline snapshots, deterministic code, analytics, registry and generic checkpoint.

Use the existing application at http://127.0.0.1:5173 with M9; no setting change is required. Research retrieval comparison: http://127.0.0.1:5174/retrieval_explorer.html. To serve that local research artifact again:

```bash
python3 -m http.server 5174 --bind 127.0.0.1 --directory outputs/ml/soccer_reid_m10
```

[Full M10 report, reproduction commands and limitations](cv_soccer_reid_m10.md) · [portable measured results](evidence/cv_m10_results.json) · [reference amendment](evidence/cv_m10_reference_amendments.json). Frozen dataset metadata has a documented clipping-fraction rounding defect; frozen comparisons were not rewritten. Further calibration and independent references are future work. **Stopped after M10.** The following M9 section describes the retained production baseline and its historical verification.


## CV Milestone 9 — current player authority; M8 camera retained (2026-11-01)

**IMPLEMENTED / LOCALLY VERIFIED / EXPERIMENTAL.** Three `*_m9_ready` snapshots now supply the authoritative `player_world` layer. Persistent anonymous entities are separate from raw temporary tracks. OSNet body embeddings, video-learned kit populations, sticky five-way team/role beliefs, metric reachability and global one-to-one assignment support reconnects. The Player World Model Inspector exposes independent identity/team/position confidence, visibility history, team probabilities and candidate evidence. The original M8 association layer remains available for comparison.

|Source|M8 camera = M9|M8 placement = M9|Confirmed fragments → persistent hypotheses|Accepted reconnects|Unknown-team observations M8 → M9|
|---|---|---|---|---|---|
|test_match|269/541 (49.72%)|2,179/5,108 (42.66%)|99 → 98|1|1,383 → 1,107|
|team_goal|456/500 (91.20%)|4,861/5,515 (88.14%)|43 → 42|1|826 → 411|
|southampton|600/660 (90.91%)|7,419/8,725 (85.03%)|48 → 42|6|1,376 → 1,269|

All camera matrices, raw tracks/boxes, current footpoints/positions and existing canonical observations remain identical to M8. Raw temporary tracks are151/56/57;52/13/9short fragments remain unresolved. Their removal from the persistent-entity count is **not** a successful reconnect. No count is forced toward22. Fragmentation gains are modest on the first two clips. Independent identity/team accuracy is unavailable; stable-but-wrong team labels remain. Known labels include official/other roles; these are not extra soccer teams.

Weak crops do not erase established team belief. Sustained strong contradictions are required; accepted model-belief changes0/2/1 remain recorded. Established→unknown and true one-observation unknown flickers were already zero in M8 and stay zero. Current position is UNKNOWN when unseen or unsupported by the camera; last position is explicitly historical. Footprint evidence distinguishes off-camera from possible occlusion. Future-assisted offline associations and ambiguities are explicit. Optional OCR attempted86crops,with no accepted number evidence.

**REFERENCE-EVALUATED (qualitative development-set review):**26source-context cases plus7team/role examples,with apparent successes,misses and indeterminate cases retained. This is not independent identity ground truth. **Verified:**608backend tests run/607pass/one expected skip;86frontend tests;TypeScript/build;all three full snapshot evaluations;**10Chrome suites passed (1.9m)**. Health200/10analytics;ready 200/13usable;catalog13available. All10Azure clips retain play/seek/range206/grounded Local Ask 200. All3CV sources expose M9 controls and retain CV football Ask 503. Overlay samples23.94/25.13/29.87updates/sec,max1/1/0frame lag,no missing samples.

Refresh http://127.0.0.1:5173,select a CV source,and use **Player World Model Inspector · M9**. Keep local CV videos. No Azure setting change or upload is needed. Backend command from repository root:

```sh
AZURE_TOKEN_CREDENTIALS=AzureCliCredential MATCHMIND_PROVIDER=local \
 MATCHMIND_CACHE=/tmp/matchmind-azure-startup-cache \
 TACTIQAI_BACKEND_PYTHON=/tmp/tactiq-cv-m1/bin/python scripts/start_backend.sh
```

[M9 architecture,metrics,commands,tests and limitations](cv_player_world_model_m9.md) · [machine-readable results](evidence/cv_m9_results.json) · [reference review](evidence/cv_m9_reference.json). **PLANNED:**independent labels,better long-gap/small-crop identity and team reliability,broader fresh-video integration. Ball perception,new production CV analytics and face recognition are NOT IMPLEMENTED. Stopped after M9. Earlier M8 sections remain the camera baseline;earlier team/player counts are historical.


## CV Milestone8 — current camera authority (2026-11-01)

**IMPLEMENTED / LOCALLY VERIFIED / EXPERIMENTAL.** Registry now selects separate `test_match_m8_release`, `team_goal_m8_release`, `southampton_m8_release` snapshots. M7 baselines and original videos remain intact. No independently measured real-video metric accuracy is available.

|Source|Camera M7→M8|Current placement M7→M8|
|---|---|---|
|test_match|182/541(33.64%)→**269/541(49.72%)**|1,646/5,108(32.22%)→**2,179/5,108(42.66%)**|
|team_goal|455/500(91.00%)→**456/500(91.20%)**|4,856/5,515(88.05%)→**4,861/5,515(88.14%)**|
|southampton|509/660(77.12%)→**600/660(90.91%)**|6,114/8,725(70.07%)→**7,419/8,725(85.03%)**|

**Target≥50%test_match NOT reached.** Frame216 remains Unknown:circle+touchline without halfway is insufficient;unsupported motion is not bridged. Longest test Unknown305→156frames(6.507s). New current circle certificates52test/84Southampton;no new real penalty relocalization accepted. Zero M7 accepted frames lost;all prior accepted transforms and team/identity evidence unchanged. More observed pairs add jump flags;coverage is not measured accuracy or improved smoothing.

Measured static-field image motion updates H via `H_next=H_previous inverse(M)`. Metric viewing-ray intersections produce incremental/accumulated framing shifts with local perspective scale,separate zoom/rotation,uncertainty and footprint history. Current circle/halfway/named geometry can independently relocalize and reset motion lineage;ambiguous candidates remain rejected. Current player coordinates always come from current footpoints through accepted H. Debug UI exposes conic,candidates,motion/metric trajectory,regions and provenance. This is viewing movement,not physical3Dcamera XYZ.

**Verification:**559backend tests run/558pass/one expected skip;82frontend tests;TypeScript/build;all3full saved-data evaluations;**9Chrome suites passed/1.5m**. Real Azure health 200/10analytics;ready 200/13usable;catalog13available. All10Azure clips play/seek/range206/grounded Local Ask 200;all3CV clips play/step/debug/range206 and CV football Ask 503. Overlay rates23.85/24.66/29.83sec⁻¹ respectively,max1frame lag,no missing samples. Southampton dark-kit team warning retained;82crops plus selected pixel/LAB/HSV/vote/prototype evidence preserved for a separate future milestone.

Refresh http://127.0.0.1:5173 and select a CV recording. Keep local CV videos. No Azure upload or configuration change is needed. Start backend from repository root with:

```sh
AZURE_TOKEN_CREDENTIALS=AzureCliCredential MATCHMIND_PROVIDER=local \
 MATCHMIND_CACHE=/tmp/matchmind-azure-startup-cache \
 TACTIQAI_BACKEND_PYTHON=/tmp/tactiq-cv-m1/bin/python scripts/start_backend.sh
```

The temporary runtime was restored after OS-cleared/cloud-offloaded dependencies stalled imports;no models downloaded. Full commands,all3state/run/uncertainty/jump/runtime tables,center151–455evidence,limitations and proof:[M8report](cv_world_model_m8.md). **PLANNED:**independent metric labels,remaining ambiguous gaps and separate team work. Ball/new ReID are NOT IMPLEMENTED. Earlier dated sections are historical and their “current” labels describe that earlier verification only.


## Southampton — new current CV source (2026-10-27)

**LOCALLY VERIFIED / EXPERIMENTAL.** Fresh processing of `data/raw/southampton.mp4`:660frames,29.97FPS,1280×720,22.022s. Current M7 camera coverage **509/660(77.12%)**;current placement **6,114/8,725(70.07%)**.57 frames recovered relative to M6;zero accepted M6frames lost. Longest support9.843s;longest Unknown gap2.302s. Matched jump flags85→126:coverage does not establish accuracy.

**Known limitation:** dark-kit team separation is unreliable;the page visibly warns that A/B labels may mix teams. This is not verified team accuracy. Person/camera evidence remains separate. CV football Ask stays 503.

Select **southampton · CV Experimental** at http://127.0.0.1:5173. Playback/seeking/stepping/person and camera/team debug verified;actual Chrome overlay updates **29.91/sec**,no missing samples and at most one-frame lag in the2.5s sample.79frontend tests,TypeScript/build and **all eight Chrome suites passed(1.4m)**;backend528passed/one expected skip. All ten Azure clips and both earlier CV sources remain working. Health200;ready 200/**13 usable sources**;video 206;existing grounded Local Ask 200.

The fresh-video runner now completes M7 by default. Registry:`outputs/world_model/southampton/current/`. Keep the original local MP4;no Azure changes or uploads. Full fresh processing took806.528s;web playback serves precomputed data. [Full results,commands,team limitation and proof](cv_southampton.md). Earlier sections below retain their original verified counts.

## Playback smoothness follow-up — current frontend (2026-10-27)

**IMPLEMENTED / LOCALLY VERIFIED.** CV overlays now follow decoded video frames rather than low-frequency timeupdate events. Buffered look-ahead and a memoized camera timeline keep existing observations synchronized. Chrome measured **23.94 updates/sec test_match** and **24.76 team_goal**, with no missing overlays in the2.5s samples and maximum observed lag one frame. Model coordinates, M7 coverage and Azure artifacts are unchanged.

**79 frontend tests,TypeScript/build and all six affected CV browser suites passed (29.2s).** Exact seeking, stepping, camera/team/player inspection and recording isolation passed. Refresh http://127.0.0.1:5173;no reprocessing/configuration change is required. [Measured proof and implementation](cv_playback_smoothness.md). Earlier M7 camera verification below remains the geometry authority.

## CV Milestone 7 — current authority: persistent field-camera localization (2026-10-27)

**IMPLEMENTED / LOCALLY VERIFIED / EXPERIMENTAL.** Synthetic geometry is REFERENCE-EVALUATED; independent real-video metric accuracy remains UNAVAILABLE. **The 50% test_match camera target was not reached.**

| Metric | test_match M6 → M7 | team_goal M6 → M7 |
|---|---:|---:|
| Camera coverage | 116/541 (21.44%) → **182/541 (33.64%)** | 417/500 (83.40%) → **455/500 (91.00%)** |
| Current player placement | 1,017/5,108 (19.91%) → **1,646/5,108 (32.22%)** | 4,522/5,515 (81.99%) → **4,856/5,515 (88.05%)** |
| Newly recovered / previously accepted lost | **66 / 0** | **38 / 0** |
| Longest supported run | 37 frames / 1.543s → **110 frames / 4.588s** | 117 frames / 4.68s → **140 frames / 5.60s** |
| Longest Unknown run | 349 frames / 14.556s → **305 frames / 12.721s** | 38 frames / 1.52s → **38 frames / 1.52s** |
| Matched-pair large-jump flags | 22 → **26** (650 pairs) | 294 → **217** (4,224 pairs) |
| Matched-pair displacement P90 | 0.502 → **0.546m** | 0.796 → **0.726m** |

- Fixed-world field tracks, masked original/contrast image routes, measured rolling camera state, top-line/intersection/circle constraints, local robust temporal-window anchor optimization, bounded uncertainty and conservative forward/backward reconstruction are implemented. No homography/player-coordinate interpolation. Full-epoch bundle adjustment is NOT IMPLEMENTED.
- Real bidirectional recoveries26/9; relocalizations11/69; compatible absolute drift corrections3/2; zero cuts and one epoch in both actual clips. Per-frame field features, world coordinates/trajectories, held-out errors, hull/lifetime/survival, pan/scale history and origin/uncertainty are recorded. Derived intersections are correlated line evidence.
- Long test_match gap shrinks110–458→151–455. At151, contrast world consensus0.715566 falls below0.8 and adjacent field motion fails. Backward original tracking stops at455 with five anchors and rejected motion. The two paths do not meet. Residual gates were not loosened. No source-specific frame thresholds.
- test_match matched displacement P90 worsens0.502→0.546m and flags22→26; team_goal P90 improves0.796→0.726m and flags294→217. Camera motion-compensated tails also worsen. Coverage is not independent accuracy.
- Team/detection/identity/visibility data is frozen from M6. No M6 accepted frame lost; current Unknown positions3,462/659. goal350 remains Unknown; the frame near0.058s remains supported with explicit future origin2.
- Manual before/after inspection:67 sampled frames including recovered runs, top line/box/goal/circle context, pan/zoom and Unknown transitions. Plausible sampled alignment; no independent metric truth.
- **529 backend run:528 passed/one expected skip;74 frontend tests, TypeScript/ build passed;all six full Chrome suites passed (1.4m).** Both affected CV suites also passed after the final future-anchor display fix (two passed/7.4s). All ten live Azure clips and both CV recordings work. Health200;ready 200/12;catalog available;118575 view200/481events, ranges206, grounded Local Ask 200/14evidence;CV Ask 503.
- Final offline cached replay83.657s/109.715s includes both routes; neural inference excluded.4,660,183,542 redundant generated pilot bytes removed. Originals/models/M4/M5/M6/final M7 and pilot reports retained. Existing Azure objects, analytics, possession/transfers/GSR, grounding and MATCHMIND names unchanged.
- Final registry:`outputs/world_model/{test_match,team_goal}_m7_current/`. Proof:`outputs/world_model/m7_verification/<video>/release/`;before Unknown reports, exact long-gap routes, proxy comparisons, images, HTTP proof and browser screenshots/logs alongside.

Refresh http://127.0.0.1:5173;select either CV Experimental recording;enable Camera motion debug and Team classification debug. Keep both original local CV videos. Backend:

```sh
AZURE_TOKEN_CREDENTIALS=AzureCliCredential \
MATCHMIND_PROVIDER=local MATCHMIND_CACHE=/tmp/matchmind-azure-startup-cache \
TACTIQAI_BACKEND_PYTHON=/tmp/tactiq-cv-m1/bin/python scripts/start_backend.sh
```

Frontend Node22:`cd frontend && npm run dev`. Reproduction/test commands, all exact metrics and architecture limitations: [M7 report](cv_world_model_m7.md).

**PLANNED:** independent geometry evaluation, reliable correspondence/relocalization through the remaining gap and lower hypothesis-switch jitter. **NOT IMPLEMENTED:** ball tracking, new CV football inference, full-epoch bundle adjustment, ReID or independently verified global metric accuracy. Stopped after camera coverage. Older milestone sections below are historical.

## Historical CV Milestone 6 baseline: measured temporal camera and persistent team belief (2026-10-26)

**IMPLEMENTED / LOCALLY VERIFIED / EXPERIMENTAL.** Synthetic known geometry is REFERENCE-EVALUATED; independent real-video metric accuracy remains UNAVAILABLE. Coverage decreased under stricter acceptance; that is not proof every rejection is necessary.

| Metric | test_match M5 → M6 | team_goal M5 → M6 |
|---|---|---|
| Camera |137/541(25.32%) →116/541(**21.44%**)|475/500(95.0%) →417/500(**83.40%**)|
| Player placement |1,208/5,108(23.65%) →1,017/5,108(**19.91%**)|5,116/5,515(92.77%) →4,522/5,515(**81.99%**)|
| Matched-pair large-jump flags |24 →22(650pairs)|611 →284(4,140pairs)|
| Team A/B/unknown |2,372/1,652/1,084 →2,106/1,619/1,383|2,793/2,320/402 →2,647/2,042/826|
| Persistent-team switches |1 →0|3 →3|

- **Diagnosed first:** every transition, camera states/motion/landmarks/line/intersection/region changes, player decomposition, team and confidence changes retained. Persistent entity team flickers were already0in both; current kit flickers remained separate. Track-display unknown flickers test_match15→0; team_goal0→0.
- **Camera:** mature static-field LK/RANSAC with named-line and top-touchline validation, bounded current-semantic correction, measured texture-anchor recovery, explicit independent-anchor observability, epochs/cuts/zoom guards. Existing residual/flow gates unchanged. Partial/propagated inputs cannot become independent anchors. Typed canonical temporal/partial/bidirectional provenance stays excluded from direct-only analytics.
- **Offline gaps:** entire block≤2frames/0.10s; both measured directions and≤1mP90agreement required internally. Real BIDIRECTIONAL acceptances/disagreement rejections0/0in both; successful/disagreeing cases tested synthetically. team_goal frames0/1recover through measured backward boundary evidence; no real internal two-sided success is claimed.
- **Required cases:**0.058s samplesframe1/0.040s; now TEMPORAL_PREDICTED with futureanchor2/0.080s,227matches/159training inliers, P901.3996working px and tracked top touchline; five current observations project. Frame349's17.913m compensated raw jump is flagged; frame350is UNKNOWN/INSUFFICIENT_INDEPENDENT_GEOMETRY. Its wrong circle is suppressed, not proved repaired.
- **Exact M6 states:** test_matchD1/R10/TEMP_CORRECTED7/PARTIAL98/UNKNOWN425; team_goalD1/R69/TEMP_PREDICTED2/TEMP_CORRECTED223/PARTIAL122/UNKNOWN83. No detected cuts; one epoch each. Longest supported37frames/1.543s and117frames/4.68s; unknown349frames/14.556s and38frames/1.52s. These longer gaps remain limitations.
- **Teams:** independent high-quality kit samples, explicit current vs historical belief, candidate streak and auditable switches. Current weak crops retain established belief; identity confidence, team evidence, visibility and position remain separate. Temporal-memory visible use1,177/1,545. Unknown counts rise under conservative acquisition. Original team_goal136switch shows a likely blue→red tracker identity error;359/380are supported current-kit corrections with ambiguous identity. All three remain auditable, shifting to148/366/438.
- **UI:** visible D/R/T/P/B/H/?/unknown legend, source-motion inliers/rejections and top line, derived intersections, previous/predicted/current regions, future-anchor and fresh-anchor evidence, readable position decomposition and persistent/current team evidence. Both CVreviews work; original images/identities/detections stay frozen. Original M4/M5snapshots remain immutable.
- **Verification:** **506backend run/505pass/one expected optional local-video skip;71frontend pass;TypeScript/build pass. Final full Chrome5passed/45.1s**, including all-ten Azure34.9s, both CVreviews and new debug/legend/team controls. Final explanatory panel rechecked:1passed/5.1s. No page/media errors. Constructor-guard test confirms no neural inference during precomputed startup/requests.
- **Live:** health 200/ten analytics;ready**200/12usable**;all ten Azure recordings plus two CV-only sources available. Ranges206;118575view200/481events;grounded Local Ask 200/statusok/14evidence entries. Both CVfootball Ask requests503. No Azure artifacts/infrastructure, SoccerTrack analytics, possession, GSR, timestamps/lead-in, grounding or MATCHMIND name changes.
- **Performance/storage:** cached M6replay20.267s(test_match)/25.898s(team_goal); neural inference excluded. Camera measurement+filter14.641/19.579s. Team accumulator calls0.0091/0.0107s; full team/projection loops0.295/0.234s. No real-time claim. Removed2,311,311,885redundant generated bytes, retained source/M4/M5/current snapshots and pilot diagnostics. No new models or videos downloaded/duplicated.

Current registry: `outputs/world_model/test_match_m6_current/` and `outputs/world_model/team_goal_m6_current/`. [Full M6 report, matched statistics, audits, files and commands](cv_world_model_m6.md) · [0.058s before/after](../outputs/world_model/m6_verification/team_goal/images/frame_001_comparison.jpg) · [frame350](../outputs/world_model/m6_verification/team_goal/images/frame_350_comparison.jpg) · [verified UI](../outputs/world_model/m6_verification/browser/team_goal-m6.png). Proof:`outputs/world_model/m6_verification/`, authoritative per-video`final/comparison.json`.

Backend from root, existing Azure `.env` retained:

```sh
MATCHMIND_PROVIDER=local MATCHMIND_CACHE=/tmp/matchmind-azure-startup-cache \
TACTIQAI_BACKEND_PYTHON=/tmp/tactiq-cv-m1/bin/python scripts/start_backend.sh
```

Frontend Node22:`cd frontend && npm run dev`;refresh **http://127.0.0.1:5173**, choose either CVExperimental source and enable **Camera motion debug**/**Team classification debug**. No Azure settings change. Keep both original local CVvideos.

**PLANNED:** independent camera/foot/identity reference evaluation and less brittle supported relocalization. **NOT IMPLEMENTED:** global ambiguity resolution, verified physical identity/accuracy, ball tracking or new CVfootball inference. Stopped after M6; historical sections below retain their original results.

## Historical M5 source — team_goal, fresh CV run (2026-10-25)

**LOCALLY VERIFIED execution / EXPERIMENTAL geometry.** New20s/500-frame/25FPS/640×360 source processed with unchanged M4/M5 models and gates. **5,515 person observations**, mean11.03/frame;56 temporary tracks/40 anonymous hypotheses. Model accepted camera geometry on **475/500 frames (95.0%)**, and projected **5,116/5,515 observations (92.77%)**:3,588 direct-calibrated +1,528 partial;278 no-camera/121 outside-region. Camera states279 DIRECT/41 RELOCALIZED/155 PARTIAL/0 TEMPORAL/25 UNKNOWN. Longest accepted run142frames/5.68s; unknown gap6frames/0.24s. Processing473.180s, including fresh detector/segmentation/absolute fits.

**Coverage is not accuracy.** Manual samples expose offsets and extrapolation errors; frame350's sparse visible circle arc admits an incorrect whole-circle reconstruction despite passing existing residual gates. Independent metric accuracy remains unavailable. No retuning or borrowed test_match geometry. All500 typed world/canonical frames validated; all5,515 observations accounted for; unknown/off-camera current positions null;11,635 nonmetric entity rows preserved in final camera replay.

Frontend **team_goal · CV Experimental** is available at http://127.0.0.1:5173 after refresh. Real Chrome passed playback/seek/timeline/overlays/person-kit inspection/stepping and isolation from test_match (1passed/3.9s). Backend470run/469pass/one expected skip; production build passes. Ready200/**12 usable recordings**; catalog ten Azure +two local CV sources; existing118575 view, range and grounded Local Ask remain working. This source is local CV-only; football Ask remains unavailable. Keep original team_goal.mp4. No Azure changes, model downloads or duplicate MP4s.

[Full source report and commands](cv_team_goal.md) · [source/geometry contact sheet](../outputs/world_model/team_goal/verification/contact_sheet.jpg) · [verified frontend](../outputs/world_model/team_goal/verification/team-goal-review.png). Original test_match M5 metrics below are a separate video evaluation and remain unchanged.

## Historical CV Milestone 5 — camera baseline: persistent camera and player placement (2026-10-25)

**IMPLEMENTED / LOCALLY VERIFIED / EXPERIMENTAL. ≥30% target NOT REACHED.** Independent real-video metric camera accuracy remains **UNAVAILABLE**; known-geometry regression behavior is **REFERENCE-EVALUATED**.

- **Same immutable source and M4 baseline:** 541 frames / 5,108 person observations. M4 frames SHA remains `29b16164047b2bd63e37685ebe6ae17e0e97932d2865bc69df41e3a601b27ac9`. All 508 M4 unknown frames diagnosed before algorithms: 205 insufficient semantics, 224 residual, 53 region, 8 hypothesis disagreement, 10 temporal failure, 6 low inliers, 1 low features, 1 unsupported scale. No eligible full-pose attempt silently skipped.
- **Architecture:** fixed configured 105×68m geometry, typed last-direct/last-accepted camera memory, static-field LK IDs and held-out low-parameter/projective motion, bounded robust current line/conic correction, reobserved accepted texture anchors, explicit candidates/uncertainty/epochs. Fresh partial constraints can continue beyond 0.25 seconds since DIRECT; weak semantic dropout remains bounded. No stale transform becomes current; cuts reset continuity. Semantic residual gates remain mean≤10/P90≤20 source pixels per supported category. Support/error budgets are heuristic, not absolute accuracy.
- **Camera before → after:** **33/541 (6.10%) → 137/541 (25.32%)**. Exclusive M5 states: DIRECT **2**, RELOCALIZED **17**, PARTIAL_CONSTRAINED **114**, TEMPORAL_TRACKED **4**, UNKNOWN **404**. Nineteen independent-anchor frames; two old direct fits fail the added current-landmark check. Longest supported run **55 frames / 2.294 s** (459–513); unknown run **321 → 304 frames / 12.679 s** (155–458). Maximum accepted age since direct: **1.835 s**.
- **Player placement before → after:** **262/5,108 (5.13%) → 1,208/5,108 (23.65%)**. M5 provenance: 14 DIRECT + 140 RELOCALIZED + 1,019 PARTIAL + 35 TEMPORAL. No-camera 3,609; outside-region 291. Denominator unchanged, including unresolved people. Reaching 30% would need **325 more supported projections**. No fabricated coordinates or counting rejected feet.
- **Specific failures:** real center-circle frame216 remains UNKNOWN: circle + top sideline at most seven constraints, no recent anchored prior, no reobserved accepted texture anchor; local image motion alone cannot resolve the world pose. Seven visible people retain null current pitch. Synthetic circle+sideline/halfway+valid-motion-prior tests pass. The real penalty-end run459–513 and inspected overlays improve. All 18 M4 loss transitions are reported; 15 loss frames now supported, original isolated gaps76/78 fixed, 130 remains unknown in a longer gap; one isolated M5 gap94 remains.
- **Diagnostics:** supported line/circle P90 residual medians16.079/14.756 source px; region IoU median0.983; same-entity displacement median0.162m/P90 0.507m, with **24 large-change screening flags**, not verified teleports. Largest4.84m step mainly reflects a76.4px image-foot change, not a large camera step. Eighteen paired images inspected; residual offsets remain. No independent real metric ground truth.
- **M4 preservation:** 24,935 nonmetric entity rows plus unresolved identity/team/image state, roster and decisions compare unchanged. Bottom-center foot projection carries camera state/source/support/epoch/direct age/current semantics. Historical position stays separate; off-camera current position remains null. Partial/temporal canonical observations are propagated and excluded from the existing direct-only analytics bridge. No ReID, ball, soccer analytics, possession, GSR, Ask grounding, timestamps, event lead-in, Azure artifacts/infrastructure or MATCHMIND variable changes.
- **Review UI:** 541-frame hover/click camera timeline, current state/reason/landmarks/epoch/support/direct age, optional cyan canonical backprojection, separate solid/outlined/dashed current provenance and historical ghosts, readable person camera/foot evidence. Diagnostic clicks land inside the selected frame to avoid media-clock rounding. Existing event lead-in remains unchanged.
- **Verified tests:** **470 backend run / 469 pass / one expected optional local-video skip; 59 frontend pass; TypeScript/production build pass.** Full four-suite Chrome pass (reported1.3min): all-ten Azure, camera placement, CV review, player memory. Final readable provenance panel rechecked with all three CV suites: **3 passed / 7.6s**. No page/media errors.
- **Live Azure regression:** health 200/ten analytics recordings; ready**200/11 usable**; discovery ten Azure-ready plus local CV-only test_match; 118575 view200; video 206/16bytes; grounded **Local Ask 200/statusok/14 evidence entries**; CV football Ask 503. No Microsoft Foundry request is claimed. No cloud writes or downloads.
- **Runtime/storage:** cached-semantics replay **11.774s**, field motion3.977s, camera/anchor filtering4.014s; model inference excluded. No end-to-end real-time claim. Removed177,742,615 redundant generated bytes after preserving diagnostics. Original video, M1–M4 evidence and final M5 retained; no new model/library/MP4.

Current registry: `configs/serving/cv.json` → `outputs/world_model/test_match_m5/`. [Detailed M5 report: 32 answers, files, commands and limitations](cv_world_model_m5.md) · [before/after contact sheet](../outputs/world_model/m5_verification/before_after_contact.jpg) · [verified camera website](../outputs/world_model/m5_verification/camera-placement-m5.png). Evidence: `outputs/world_model/m5_verification/`.

Start backend from repository root, retaining existing Azure `.env`:

```sh
MATCHMIND_PROVIDER=local MATCHMIND_CACHE=/tmp/matchmind-azure-startup-cache \
TACTIQAI_BACKEND_PYTHON=/tmp/tactiq-cv-m1/bin/python scripts/start_backend.sh
```

Frontend: Node22, `cd frontend && npm run dev`; open **http://127.0.0.1:5173**, refresh, choose **test_match · CV Experimental**, enable **Projected pitch geometry** and inspect the timeline/person. No Azure configuration change needed. Keep local `test_match.mp4`; SoccerTrack clips stream Azure. Preserve or recreate the temporary Python runtime.

**PLANNED:** independent camera/landmark/foot labels and supported midfield relocalization; stronger uncertainty and foot-jitter validation. **NOT IMPLEMENTED:** reliable full-clip camera localization, global symmetry solving, independently calibrated metric accuracy, learned ReID, ball tracking or CV football analytics. Stop after M5.

## Historical CV Milestone 4 — player baseline: persistent player/team memory (2026-10-25)

**IMPLEMENTED / LOCALLY VERIFIED / EXPERIMENTAL.** Significant offline player/team upgrade over the unchanged M3 camera. Targeted crop inspection is **REFERENCE-EVALUATED**; independent full-video team, role and identity accuracy remain unavailable.

- **Diagnosis first:** old torso hue filtering removed 77–99% of several actual yellow/green kit crops, leaving weak/background evidence and sometimes labeling them Team A. Gray official-like people were also forced into outfield clusters. Baseline: 26 persistent team changes, 226 tracks, 135 spans shorter than 0.5 s. Before contact sheet/measurements are retained.
- **Team method:** central upper torso, locally learned field-color contrast, dominant LAB chroma, robust color/histogram evidence and explicit quality. Two anonymous populations learned from 50 multi-frame track profiles; no hard-coded red/yellow teams or sides. Temporal weighted votes, recent/historical features, unknown current observations and switching hysteresis retain learned teams through uncertainty. Every team change records evidence. No new model/library/download.
- **Measured before → after:** 5,108 observations / 9.442 per frame unchanged; temporary tracks **226 → 151**; mean span **1.046 → 1.545 s**; short spans **135 → 77**; persistent hypotheses **104 → 84**; mean observed lifetime **1.493 → 2.008 s**; team switches **26 → 1**; same-entity recoveries **71 → 110**; off-camera transitions **92 → 72**; ambiguous track-frames **1,524 → 1,263**. Zero final accepted cross-track reassociations; real long-return identity remains unresolved.
- **Targeted scene:** ten unique crops at frame 100 (six red/four yellow-green), excluding one nested duplicate: visual reference agreement **8/10 → 10/10**. Labels do not train the model; this post-hoc frame is not independently held out. Nine assigned entities plus two unresolved tracks include the sixth red player's known team/unknown identity and a nested duplicate. Unknowns rise conservatively: combined A/B/unknown visible assignments **2,372 / 1,652 / 1,084**. These are not verified player counts or full-video accuracy.
- **Detection audit:** two full real detector runs reproduced identical boxes/scores. NMS 0.3/0.5/0.65 yielded 5,066/5,108/5,201 observations. Five sampled extra 0.65 proposals were duplicates; retained confidence 0.4/NMS 0.5. Added soft local perspective/size support and actual overlap, nested-candidate, edge, aspect and size-jump diagnostics; no universal height limit or deletion for being tall. Merged-player accuracy is not established.
- **Memory/association:** typed first/last image state, team/kit and appearance profiles, track history, historical metric evidence and roster. Visible/temporarily-occluded/off-camera/lost states remain distinct. Measured velocity predicts association only. Global one-to-one assignment retains ambiguity; short image-only returns need trajectory, kit/appearance, bbox, epoch and margin evidence. Long returns still require direct metric support. No stale current coordinates, names or forced 11-player rosters.
- **Center-circle diagnosis:** frame 216 has Circle central + Side line top, insufficient evidence to attempt absolute fitting. Five visible assigned entities plus two unresolved tracks remain on video; all metric coordinates are unknown. Every visible person has an explicit projection reason: **4,801 no camera geometry / 262 projected / 45 outside calibrated region**. All 541 world/canonical frames audited; camera states exactly match M3: **21 direct + 12 tracked = 6.10% coverage**.
- **React:** World Model panel, team/visibility/track counts, persistent-entity inspection, current versus historical position/source, kit crop/colors/distances, temporal team evidence, change history and projection/size diagnostics. Decoded-video torso crops clear during seeks. Direct/tracked/historical/unknown visuals remain separate; known-team unresolved actors retain team color with an identity question mark.
- **Final regressions:** **433 backend tests: 432 passed, one expected optional local-video skip. 53 frontend tests passed; TypeScript/production build passed. Actual Chrome: 3 passed in 42.6 s** (all-ten Azure 37.8 s, CV camera 2.6 s, player/team review 1.4 s), no page/media errors. All ten still select/play/seek, load tactical views, preserve event lead-in and support grounded Local Ask.
- **Live API:** health 200 / ten analytics recordings; readiness 200 / **11 usable recordings**; discovery ten Azure-ready plus CV-only test_match; 118575 view 200, byte range 206, Local Ask 200/status ok/14 evidence entries. CV football Ask remains rejected. No analytics/GSR/possession/grounding changes, Azure writes/uploads, renamed MATCHMIND variables or extra source-video downloads.
- **Performance/storage:** repeated detector audit 35.631 s; cached player upgrade 9.462 s (57.17 FPS), excluding prior detector/camera inference. No end-to-end real-time claim. Removed 292,443,435 bytes of redundant generated files while retaining diagnostics; original test video, final M4 and M1/M2/M3 evidence preserved.

Current registry: `configs/serving/cv.json` → `outputs/world_model/test_match_m4_verified/`. Evidence: `outputs/world_model/m4_verification/`. [Full M4 report, files, commands, frame examples and explicit arbitrary-frame belief answer](cv_world_model_m4.md) · [verified website screenshot](../outputs/world_model/m4_verification/player-world-m4.png).

Start backend from the repository root (existing Azure `.env` unchanged):

```sh
MATCHMIND_PROVIDER=local MATCHMIND_CACHE=/tmp/matchmind-azure-startup-cache \
TACTIQAI_BACKEND_PYTHON=/tmp/tactiq-cv-m1/bin/python scripts/start_backend.sh
```

Start frontend with Node 22: `cd frontend && npm run dev`; open **http://127.0.0.1:5173**, refresh and select **test_match · CV Experimental**. No Azure configuration change required. Keep the original `data/raw/test_match.mp4` for local CV review; SoccerTrack videos stream Azure. The temporary Python runtime must remain intact or be recreated.

**PLANNED:** further independently evaluated camera calibration; metric coverage remains the dominant bottleneck. **NOT IMPLEMENTED:** automatic official/goalkeeper recognition, learned ReID, verified long-return identity, ball tracking, OCR, names or new CV football analytics. At M4 completion, work stopped before M5; this section is historical.

## Historical CV Milestone 3 — camera baseline: diagnosis and conservative tracking (2026-10-24)

**IMPLEMENTED / LOCALLY VERIFIED / EXPERIMENTAL.** Added measurable failure diagnosis, held-out projective motion checks, explicit camera transitions and React camera debugging. This is not continuous reliable full-video localization. Current camera coverage is **6.10%**, lower than Milestone 2's 11.09%; stricter rejection does not independently establish better accuracy.

- **Diagnosis first:** accounted for all 541 baseline frames before changing camera logic: 205 insufficient semantic classes, 244 failing pose residual gates, 62 invalid visible regions, nine disagreeing pose hypotheses, 21 direct fits. Solver attempted 336 frames. Preserved the original Milestone 2 snapshots. Per-frame JSONL, counts/percentages, gaps and hover timelines are in `outputs/world_model/m3_verification/before/` and `after/`.
- **Camera estimator:** forward/backward LK, RANSAC projective motion, disjoint held-out features, spatial support and finite/nonfolding geometry. Existing affine/pitch residual gates and **0.25 s expiry remain unchanged**. Local scale outside 0.98–1.02 is unsupported for tracking; fresh absolute fits may reacquire. Pan evolves the transform over the fixed 105×68 m pitch. Cuts or epoch changes invalidate propagation.
- **Actual test_match:** **21 direct + 12 tracked = 33/541 frames (6.10%)**, 508 unlocalized. 19 relocalization transitions, 18 losses, 19 availability acquisitions, one initial acquisition, five tracking entries, 20 direct-fit runs, zero detected cuts. Longest localized run seven frames / 0.29196 s; longest unknown run 321 frames / 13.38838 s. 262/5,108 localized person observations. Maximum tracking age 0.20854 s; held-out tracked P90 motion error 0.694–1.526 small-image pixels is dependent evidence, not metric accuracy.
- **World semantics:** all 541 world/canonical frames audited. No stale current coordinates on loss/off camera; historical positions remain history. Track history/last reliable camera epoch retained. No identity thresholds loosened: zero accepted cross-track reassociations, 1,524 ambiguous track-frames. No verified identity accuracy.
- **React:** actual `DIRECT` / `TRACKED` / `RELOCALIZED` / `UNKNOWN`, failure reason, absolute-fit reason, last absolute age, epoch, semantic classes, region bounds and motion checks. Source video and fixed pitch remain synchronized; direct/tracked/historical/unknown visuals and transition filters are inspectable. Original source remains local and is required for this review.
- **Reference evaluation:** fresh inference/fitting on three existing real 118575 Azure-derived panoramic frames (10/60/120 s); all rejected. Metric error, independent accuracy and temporal stability remain unavailable. No giant/full-half download or changes to SoccerTrack's piecewise transformer.
- **Final tests:** **418 backend tests ran: 417 passed, one expected absent optional local SoccerTrack MP4 skip**. **51 frontend tests passed**, TypeScript/production build passed. Fresh Chrome **2 passed in 36.8 s**: all ten Azure recordings **32.8 s**, CV review **2.7 s**, no page/media errors. All ten select/play/seek, load tactical views, navigate events with existing lead-in and support recording-scoped grounded Local Ask.
- **Live API:** `/health` 200 / ten analytics recordings; `/ready` 200 / **11 usable recordings**; `/recordings` ten Azure-ready plus `test_match` CV-only. 118575 view 200, 16-byte range 206, Local Ask 200/status ok/14 evidence entries. CV football Ask remains rejected (503). No new football analytics or LLM reasoning.
- **Performance:** cached camera/world replay 7.933 s (68.19 FPS), reusing M1 tracks and M2 semantic/pose evidence. Derived inference-plus-replay ~1.97 FPS uses historical inference timings; no new end-to-end/GPU benchmark. Models/videos/caches remain ignored. No Azure writes, blob overwrites or experimental uploads.

Current review: `configs/serving/cv.json` → `outputs/world_model/test_match_m3/`. Evidence: `outputs/world_model/m3_verification/`. [Full report, files, failure/success examples, commands and limitations](cv_world_model_m3.md). [Camera timeline](../outputs/world_model/m3_verification/after/timeline.html). Open **http://127.0.0.1:5173**, refresh and select **test_match · CV Experimental**.

Verified backend command (existing `.env` Azure settings retained):

```sh
MATCHMIND_PROVIDER=local MATCHMIND_CACHE=/tmp/matchmind-azure-startup-cache \
TACTIQAI_BACKEND_PYTHON=/tmp/tactiq-cv-m1/bin/python scripts/start_backend.sh
```

No Azure configuration change is needed. Keep the original `data/raw/test_match.mp4`; local SoccerTrack MP4s remain unnecessary for Azure playback. The temporary runtime must remain intact or be recreated. At Milestone 3 completion, Milestone 4 had not begun; the historical recommendation was independent camera calibration/model validation before extending tracking age or player reassociation. Earlier milestone sections below are historical.

## Historical CV Milestone 2 — verified experimental review (2026-10-24)

**IMPLEMENTED / LOCALLY VERIFIED / EXPERIMENTAL.** All ten Azure videos and the integrated React CV review are working. Camera localization has limited coverage; this is not production-ready calibration or identity accuracy.

- **Playback repair:** reproduced old API GET-range 503 despite ten advertised videos and successful HEAD. Fresh Azure reads and a fresh backend read the same blob/ETag. Replaced the old backend with an intact isolated runtime; added safe media exception diagnostics, runtime preflight/start script, Retry video and 1 MiB Azure initial/chunk reads. The suppressed internal old exception cannot be reconstructed; an expired-token/SDK diagnosis is not claimed.
- **Fresh final Chrome:** all ten Azure recordings select, load metadata, play/advance, seek to 20 s without media errors, load synchronized tactical views, navigate grouped events with lead-in, return 206 ranges and support recording-scoped grounded Local Ask. **34.9 s**. CV test **2.3 s**, including actual direct/propagated regions, localized markers, loss with null current positions, play/scrub/frame stepping, overlays, box selection and transition lead-in. Both tests passed in **38.4 s**; no page errors.
- **CV integration:** `test_match · CV Experimental` uses the actual original local MP4 and bounded, precomputed indexed frame requests. Discovery advertises independent capabilities. CV Ask/football analytics remain unavailable; structured SoccerTrack analytics are unchanged. No inference occurs in web requests.
- **Pitch/camera:** approved TVCalib DeepLabV3-ResNet101 semantic checkpoint (488,774,369 bytes), MIT implementation/selected camera geometry with notice, CPU inference. Anonymous classical baseline remains available. Perspective camera fitting uses semantic lines/curves, held-out residuals and perturbed-start agreement; near-dependent intersection fits are rejected. Hard cuts use conservative histogram/feature-collapse evidence.
- **Actual source:** 541 frames, 22.57 s, 1080×1080, 23.976 FPS. **21 direct-fit frames + 39 propagated frames = 60/541 (11.1%)** with a camera region; **481 frames remain unlocalized**. Propagation is capped at **0.25 s**, requires motion quality and fresh line agreement, remains explicitly propagated, never updates last reliable position and never authorizes reassociation. There are **145 direct + 246 propagated entity-position samples**, plus 98 localized unresolved-identity samples. No forced identity: 1,524 ambiguous track-frames, zero accepted cross-track reassociations; 104 provisional entities are not 104 distinct players.
- **Temporal behavior:** the fixed 105×68 m pitch is stationary; accepted regions move from the left to right side in the real clip. Camera availability has 15 acquisitions/14 losses. Cuts, missing landmarks, failed checks and expiry remove current positions. Historical ghosts are optional and labeled by last localization age. No real labeled zoom/cut accuracy or verified returning-player identity is claimed.
- **Reference-supported failure:** 118575 Azure frames at 10/60/120 s were decoded without restoring the MP4. All three automatic pose candidates were rejected; no metric error value is available. The existing nonlinear SoccerTrack transformer is unchanged. Independent localization/identity accuracy remains unavailable.
- **Measured offline performance:** semantic inference 140.11 ms/input frame; pose optimization 318.29 ms/input frame (336 eligible frames). Pose/cache run 266.23 s; temporal replay 6.44 s. Combined upgrade rate 1.98 FPS is derived from wall times and **reuses M1 person tracks**, not a fresh end-to-end detector benchmark.
- **Final verification:** 407 backend tests ran, 406 passed, one expected missing legacy source MP4 skip; 46 frontend tests passed; TypeScript/production build passed. Live health/readiness/discovery and grounded Local Ask passed. `/ready` has 11 usable recordings (10 analytics + one CV review).
- **Storage/cloud:** original test video preserved and required for local CV playback; SoccerTrack source MP4s remain absent and playback streams Azure. No extra full-resolution annotated video, experimental Azure upload, blob overwrite, infrastructure change or new LLM reasoning. Obsolete pilot snapshots freed 140,639,520 bytes; failure evidence and caches remain.

Current artifacts: `outputs/world_model/test_match_m2_temporal/`; verification JSON/screenshots: `outputs/world_model/m2_verification/`. Open **http://127.0.0.1:5173**, refresh discovery and select the CV recording. See [full Milestone 2 report and exact commands](cv_world_model_m2.md). At Milestone 2 completion, the next milestone had not begun. Earlier milestone results below are historical.


Status date: 2026-10-24

## Historical Milestone 1 — experimental CV world model, 2026-10-24

This section records the earlier Milestone 1 result; the Milestone 2 section above is the current authority. This milestone is **IMPLEMENTED / LOCALLY VERIFIED / EXPERIMENTAL**, not validated persistent football-player identity or metric localization.

The supplied `data/raw/test_match.mp4` is a 22.57-second, 1080×1080 broadcast crop (541 frames at 23.976 FPS), **not** a four-minute SoccerTrack clip. All frames were processed through a hash-verified Apache-2.0 OpenCV Zoo YOLOX-S model using OpenCV CPU inference on arm64. No Torch runtime, extra ReID weights, large dataset, video copy, Azure upload or new language-model call was used.

- Added typed detector/track/camera/entity/hypothesis/world state, explicit missing/off-camera persistence, Hungarian short tracking and global association, supplied-calibration providers, canonical observation conversion, debug visualization, local range-capable viewer and measured diagnostics.
- Reuses the existing SoccerTrack piecewise transformer and torso color extraction. Existing observation schemas gain optional CV fields/categories; existing SoccerTrack values, analytics, event semantics, Ask, artifact validation and playback code are unchanged.
- **Measured:** 5,108 person observations (mean 9.44/frame), 226 temporary tracks, mean span 1.046s, 169 gap segments. Team-color labels cover 84.69% of detections; this is not team accuracy. Officials/spectators are included among person candidates.
- **Conservative final state:** 104 provisional anonymous entity births (not distinct players), 1,524 ambiguous track-frames, 77 unconfirmed track-frames, zero cross-track identity acceptances without calibrated movement support. Missing entities stay in memory with no current position.
- **Observed failure and safeguard:** the frozen appearance-only baseline linked an on-field red player to an off-field orange-jacketed person at 20.94s. Before/after images and evidence are preserved. Default association now requires appearance plus calibrated movement feasibility; no detector threshold was retuned to improve numbers.
- **Unavailable:** matching calibration and reference labels for this video. All current metric positions, visible pitch region, localization error, independent detection/identity accuracy and ball state remain unknown. No successful real return-identity accuracy or four-minute SoccerTrack CV experiment is claimed.
- **Synthetic/compatibility verified:** calibrated foot-point projection, calibration loss/zoom, explicit camera-cut resets, strong/ambiguous returns, impossible movement, one-to-one assignment, append-only reconciliation, unknown-ball behavior through unchanged analytics and existing SoccerTrack adapter round-trip.
- **Performance measured on this run:** detector 107.90 ms/frame; tracking 2.31 ms/frame; world update 4.19 ms/frame; detector-only 9.27 FPS, total 7.51 FPS. This is a single local run under concurrent work, not a dedicated hardware benchmark.
- **Tests:** 381 backend tests ran, 380 passed and one optional absent local-source-video skip; 44 existing frontend tests passed; TypeScript/Vite build passed. Actual Chrome debug integration passed (1 test, 3.7s), including video play/seek, synchronized state, ambiguity and null metric positions. All 541 canonical records passed schema, unique-track, detection-accounting and no-stale-position checks.

Current local viewer: **http://127.0.0.1:18765/**. Outputs: `outputs/world_model/test_match_m1_conservative/` (`debug.html`, annotated video, canonical/world JSONL, transitions, association/reconciliation evidence, diagnostics/config/environment). The supplied video was preserved; about 219MB of superseded generated pilot output was removed after preserving the failure example. Source footage, models, environments and generated outputs remain excluded from Git.

See [full architecture, model licenses, honest results, reproduction, files and limitations](cv_world_model.md). At Milestone 1 completion, automatic pitch/cut perception and integration into the main website were not implemented; Milestone 2 above supersedes that state. Learned ReID, replay understanding, real-name identification and ball detection remain unavailable.

## Latest playback fix — 2026-10-17

Event navigation now starts before supported action onset using a single shared two-second lead-in. Transfers use release frames; shot candidates use candidate-start frames; persistent tactical/pressure events use recorded evidence-start frames. Missing starts fall back to canonical/evidence time. Event markers, grounded answers, conversation timestamps and Azure artifacts remain unchanged. Exact scrubbing remains exact. This supersedes earlier demo instructions that describe playback landing exactly on evidence timestamps.

Implemented across React timeline/insights/Ask/Explain and conversation navigation, plus in-memory technical report navigation and event deep links. The pitch follows playback seek time while the canonical event remains selected. See [timestamp semantics, examples, files and verification](playback_seeking.md).

Backend: 356 tests, 355 passed and one optional missing local-video skip. Frontend: 44 tests passed; production build passed. Real Azure Chrome verification passed: one test in 41.9 seconds, three transfers + one tactical event + one shot candidate, before/after video frames, playback through publication, Ask follow-up, recording reset and report event deep link. Health/readiness/recordings are 200 with ten ready recordings; all ten snapshots still match original manifest hashes and schemas. Evidence: frontend/test-results/playback-real-events.json and outputs/playback_artifact_verification.json.

## Latest milestone — existing-system intelligence, 2026-10-17

Historical intelligence milestone; the counts and limitations here describe that stage of development. Baseline `fed136e`; current changes add deterministic runtime intelligence, frozen ten-clip quality reporting and an incremental observation contract. No CV model, detector retuning, Azure blob mutation, deployment or new external model call.

- **Implemented / real Azure API verified:** Key Match Insights on all ten recording views, canonical provenance, identical mode facts and closed-tool Local summary Ask. `/health` 200; `/ready` 200 with 10; `/recordings` ten available artifact-ready recordings; Local summary Ask for `132877_clip` 200 with 97 facts. Video remains Azure-backed; no local MP4 download is needed.
- **Locally verified:** complete backend discovery ran **354 tests: 353 passed, 1 explicitly skipped** because the optional source MP4 was deleted at the user's request. The initial run exposed this missing external fixture; the test now explicitly checks availability and still executes when present. **36 frontend tests** and the production TypeScript/Vite build passed.
- **Frozen quality report:** ten nonoverlapping clips; micro transfer P/R/F1 **0.749361 / 0.567829 / 0.646086**; mean absolute matched timing **0.133106 s**. Shot P/R/F1 **0.214286 / 0.230769 / 0.222222**, 3 matches / 13 references across six eligible clips; four clips have no shot-reference score. BAS-derived ball anchors make these **dependent consistency diagnostics**, not independent accuracy.
- **Shot diagnoses:** 21 FP/FN examples retain timestamped frozen evidence. Four have nearby pass/high-pass context, one cross context; four reference windows have zero usable ball coverage. Labels overlap and are hypotheses, not verified causes. No detector behavior changed.
- **Demo selected automatically:** `132877_clip`; fastest-player moment **03:29.00**, difficult completed transfer **02:21.28**, optional pressure **02:12.60**. Its zero shot references preclude a confirmed-shot accuracy demo.
- **Prepared and compatibility tested:** closed provider-neutral observations with nullable coordinates/team/identity/calibration, explicit source/quality/confidence, frame-time validation and SoccerTrack array round-trip. Production input loading is unchanged; no CV provider exists yet.
- **Unavailable:** independent detector accuracy, independent projection audits, verified shot intent and original unrounded diagnostic gate/persistence traces. Four-minute formation estimates remain unknown.

Machine-readable report: `outputs/intelligence_quality/quality.json`; human dashboard: `outputs/intelligence_quality/quality.html`; generated demo: `outputs/intelligence_quality/demo.md`. Runtime evidence: `outputs/intelligence_live_verification.json`. Reports stay local/ignored. See [implementation, per-clip results, reproduction and exact 90-second demo](intelligence_milestone.md).

**Real Azure Chrome verified:** the all-ten test passed in 2.5 minutes: every clip selects, plays, seeks and supports grounded Local Ask. The new 132877 demo checks passed synchronized video/pitch seeks to 03:29.00 and 02:21.28, fastest-player Ask, Analyst canonical provenance and Beginner mode. No page errors. Evidence: frontend/test-results/azure-clips-results.json and azure-clips.png. The standalone local-registry browser configuration was not rerun; the live Azure configuration was used.

## Earlier verified milestones and architecture history

Historical pre-milestone repository revision inspected: `6e1c02f`. This worktree also adds the React/TypeScript/Vite Match Intelligence frontend, startup-loaded review projection and browser verification, alongside the existing Microsoft hardening milestone. Existing MATCHMIND_* variables and source/module names remain unchanged. Generated output.txt is removed from tracking while its local copy is preserved; .env, datasets and outputs remain ignored. No deployment was performed.

This document describes the current TactiqAI repository as implemented now. It covers the input data, synchronization, coordinate systems, tactical video renderer, deterministic analytics, new tactical-state engine, intelligence/commentary layer, projection-validity audit, generated outputs, verification numbers, and limitations.


## Local source video cleanup — verified 2026-10-17

Azure mode does not require local source MP4 downloads for playback, tactical review or grounded Ask. After confirming all ten Azure source videos existed with the same byte sizes and served valid MP4 ranges, the ten downloaded `data/soccertrack/mot/clips/*.mp4` files were deleted at the user's request. Azure copies and validated analytics bundles were preserved. Post-deletion verification passed: ten playable Azure videos, ten artifact-ready recordings, `/ready` ready with 10 recordings, and grounded Local Ask 200. Local ignored evidence: `outputs/local_video_cleanup_plan.json`, `outputs/local_video_cleanup_result.json`, and `outputs/local_video_cleanup_smoke.json`.

Source videos would be needed again only to rerun offline processing/real-video checks; download them again when doing that work. Generated rendered videos under outputs were retained. Videos, caches, outputs, credentials and new raw datasets are excluded from the GitHub publication; additional downloaded tracking/annotation paths are ignored. Existing historical tracked dataset files are unchanged.

## Frontend startup repaired — 2026-10-17

The long Vite startup was traced to offloaded dependency files in the cloud-backed Desktop project: `frontend/node_modules/vite/dist/node/cli.js` was marked `compressed,dataless`. The pasted logs showed repeated config/source change events, optimizer rescans and server restarts. The old dependency tree occupied only 31 MB of physical disk despite its installed files; reads required file-provider hydration. The backend remained healthy independently.

`frontend/scripts/runtime.mjs` now installs the unchanged package-lock dependencies into `~/Library/Caches/TactiqAI/frontend/<lock-platform-node-hash>/` on macOS (a user cache directory on other systems), then links `frontend/node_modules` to that local runtime. Installation is staged and published only on success; first preparation installed 111 packages in 2 seconds. The previous dependency directory is preserved as ignored `frontend/node_modules.cloud-backup-<timestamp>`. No source files, .env or credentials are copied. Ordinary `npm run dev`, `npm test`, `npm run build` and `npm run preview` use this helper; a changed lockfile/Node platform gets a fresh runtime automatically. The helper keeps child commands on the caller's Node version. `frontend/.nvmrc` pins the verified Node 22.22.2.

Vite's optimizer cache also lives outside cloud storage. Dependency scanning is limited to index.html with explicit app dependency entries; native file-provider change events are avoided with 500 ms polling while retaining HMR. Test configuration moved to `frontend/vitest.config.ts`, so starting Vite no longer loads Vitest configuration. The previous offloaded dependencies and new symlink are ignored by Git.

Verified results with Node 22.22.2:

- `npm run dev`: Vite ready in **1,099 ms**; frontend left running at **http://127.0.0.1:5173/**.
- `npm test -- --pool=threads --maxWorkers=1`: **35 passed**, five files, **8.28 seconds**; workers started in about 342 ms each.
- `npm run build`: TypeScript checks and production build passed; Vite transformed 2,024 modules and bundled in **776 ms**.
- Actual Chrome: API connected in **581 ms**, all ten recording options present, video readyState=4, playback advancing, no video/page errors, and one navigation during a 15-second reload-stability check. Evidence: `frontend/test-results/frontend-startup.json` and `frontend/test-results/frontend-startup.png`.

These results supersede the earlier frontend worker timeouts, killed type-check processes and stalled production builds. The Azure backend and all ten published recording bundles were not changed by this startup repair. Start normally with `cd frontend && npm run dev`; no Azure configuration change is needed.

## Ten clips fully Azure-ready — approved publication verified 2026-10-17

The user explicitly approved the eight prepared analytics bundles. All eight were published with create-only writes to `tactiqaistorage/tactiq-artifacts/matches/`: **176 canonical artifact files plus eight manifests, 167,490,828 bytes total**. No existing artifact blobs were overwritten; existing videos were not uploaded again. The earlier approval block is resolved.

Each newly published recording then passed the real `verify` workflow: a fresh Azure download, manifest/SHA256/schema validation, private-container check, no unexpected blobs, and real in-process application readiness/view/grounded Local Ask checks. Evidence: `outputs/azure_clip_publication_results.json` and `outputs/azure_clip_readback_results.json`; the exact approved manifests and hashes remain in `outputs/azure_clip_publication_plan.json` (ignored local evidence).

The backend was restarted on **127.0.0.1:8000** with the saved ten-recording configuration and existing private Azure media container `soccertrack-v2`. Live HTTP `/health`, `/ready`, and `/recordings` returned 200. `/ready` is `{"status":"ready","recordings":10}`; all ten catalog rows have status=available, artifact_ready=true and media_available=true. Every clip returned a tactical view/replay with 200, a valid MP4 byte range with 206, and a grounded Local Ask answer with 200/status=ok, match-specific conversation identity, source evidence and no fallback. Evidence: `outputs/azure_all_ten_analysis_verification.json`.

| Recording | Completed transfers | View / Ask / video range |
| --- | ---: | --- |
| 117092_clip | 28 | 200 / 200 / 206 |
| 117093_clip | 28 | 200 / 200 / 206 |
| 118575_clip | 29 | 200 / 200 / 206 |
| 118576_clip | 19 | 200 / 200 / 206 |
| 118577_clip | 18 | 200 / 200 / 206 |
| 118578_clip | 24 | 200 / 200 / 206 |
| 128057_clip | 16 | 200 / 200 / 206 |
| 128058_clip | 26 | 200 / 200 / 206 |
| 132831_clip | 16 | 200 / 200 / 206 |
| 132877_clip | 46 | 200 / 200 / 206 |

The verified Ask payload was `{"question":"How many passes were there altogether?","provider":"local"}`. Counts above are existing canonical completed observable transfers, not new detector runs or accuracy claims. No analytics, possession, GSR alignment or grounding semantics changed. No new external model call, role assignment or Container Apps deployment occurred.

All ten videos and analyses are now available; the former eight video-only entries no longer show analysis pending after refreshing discovery. The video-only state remains for future missing/unpublished analytics and does not grant query access to invalid bundles. No further configuration change is needed for this local setup: refresh the frontend tab. The known 50-test backend regression result and frontend unit/build limitations from the implementation stage remain recorded below.

Final post-publication Chrome integration passed in **1.7 minutes**, with `TACTIQAI_AZURE_REQUIRE_ANALYSIS=1`: all ten entries required status=available/artifact_ready=true; every clip selected, loaded its video, played past 0.2 seconds and sought to 20 seconds; all ten returned grounded Ask 200; no page errors. Saved browser results confirm artifact_ready=true, ask_status=200 and video error=null for every recording. Evidence: `frontend/test-results/azure-clips-results.json`; final full-analysis screenshot: `frontend/test-results/azure-clips.png` (visually inspected). This supersedes the earlier two-analysis/eight-video-only browser result.

Implementation-stage verification remains **50 focused backend tests passed**, including private media ranges, authorization, missing media, and video-only analytics gating. Frontend unit verification timed out starting workers; final type checking was killed with exit 137 and bundling stalled. No new successful unit suite or production build is claimed. The earlier ten-video Chrome pass is retained as historical evidence; final publication verification is recorded above.

## Earlier Azure startup-isolation smoke — 2026-10-17

Azure startup now validates configured recordings independently. Only canonical manifest/hash/schema-validated snapshots enter the serving tools. Missing/invalid recordings remain visible with unavailable/error status and fixed diagnostics; no local fallback or relaxed validation. Discovery distinguishes known/configured, processed, bundle availability and validated readiness. The frontend accepts and disables unavailable/error choices. LocalArtifactStore keeps strict startup behavior.

Real DefaultAzureCredential → AzureCliCredential startup against `tactiqaistorage/tactiq-artifacts` succeeded with `118575_clip`, `128058_clip`, and missing `118575_h1` configured together. Both clips are available/ready. The half is unavailable (`azure_bundle_missing`, artifact_available=false, artifact_ready=false; processing unknown), without aborting startup. Eight other locally registered clips remain unconfigured; their Azure availability is unknown.

Actual HTTP checks: `/health` 200 (2 recordings), `/ready` 200 (`ready`, 2 recordings), `/recordings` 200, both clip `/view` routes 200, missing-half `/view` 503. Local grounded Ask for 118575_clip returned 200/status=ok/fallback=false: 29 completed observable transfers, split 16/13, with transfers.csv source-field evidence. Final live recheck used a fresh `/tmp/matchmind-azure-startup-cache` after an observed Desktop-cache PNG read stall; all HTTP assertions passed again. Saved local evidence: `outputs/azure_startup_verification.json` (ignored). No uploads, analytics changes, external model call or cloud deployment occurred in this fix. This supersedes the earlier 403/read-unverified status. [Status contract, exact startup command and verification details](azure_artifacts.md).

Regression verification: the final focused backend suite passed **95 tests** (Azure workflow, recording setup, frontend review API, providers service and Microsoft hardening), including the safe access-error regression. Full discovery completed 331 tests: 330 passed, one existing real-video alignment test errored because OpenCV could not read `data/soccertrack/mot/clips/118575.mp4` (`moov atom not found`). No analytics/video changes were made to conceal this failure. The access-error regression was added after that run.

Frontend TypeScript checking passed during the elevated build retry. Frontend tests/build did not complete: the initial test run timed out starting workers, and the initial TypeScript launcher failed with ETIMEDOUT. A one-thread test retry and production bundling retry remained stalled after four minutes (the bundler had open lucide-react dependency files); they were stopped. No frontend test or production-build pass is claimed.

## Second independent recording — locally verified 2026-10-15

**128058_clip is now processed, registered and locally tested.** The installed CLI accepts a single pattern per `--include`; the original command accidentally skipped its first filename. `scripts.prepare_recording` now generates explicit positional filenames. The seven other dependencies were already installed; the remaining matching MOT file was downloaded successfully. Preflight now reports ready with no missing files.

A complete independent alignment/analytics/tactics/canonical-artifact run succeeded into outputs/analytics_128058_tactics. First-half alignment uses zero-based offset **5950**, mean image assignment disagreement **17.61 px**, 22 unique mapped actors and minimum 18/21 mapping vote agreement. These are inferred alignment diagnostics, not independent ground-truth accuracy. No 118575 calibration, synchronization, actors, ball or annotation data was reused, and no thresholds changed.

The new clip has 5,981 video frames at 25 FPS (239.24 seconds); audio/container length is 239.998 seconds. Outputs contain **26 completed observable transfers, 13 opposite-team receipt candidates, 3 unresolved transfers, 1 heuristic shot candidate and 0 BAS shot references**. Candidate shots remain heuristic/unvalidated. The serving registry preserves all old entries and adds 128058_clip. The recording selector can now select it after API restart/frontend reload.

Verification: **304 backend tests, 32 frontend tests and production build passed**. Actual artifact API smoke checked both clips, independent Ask totals (118575: 29; 128058: 26), recording discovery and MP4 range responses. A dedicated Local-only Chrome check passed actual 128058 selection, playback, grounded Ask and switching back to 118575, with no console/page errors. The seven preparation-era Chrome regressions also passed; the new real-recording test is opt-in. No new external model call or deployment occurred. [Correct CLI syntax, processing and exact browser command](second_recording.md).

## Grounded question paraphrases — verified 2026-10-15

Ask now performs bounded semantic retrieval before declining familiar football questions. `src/query/planning.py` maps wording to approved closed tools; raw analytics/detectors are unchanged. Completed/successful passes and ball transfers use the same canonical completed-transfer records as overall pass-share possession. Counts, both-team comparisons, totals, count differences and team ranks are computed deterministically in the tool, with source-field provenance. Totals and comparisons appear early in the answer preview. Ambiguous “passes” is explicitly interpreted as team-level confirmed completed observable transfers, not every ball movement.

All five requested regressions resolve to **16 vs 13 completed transfers; 29 altogether**, from the same canonical fact set: “How many passes did both teams make?”, “How many completed passes did each side have?”, “Who passed more?”, “Which team completed the most passes?”, and “How many passes were there altogether?”. Highest speed/fastest, pressed/under pressure, formation/shape (unless the question explicitly requests changing geometry), and possession/pass-share wording are supported. Explicit team filters, both-side pressure retrieval, per-team peak-player speeds and bounded top-N speed rankings are covered. Supported combinations retrieve multiple approved tools even in Local mode. Unsupported free-form wording can still use bounded provider planning; known deterministic evidence survives provider failure. If transfer CSV is missing, canonical completed-transfer events are checked before declining. Only absence of both sources is unknown; valid zero counts and ties are answered accurately.

Verified commands: `.venv/bin/python -m unittest discover -s tests -t .` — **297 passed**; `npm --prefix frontend test` — **28 passed**; `npm --prefix frontend run build` — passed. The Local-only Chrome suite passed **6 checks**, including all five typed pass questions against real clip artifacts. No new external Foundry live call was made; prior post-hardening live status is preserved, and new semantic/provider behavior is offline-tested. This does not claim universal natural-language coverage or unsupported intent/causal facts.

## Possession clarification — 2026-10-15

**Overall possession** uses each team's confirmed completed passes divided by both teams' confirmed completed passes (16/29 and 13/29 here: 55.2% / 44.8%). Unconfirmed control does not enter this percentage. `get_possession_summary` and general possession questions use this pass-based proxy; the UI labels its basis explicitly.

**Current possession**, shown below the pitch, is the team/player currently attributed the ball. It uses established control and continuity during flight/short gaps, not the overall percentage. Current/now questions use `get_current_possession`. Unknown is shown only when attribution is unavailable. This clarification supersedes the earlier description of attributed time as the headline possession statistic; attribution remains available as an internal diagnostic.

## Current demo improvements — verified 2026-10-15

This section supersedes older possession-display and frontend descriptions below. **284 backend tests, 27 frontend tests and production build pass**; five Local-only Chrome checks cover the core demo, missing evidence, fallback, responsive layout and saved identity/color/name-question flow. Screenshots were visually inspected; no separate human manual rehearsal or new external model call is claimed.

- Match setup stores validated, match-local team names/colors and player names/jerseys/affiliations in browser localStorage. Internal IDs remain unchanged. Neutral player labels replace long IDs outside setup; user labels resolve throughout the React interface.
- API/React evidence now uses natural English, including Analyst. Structured IDs/coordinates/enums stay in internal/API evidence and the explicitly technical legacy report.
- Current possession attributes the most recent established controller during flight, occlusion and ambiguity for at most 20 seconds since control. New established control switches it; timeout/out-of-play clears it. No original detector input/output is retuned. The clip attributes 5,032/6,000 frames (83.9%); team time shares are 53.2% and 30.6%, with 968 unknown frames. Completed transfers remain a separate 16/13 count and 55.2%/44.8% share.
- Microsoft planning now admits arbitrary supported evidence questions and compound multi-topic questions, with up to three closed readonly tools and validated English-catalogue selection. Empty/invalid selection cannot expose unrelated retrieved claims. Known single-intent grounding and conservative unsupported-intent guards remain. This extension is offline/mock-verified; the prior post-hardening Microsoft REST live verification remains valid historical verification, not a new multi-tool live test.
- Formation is a dominant estimate across fixed 240-second offline windows (50% clear-fit coverage, 60% known-fit dominance). Both actual clip teams remain unknown: only 24.1%/7.9% clear-fit coverage. No formation is forced; causal pre-event tactical snapshots remain unchanged.
- Low/moderate/high pressure uses cached geometry around the attributed possessor, separately from the unchanged strict confirmed-carrier sustained-pressure events. During ball flight it describes the previous possessor, not the flying ball. Available pressure levels increase from 291 to 743 of 1,200 snapshots; missing geometry remains unavailable.
- New sidecars: possession_attribution.json, formation_windows.json and pressure_levels.json. Existing bundles derive them at startup from cached canonical artifacts. The view API adds ownership, pass_share, formation_windows, pressure_levels and pressure_context. New approved tools retrieve players/distance leaders, sampled positions, current possession, pass share, slow formations and pressure levels. No request runs vision/detectors.
- Shots are unchanged: zero BAS shot references and zero heuristic candidates are acceptable. Foundry retains TLS enabled, automatic certifi, no required SSL_CERT_FILE and the supplied post-hardening microsoft_foundry/grounded_selection/fallback-false live result. Agent Framework, Fabric, Azure MCP and Container Apps are not claimed live.

See [exact implementation, thresholds, files, tests and limits](demo_improvements.md). Remaining limitations: user-entered local identities, a heuristic 20-second continuity timeout, unavailable formation evidence, offline/2D ball inputs, bounded free-form answers and unverified new multi-tool live behavior. Recommended next step is a configured Foundry judge rehearsal; hosted auth/ingress remains separate work.

## Executive Summary

TactiqAI combines an offline soccer-analysis engine and an artifact-only online serving system built around SoccerTrack match `118575`. It has five connected responsibilities:

1. **Tactical video rendering**: combine panoramic match footage with a synchronized top-down pitch.
2. **Deterministic match analytics**: calculate motion, possession, observable transfers, transfer difficulty, and shot candidates.
3. **Tactical state analysis**: sample team geometry and pressure at 5 Hz, then publish conservative block, shape, formation, and transfer-network evidence.
4. **Grounded intelligence and review**: serialize closed events, build rolling context, optionally select approved commentary sentences, and expose the results through an offline HTML report.

5. **Online Ask and serving**: load validated precomputed bundles, expose grounded API answers and follow-ups, and serve the existing report with optional Microsoft/Gemini presentation and local fallback.

The implementation prefers evidence over invention:

- GSR metric pitch coordinates are primary when available.
- MOT projection is retained as a fallback and comparison path.
- Missing observations remain missing.
- Unknown tactical states are published as unknown instead of guessed.
- Persistence gates prevent one-frame changes from becoming events.
- BAS labels validate or contextualize results but do not create detector predictions.
- Gemini chooses from deterministic sentences instead of writing unrestricted match narration.
- Projection disagreement is measured and documented rather than silently corrected.

## Current Verified Status

### Tests

The canonical command is:

```bash
.venv/bin/python -m unittest discover -s tests -t . -v
```

Verified 2026-10-15: **304 discovered, 304 passed, 0 failed, 0 skipped**. The hardening milestone began with 216 passing tests and added 35 offline tests. The focused provider/service suite passed 92 tests. Actual local-only HTTP smoke also passed without external model calls. Shared fixtures live in `tests/helpers.py`; evaluation/query modules import correctly in package and discovery contexts. The earlier 117-test claim is stale and superseded by this measured run.

See [the current Microsoft hardening guide](microsoft_hardening.md) for complete metrics, diagnostic/experiment artifacts, held-out availability, API commands and actual versus planned Microsoft integration. The original baseline remains unchanged. Both halves of 118575 are now correctly labeled development; held-out metrics remain unavailable.

### Current clip facts

The documented baseline uses:

- Match: `118575`
- Clip length: `6,000` frames
- Frame rate: `25 FPS`
- Duration: approximately `240 seconds`
- Pitch: `105 m x 68 m`
- Completed observable transfers: `29`
- Opposite-team transfer candidates: `7`
- Unresolved transfer candidates: `2`
- Trajectory shot candidates: `0`
- BAS shot references in the four-minute clip: `0`

The transfer completion rate is defined as completed observable transfers divided by all detected transfer candidates. It is not official pass accuracy.

### Projection validity audit

The current projection audit reproduces the unchanged MOT fallback against synchronized GSR:

| Metric | Result |
| --- | ---: |
| Mean disagreement | `11.6831065 m` |
| Median / P50 | `10.7398110 m` |
| P75 | `18.5953233 m` |
| P90 | `23.4371475 m` |
| P95 | `24.9560484 m` |
| P99 | `26.4028016 m` |
| Maximum | `30.5152851 m` |
| RMSE | `14.1924825 m` |
| Finite paired samples | `130,782` |
| Total detections | `132,000` |
| Coverage | `99.0772727%` |
| Method changed | No |

This is disagreement relative to GSR, not independently surveyed absolute accuracy.

The mean projection-minus-GSR error vector is approximately `(0.1401, -10.8486)` meters. The audit deliberately does not subtract this bias, refit the transform, change the synchronization offset, or replace actor mappings.

## Main Entry Points

### Tactical video

[`src/vision/visualize_pitch.py`](../src/vision/visualize_pitch.py)

```bash
python -m src.vision.visualize_pitch
```

Preview:

```bash
python -m src.vision.visualize_pitch \
  --max-frames 250 \
  --output outputs/match_118575_preview.mp4
```

With action annotations:

```bash
python -m src.vision.visualize_pitch \
  --annotations \
  --output outputs/match_118575_ball_actions.mp4
```

### Clip alignment

[`src/vision/align_clip.py`](../src/vision/align_clip.py)

```bash
python -m src.vision.align_clip
```

### Analytics

[`src/analytics/pipeline.py`](../src/analytics/pipeline.py)

```bash
python -m src.analytics.pipeline
```

### Tactical analytics

Tactics are enabled by default in the expanded pipeline. They can be configured or disabled:

```bash
.venv/bin/python -m src.analytics.pipeline \
  --summary-only \
  --commentary-provider template \
  --tactics-config configs/tactics.default.json \
  --output outputs/analytics_118575_tactics
```

Disable the tactical branch:

```bash
.venv/bin/python -m src.analytics.pipeline --no-tactics
```

### Projection audit

[`src/vision/projection_evaluation.py`](../src/vision/projection_evaluation.py)

```bash
.venv/bin/python -m src.vision.projection_evaluation \
  --output outputs/validity_audit/projection
```

### Intelligence providers

Deterministic local preview:

```bash
.venv/bin/python -m src.analytics.pipeline \
  --summary-only \
  --commentary-provider template \
  --max-commentary-events 8
```

Gemini:

```bash
.venv/bin/python -m src.analytics.pipeline \
  --summary-only \
  --commentary-provider gemini \
  --max-commentary-events 4 \
  --max-provider-calls 12
```

The Gemini key is local configuration in `.env`, which is ignored by Git. The provider loads the repository-root `.env` itself, while preserving an already-exported shell variable.

## Architecture

```text
Video + MOT + GSR + ball + BAS + calibration
                      |
                      v
        Alignment and identity synchronization
                      |
          +-----------+-----------+
          |                       |
          v                       v
   Tactical renderer       Recording normalization
          |                       |
          v                       v
   Video + pitch inset      Motion and quality gates
                                  |
                       +----------+----------+
                       |                     |
                       v                     v
                 Possession              Ball motion
                       |                     |
             +---------+---------+           |
             |                   |           |
             v                   v           v
        Transfers            Difficulty     Shots
             |                   |           |
             +---------+---------+-----------+
                       |
                       v
                 Canonical events
                       |
             +---------+---------+
             |                   |
             v                   v
     Tactical state engine   Rolling context
             |                   |
             +---------+---------+
                       v
           Commentary and HTML report
```

The renderer and analytics share data but are separate products. The renderer can stream video frames, while analytics generally need a prepared synchronized dataset and offline calculations.

## Inputs and Identity

The dataset is rooted at `data/soccertrack` and is described by [`DatasetPaths`](../src/vision/data_loading.py).

Important inputs include:

- `mot/118575.txt`: MOT bounding boxes.
- `mot/clips/118575.mp4`: panoramic source footage.
- `gsr/118575/`: raw and compact GSR annotations.
- `ball/118575_1st_ball.npz`: first-half ball positions.
- `ball/118575_2nd_ball.npz`: second-half ball positions.
- `bas/118575/118575_12_class_events.json`: action annotations.
- `raw/118575/118575_keypoints.json`: image/pitch calibration landmarks.
- `raw/118575/118575_homography.npy`: retained 3x3 homography utility input.
- `raw/118575/118575_tracker_box_metadata.xml`: optional provider role metadata.

The repository keeps several identity namespaces separate:

| Identity | Meaning |
| --- | --- |
| MOT ID | Temporary tracking identity in the short clip. |
| GSR actor ID | Provider identity such as `476371`. |
| Jersey number | Not currently verified from the active MOT file. |

MOT IDs are not automatically jersey numbers. The synchronization file joins MOT tracks to GSR actors.

## Timeline Synchronization

The short clip and the long released-half annotations use different clocks.

For the current clip:

- FPS: `25`
- Local clip frames: `6,000`
- Local frame zero corresponds to first-half source frame `6000` in one-based annotation numbering.
- Zero-based GSR offset: `5999`
- Approximate source location: four minutes into the half.

A BAS frame is converted approximately as:

```text
local_frame = bas_frame - 1 - source_offset
local_seconds = local_frame / fps
```

[`align_clip.py`](../src/vision/align_clip.py) performs the alignment by:

1. Reading MOT frame-zero foot positions.
2. Scanning both GSR halves for similar player-position patterns.
3. Keeping coarse candidate offsets.
4. Comparing candidate offsets at checkpoints.
5. Refining the best offset locally.
6. Assigning GSR actors to MOT tracks with Hungarian matching.
7. Voting over checkpoints for actor and team assignments.
8. Writing a synchronization sidecar.

The alignment reports approximately one-frame timing precision, but the offset is inferred rather than independently verified.

Raw GSR files are streamed into compact arrays to avoid loading very large JSON files into memory.

## Coordinate Systems

The active pitch coordinate system is a metric rectangle:

- Length: `105 m`
- Width: `68 m`
- Origin: top-left pitch corner.
- `x`: pitch length direction.
- `y`: pitch width direction.

GSR player positions are already in this coordinate system.

Ball coordinates use a center-circle origin and are translated by:

```text
x_pitch = x_ball + 52.5
y_pitch = y_ball + 34
```

The ball has no `z` coordinate. Ball motion is therefore ground-plane 2D motion.

## Image-to-Pitch Projection

[`src/vision/coordinate_transform.py`](../src/vision/coordinate_transform.py) implements the active `PitchCoordinateTransformer`.

Although the repository contains a homography loader, a single global homography is not the active projection because the panoramic image has nonlinear distortion.

The active projection is piecewise:

1. Load image/pitch landmarks.
2. Delaunay-triangulate image points.
3. Find the triangle containing the image foot point.
4. Calculate barycentric weights inside that triangle.
5. Apply the same weights to the matching pitch triangle.
6. Return missing coordinates outside the convex hull.

The interpolation relationship is:

```text
image_point = w1*A + w2*B + w3*C
w1 + w2 + w3 = 1
```

The system does not extrapolate beyond the calibration hull.

### GSR-first policy

Tactical tracking chooses positions in this order:

1. Valid GSR pitch coordinate.
2. MOT foot projected through the calibration transform for a missing GSR sample.
3. Unavailable when neither source is usable.

A present GSR coordinate is not replaced merely because it is outside the field. Each output row records `gsr`, `pitch_transform`, or `unavailable` as its position source.

### Projection audit

[`projection_evaluation.py`](../src/vision/projection_evaluation.py) measures the unchanged MOT fallback against synchronized GSR. It produces:

- Global error statistics.
- Per-player statistics.
- Per-frame aggregates.
- Pitch-region heatmaps.
- Image-region heatmaps.
- Boundary-region statistics.
- Nearest-landmark bins.
- Triangle simplex and aspect bins.
- Synchronization shift experiments from -2 through +2 frames.
- Orientation experiments.
- Nearest-actor agreement checks.
- Supplementary image-foot diagnostics.

Important findings:

- Interior pitch detections average about `12.8336 m` disagreement.
- Detections within 5 m of a boundary average about `1.9575 m` disagreement.
- The central image half averages about `12.0828 m`.
- The outer image quarters average about `4.9886 m`, but the regions do not contain identical pitch distributions.
- Shifting the synchronization offset by a few frames does not explain the large spatial error.
- Reversing axes makes the error worse.
- No independent ground contacts are available to separate calibration error, GSR quantization, and foot-point error.
- GSR remains primary for all renderer positions.

The audit diagnoses the method. It does not claim an accuracy improvement.

## Tactical Video Renderer

[`src/vision/visualize_pitch.py`](../src/vision/visualize_pitch.py) streams the source video frame by frame.

For every frame it:

1. Reads the panoramic image.
2. Checks video/MOT FPS and frame coverage.
3. Looks up synchronized tactical positions.
4. Omits invalid drawing positions.
5. Draws team-colored player markers.
6. Draws goalkeeper rings and labels.
7. Blends a top-down pitch into the bottom center.
8. Adds time and team legend text.
9. Optionally adds BAS action rows and acting-player highlights.
10. Writes the result immediately to MP4.

The entire video is not loaded into memory.

Sidecars include:

- Comparison JSON and CSV.
- Exact position-source CSV.
- Team assignments.
- Synchronization metadata.
- Action events.
- First-frame JPEG.

## Team and Goalkeeper Assignment

Authoritative GSR team sides are preferred.

The fallback in [`src/vision/team_classifier.py`](../src/vision/team_classifier.py) samples jersey crops every 50 frames, removes likely grass, converts BGR to LAB, aggregates median colors, and clusters outfield jerseys into two groups.

Goalkeepers are handled separately because goalkeeper kits can differ from outfield kits. Provider metadata wins. Without metadata, persistent pitch depth is used as a heuristic candidate and the goalkeeper kit is excluded from outfield clustering.

This fallback can be ambiguous. Different goalkeeper colors do not override authoritative team identity.

## Motion Processing

[`src/analytics/motion.py`](../src/analytics/motion.py) operates on each player and the ball.

For position `p_i` at FPS `f`:

```text
step_i = ||p_i - p_(i-1)||
raw_speed_i = step_i * f
```

The implementation:

1. Splits finite observations into consecutive segments.
2. Applies a three-frame coordinate median.
3. Applies centered Savitzky-Golay smoothing.
4. Differentiates smoothed coordinates.
5. Calculates velocity and speed.
6. Rejects impossible speed intervals.
7. Accumulates only accepted step distances.

Default speed gates:

- Player: `14 m/s`.
- Ball: `50 m/s`.

Missing intervals are never bridged. Centered smoothing uses future samples, so the motion output is offline and not causal.

## Possession Detection

[`src/analytics/possession.py`](../src/analytics/possession.py) combines proximity, relative motion, and persistence.

Default rules:

- Acquire within `2.5 m`.
- Require `5` consecutive frames.
- Retain within `3.5 m`.
- Allow ball speed up to `8 m/s`, or relative speed up to `4 m/s`.
- Mark contested when the closest two players differ by less than `0.5 m` in distance.
- Clear ownership when the ball is missing, invalid, or outside the pitch.

States:

- `controlled`
- `candidate`
- `free`
- `contested`
- `unknown`
- `out_of_play`

The confidence value is rule-derived proximity confidence, not a calibrated probability.

## Observable Transfers and Passes

[`src/analytics/passes.py`](../src/analytics/passes.py) runs over the selected recording, not only a 60-second window.

It looks for:

```text
controlled sender
 -> independent ball flight
 -> persistent controlled receiver
```

Default transfer gates:

- At least 3 independent flight frames.
- At least 3 m straight-line displacement.
- Peak speed of at least 3 m/s.
- An 8-second pending-flight timeout.

Outcomes:

- `completed`: same-team receiver.
- `intercepted`: opposite-team receiver.
- `out_of_play`: ball leaves the field.
- `unresolved`: missing data, timeout, or recording end prevents resolution.

The detector rejects self-recovery and direct ownership flips without independent flight. It does not claim that every observable transfer was an intentional pass.

### Network window versus detection window

The transfer detector analyzes the full selected recording. The tactical transfer network applies a separate rolling window:

```text
current_time - 60 seconds < confirmed_receipt_time <= current_time
```

The network aggregates completed observable transfers by sender and receiver. Its whole-recording mode intentionally includes later transfers. Network nodes use mean observed transfer endpoints, not current player positions.

## Transfer Difficulty

[`src/analytics/quality.py`](../src/analytics/quality.py) calculates an inspectable 0-100 retrospective score.

| Component | Maximum contribution |
| --- | ---: |
| Distance | 35 |
| Positive progression | 10 |
| Defenders in interior lane | 25 |
| Nearest target defender | 20 |
| Sender pressure | 10 |

The endpoint is the realized transfer endpoint, so the score is retrospective. The inverse score is not a completion probability. Missing defender positions produce unavailable quality rather than an assumed easy transfer.

## Shot Detection

[`src/analytics/shots.py`](../src/analytics/shots.py) searches for persistent, fast, goal-directed independent ball flight.

Default requirements include:

- Speed at least `8 m/s`.
- Start within `35 m` of the relevant goal.
- Sufficient forward velocity.
- Projected goal-line crossing near the goal mouth.
- Time to goal at most `3 seconds`.
- At least 3 persistent candidate frames.
- Direction consistent with the recent controlling team when known.

The speed window is approximately `1.2 seconds`, truncated by missing data and stopped by confirmed reception.

BAS shot windows are measured separately. BAS labels do not create trajectory candidates.

## Validation

[`src/analytics/validation.py`](../src/analytics/validation.py) uses one-to-one matching with Hungarian assignment.

Default timing tolerance is `1 second`.

Pass references include BAS `PASS`, `HIGH PASS`, `CROSS`, and `THROW IN`, with sender agreement required.

Shot references use BAS `SHOT` timing only. They do not independently verify shooter identity.

Validation reports matches, false positives, false negatives, precision, recall, and F1 where references exist. It explicitly marks validation as not independent because the ball reconstruction uses BAS anchors.

## Tactical State Engine

The new tactical branch is under [`src/tactics`](../src/tactics) and is described in [`docs/tactics.md`](tactics.md).

It does not alter the existing renderer, synchronization, centered analytics smoothing, possession detector, transfer outcomes, difficulty values, or shot detector.

Default tactical sampling is `5 Hz`, meaning every fifth frame of the 25 FPS source. The configured rate must divide the source FPS exactly.

### Shape geometry

For usable outfield points `p_i`:

```text
centroid = mean(p_i)
width = max(y) - min(y)
depth = max(x) - min(x)
compactness = sqrt(mean(||p_i - centroid||^2))
spread = mean(pairwise Euclidean distance)
```

Important: tactical `depth` is front-to-back team spread, not average advancement toward goal. Orientation-aware advancement is stored as longitudinal position:

```text
longitudinal = centroid_x              when attacking +x
longitudinal = 105 - centroid_x        when attacking -x
```

Goalkeepers are excluded from shape, formation, and ball-relative counts. They remain included in local pressure.

### Block bands

A defending team's outfield centroid is classified by distance from its own goal:

- Low: at most `35 m`.
- Mid: between the low and high thresholds.
- High: at least `70 m`.

A block candidate needs 3 seconds of persistence. Missing evidence or unknown ownership resets the state.

### Pressure

Pressure counts observed opponents within:

- `3 m` near radius.
- `5 m` local radius.
- `8 m` outer radius.

Closing velocity uses a causal backward one-second displacement history, not centered future-looking velocity. A pressure candidate needs at least two local defenders, at least one observed closing defender moving inward at `0.5 m/s` or more, and enough observed defenders. Two seconds of same-carrier evidence supports sustained pressure.

Static proximity is not automatically pressing. Missing defenders make counts lower-bound observations.

### Ball-relative counts

For attacking direction `d`:

```text
signed_position = (player_x - ball_x) * d
```

Values beyond `+/-0.5 m` are ahead or behind; values inside that tolerance are level. Outfield goal-side defenders are counted separately.

### Formation estimates

Formation is a conservative longitudinal line-count fit, not verified lineup information.

Supported templates:

- `4-3-3`
- `4-4-2`
- `4-2-3-1`
- `3-5-2`

The fit uses a trailing 15-second window and requires:

- Ten identity-stable outfield actors.
- Known goalkeeper exclusion.
- At least 80% usable history coverage.
- Adjacent line gaps of at least `8 m`.
- Maximum within-line depth of `12 m`.
- Best-fit RMSE no greater than `4.5 m`.
- Best-fit margin of at least `1 m` where a runner-up exists.
- At least `80%` membership stability.
- Five seconds of accepted persistence.

Otherwise the formation remains unknown. No player roles are invented.

### Phase comparisons

Possession-versus-defending comparisons need at least 50 usable samples in both phases. A wider-in-possession flag requires a mean width difference of at least `5 m`. Repeated frames are observations, not independent statistical samples.

### Transfer network

The network aggregates completed observable transfers into directed edges. It records:

- Transfer count.
- Mean distance.
- Total and mean progression.
- Mean heuristic difficulty.
- Long-transfer count.
- BAS release/sender support.
- Incoming and outgoing node counts.

A repeated edge can generate a network-pattern event after 3 repeated transfers persist for 3 seconds. This is not network centrality and not a causal tactical conclusion.

### Pre-event evidence

[`src/tactics/evidence.py`](../src/tactics/evidence.py) links important events to the latest tactical state strictly before their original release/start frame.

This separates:

- Prior observed tactical geometry.
- Later confirmation time.
- Retrospective realized-endpoint transfer geometry.

It avoids attaching later outcomes to earlier tactical evidence, while still documenting that upstream ownership and ball data are offline inputs.

## Intelligence and Commentary

The intelligence layer is under [`src/intelligence`](../src/intelligence).

It converts existing deterministic results into closed Pydantic schemas. Events have:

- Stable content-derived IDs.
- Frame and recording-local timestamp.
- Source detector.
- Team and identity namespace.
- Significance.
- Validation state.
- Metrics.
- Optional tactical metrics.

New tactical event types include:

- `TACTICAL_BLOCK_CHANGED`
- `TEAM_WIDTH_INCREASED`
- `TEAM_COMPACTNESS_CHANGED`
- `HIGH_PRESSURE_SEQUENCE`
- `TRANSFER_NETWORK_PATTERN`
- `FORMATION_ESTIMATE_CHANGED`

Context windows support 15, 30, and 60 seconds. Context can include tactical state and recent tactical events in addition to possession, transfers, motion, shots, BAS actions, and limitations.

Gemini is optional. It does not calculate possession, transfers, shots, formations, pressure, or calibration. It receives closed facts and a deterministic sentence catalogue and selects one to three sentence IDs. Unknown fields, extra fields, unsupported identities, and free-form prose are rejected.

The default provider is `none`. The local `template` provider is deterministic and makes no network calls.

## Reproducible Evaluation Layer

The new [`src/evaluation`](../src/evaluation) package evaluates multiple recordings or halves from a manifest. It is separate from detector implementation and does not fit thresholds.

Run it with:

```bash
.venv/bin/python -m src.evaluation \
  --manifest configs/evaluation.118575.json \
  --output outputs/evaluation
open outputs/evaluation/evaluation_report.html
```

The manifest supports:

- Match ID.
- `clip` or `half` scope.
- Half number.
- `development` or `evaluation` split.
- Shared analytics configuration.
- Shared tactics configuration.

The evaluator rejects duplicate recordings and overlapping time intervals so the same events cannot be counted twice. Development recordings remain visible in the report but are excluded from aggregate evaluation metrics. Both downloaded halves of match `118575` are additional recordings of one development match, not held-out matches, so no cross-match generalization claim is possible.

It measures:

- Transfer matching with sender agreement.
- Shot matching.
- Transfer timing errors.
- Possession coverage and episode diagnostics.
- Goal references.
- Tactical threshold sensitivity.
- Per-recording and aggregate provenance.

The transfer evaluation currently reports:

| Scope | Candidates | BAS references | Matched | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Half 1 | 432 | 556 | 344 | 79.6% | 61.9% | 69.6% |
| Half 2 | 435 | 538 | 362 | 83.2% | 67.3% | 74.4% |
| Development aggregate | 867 | 1,094 | 706 | 81.4% | 64.5% | 72.0% |

The shot evaluation currently reports:

| Scope | Candidates | BAS references | Matched | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Half 1 | 25 | 10 | 3 | 12.0% | 30.0% | 17.1% |
| Half 2 | 21 | 11 | 2 | 9.5% | 18.2% | 12.5% |
| Development aggregate | 46 | 21 | 5 | 10.9% | 23.8% | 14.9% |

Aggregate transfer timing error is approximately `0.1037 s` mean, `0.08 s` median, and `0.40 s` P95. These are BAS consistency checks, not independent accuracy, because ball reconstruction uses BAS anchors.

Sensitivity variants change pressure and formation outputs, which exposes threshold dependence. No variant is promoted to the default because it looks better. The second-half formation estimate remains unknown under the current fixed-roster requirement because substitutions create more than ten actor identities across the recording.

## Ask TactiqAI Query Layer

The current worktree adds a local grounded Q&A layer under [`src/query`](../src/query). Its deterministic core reads structured exports without raw tracking, SQL or network access. The optional provider orchestration around that core can call Microsoft or Gemini for bounded tool/statement selection; it does not perform unrestricted natural-language arithmetic.

Example:

```bash
.venv/bin/python -m src.query \
  --recording outputs/analytics_118575_tactics \
  --question "Who was the fastest player?" \
  --mode analyst
```

The report-side integration in [`src/analytics/report.py`](../src/analytics/report.py) adds:

- An Ask TactiqAI question panel.
- Suggested grounded questions.
- Beginner, Fan, and Analyst presentation modes.
- Explain buttons keyed to canonical event IDs.
- Timestamp seeking through the existing report controls.
- Source and fact provenance.

Supported tool categories include:

- Match, player, and possession summaries.
- Filtered canonical events.
- Transfer lookup and difficulty ranking.
- Tactical state at or before a timestamp.
- Strictly pre-event evidence.
- Pressure sequences.
- Formation transitions.
- Transfer networks.
- Fastest players and peak timestamps.
- Event validation.

Every query argument is validated against a closed schema. Facts carry stable IDs, record IDs, source files, field names, event IDs, and timestamps where available. Unsupported questions about fatigue, coaching instructions, player intent, names, scores, or unsupported causality return an explicit unknown answer.

Explain answers keep three kinds of evidence separate:

1. What the canonical event says happened.
2. What was observed strictly before the original event release/start.
3. What retrospective geometry or validation says afterward.

No query answer claims that pressure caused a turnover or that a player intended a pass or shot. Gemini commentary remains available; Gemini query presentation now shares the canonical fact and closed-statement boundary with Microsoft and local answers.

The new Q&A tests cover closed dispatch, known answers, unknown questions, modes sharing facts, fact-field traceability, safe HTML text, Explain IDs, and timestamp seeking. These tests are included in the canonical 283-test suite; shared fixtures no longer import another test module.

## Outputs

Standard analytics outputs include:

- `player_summary.csv`
- `player_frames.csv`
- `ball_frames.csv`
- `possession.csv`
- `passes.csv`
- `transfers.csv`
- `shots.csv`
- `bas_shot_windows.csv`
- `pass_validation.csv`
- `shot_validation.csv`
- `reference_events.csv`
- `measurement_definitions.json`
- `summary.json`
- `motion.png`
- `passes.png`
- `report.html`

Intelligence outputs include:

- `events.json`
- `rolling_context.json`
- `commentary.json`
- `commentary_cache/`

Evaluation outputs include:

- `evaluation_summary.json`
- `evaluation_report.html`
- `per_match/<match>_<scope>_h<half>/evaluation.json`
- Per-recording analytics and sensitivity artifacts.

Query/report outputs include:

- `ask_matchmind.json`
- Fact records embedded in the generated report.
- Explain-button event references and timestamp links.

Tactical outputs include:

- `tactical_states.csv`
- `tactical_states.json`
- `tactical_events.json`
- `tactical_summary.json`
- `transfer_network.csv`
- `transfer_network.json`
- `pre_event_evidence.json`
- `tactical_shape.png`
- `tactical_pressure.png`
- `tactical_profile.json`

Projection-audit outputs include:

- `projection_evaluation.json`
- `projection_pairs.csv`
- `projection_error_by_frame.csv`
- `error_distribution.png`
- `error_over_time.png`
- `pitch_error_heatmap.png`
- `image_error_heatmap.png`

## Interactive Review Report

The generated report is an offline HTML review page. The current tactical report is:

[outputs/analytics_118575_tactics/report.html](../outputs/analytics_118575_tactics/report.html)

It supports:

- Source video and pitch scrubbing.
- Player markers and possession highlights.
- Player speeds and ball speed labels.
- Tactical centroids.
- Shape metric charts for width, depth, and compactness.
- Current pressure text.
- Formation estimates and quality reasons.
- Tactical-event timeline.
- Trailing or whole-recording transfer network.
- Commentary modes.
- Speed and distance callouts.
- Ask TactiqAI questions.
- Beginner, Fan, and Analyst answer modes.
- Explain buttons linked to canonical event IDs.
- Fact/source provenance for grounded answers.
- Links to detailed CSV/JSON artifacts.

The evaluation report is a separate standalone page with aggregate metrics, per-recording measurements, split policy, sensitivity results, possession diagnostics, and documented failure modes.

The tactical report's network graph uses completed observable transfers and a trailing 60-second window by default. It does not continuously redraw players' current positions; node positions are mean observed transfer endpoints.

The repository explanation page is:

[docs/current_pipeline_explorer.html](current_pipeline_explorer.html)

That page explains the implementation interactively, while the generated output report shows an actual run's decisions.

## Correctness Evidence

The current test suite provides synthetic known-answer checks for:

- Constant-speed motion and distance.
- Noise reduction and isolated spikes.
- Missing segments and teleport rejection.
- Possession persistence, contesting, flybys, and relative dribbling.
- Completed transfers, interceptions, self-recovery, timeouts, and missing gaps.
- Difficulty geometry and attack direction.
- Shot direction, speed, persistence, and partial windows.
- One-to-one validation and false negatives.
- BAS clock and one-based frame alignment.
- GSR actor joins despite compact-slot changes.
- Raw-GSR fallback and missing-GSR fallback.
- Conflicting mappings and team labels.
- Goalkeeper metadata and jersey fallback.
- Projection audit statistics and truthful headers.
- Tactical width, depth, compactness, spread, orientation, and goalkeeper exclusion.
- Tactical block, pressure, closing velocity, and missing-data rules.
- Formation fits, ambiguity, persistence, and no-future-data leakage.
- Transfer network aggregation and window boundaries.
- Closed tactical intelligence schemas and prompt restrictions.
- Commentary caching, budgets, failure handling, and report interaction.

The passing tests support implementation behavior. They do not independently validate the upstream GSR annotation quality, ball interpolation quality, or absolute projection accuracy.

## Limitations

The current system does not provide:

- Ball height or 3D ball speed.
- Measured strike speed.
- Verified jersey numbers from the active MOT file.
- Verified roster identities for all players.
- Independently surveyed pitch coordinates.
- Causal/live motion metrics.
- Guaranteed intentional-pass classification.
- Calibrated transfer-completion probability.
- Independent shot accuracy evaluation.
- Guaranteed goalkeeper assignment without authoritative metadata.
- Guaranteed accurate projection in panoramic interior regions.
- Proof that pressure caused a turnover.
- Proof that a formation estimate represents an analyst-verified lineup.
- Official passing-network statistics.

The system is currently offline because centered smoothing uses future frames, ball positions are event-interpolated, and event outcomes often require later persistence confirmation. A future live demo would need causal filters, live ball detection, provisional event states, and delayed confirmation logic.

## Key Implementation Files

### Vision and synchronization

- [`src/vision/data_loading.py`](../src/vision/data_loading.py): dataset paths and low-level loaders.
- [`src/vision/align_clip.py`](../src/vision/align_clip.py): timeline and identity synchronization.
- [`src/vision/coordinate_transform.py`](../src/vision/coordinate_transform.py): Delaunay/barycentric projection.
- [`src/vision/tactical_tracking.py`](../src/vision/tactical_tracking.py): GSR-first tactical joins.
- [`src/vision/visualize_pitch.py`](../src/vision/visualize_pitch.py): video rendering.
- [`src/vision/projection_evaluation.py`](../src/vision/projection_evaluation.py): projection validity audit.

### Analytics

- [`src/analytics/data.py`](../src/analytics/data.py): recording normalization.
- [`src/analytics/motion.py`](../src/analytics/motion.py): motion and quality gates.
- [`src/analytics/possession.py`](../src/analytics/possession.py): ownership rules.
- [`src/analytics/passes.py`](../src/analytics/passes.py): observable transfers.
- [`src/analytics/quality.py`](../src/analytics/quality.py): transfer difficulty.
- [`src/analytics/shots.py`](../src/analytics/shots.py): shot candidates.
- [`src/analytics/validation.py`](../src/analytics/validation.py): reference matching.
- [`src/analytics/pipeline.py`](../src/analytics/pipeline.py): orchestration and exports.
- [`src/analytics/report.py`](../src/analytics/report.py): offline report generation.

### Tactics

- [`src/tactics/config.py`](../src/tactics/config.py): thresholds and attack-direction changes.
- [`src/tactics/shape.py`](../src/tactics/shape.py): team geometry and ball-relative counts.
- [`src/tactics/pressure.py`](../src/tactics/pressure.py): causal closing pressure.
- [`src/tactics/formations.py`](../src/tactics/formations.py): conservative formation fits.
- [`src/tactics/engine.py`](../src/tactics/engine.py): sampled tactical states and events.
- [`src/tactics/passing_network.py`](../src/tactics/passing_network.py): directed transfer networks.
- [`src/tactics/evidence.py`](../src/tactics/evidence.py): strictly pre-event evidence.
- [`src/tactics/output.py`](../src/tactics/output.py): tactical exports and plots.
- [`src/tactics/report.py`](../src/tactics/report.py): synchronized tactical widgets.

### Intelligence

- [`src/intelligence/schema.py`](../src/intelligence/schema.py): closed event/context schemas.
- [`src/intelligence/events.py`](../src/intelligence/events.py): canonical event construction.
- [`src/intelligence/context.py`](../src/intelligence/context.py): rolling facts.
- [`src/intelligence/pipeline.py`](../src/intelligence/pipeline.py): intelligence/tactics integration.
- [`src/intelligence/commentary/service.py`](../src/intelligence/commentary/service.py): selection, validation, caching.
- [`src/intelligence/commentary/gemini_provider.py`](../src/intelligence/commentary/gemini_provider.py): bounded Gemini REST adapter.

## Bottom Line

TactiqAI currently provides a reproducible offline path from SoccerTrack inputs to synchronized tactical video, metric-space motion, conservative possession and transfer inference, shot candidates, tactical geometry, pressure and formation evidence, transfer networks, projection diagnostics, closed intelligence events, optional bounded Gemini commentary, and an interactive review report.

The strongest current design choices are:

- GSR-first metric coordinates.
- Actor-ID joins instead of compact-slot assumptions.
- Explicit missingness and unknown states.
- Persistence-gated event publication.
- Causal backward histories inside the tactical branch.
- Strictly pre-event evidence links.
- Closed Pydantic schemas.
- Deterministic sentence grounding.
- Source hashes and measurement definitions.
- Projection auditing without unsupported calibration claims.

The main remaining uncertainty is upstream data quality and interpretation: synchronization, calibration, GSR quantization, event-anchored ball reconstruction, tracker identities, and the gap between geometric evidence and soccer intent.

## Current Evaluation and Serving Milestone

The current uncommitted milestone adds several layers on top of the committed offline pipeline:

### Diagnostics and experiments

- `src/analytics/shot_evidence.py` exposes per-frame shot-gate evidence and direction provenance.
- `src/evaluation/shot_diagnostics.py` explains matched shots, false positives, and false negatives without changing detection.
- `src/evaluation/transfer_diagnostics.py` audits all transfer false positives and false negatives without changing transfer rules.
- `src/evaluation/shot_experiments.py` runs ten one-factor shot ablations plus a baseline reproduction.
- `src/evaluation/diagnostics.py` validates source hashes and exported inputs before creating diagnostic artifacts.
- Shot production remains the original baseline: `5 TP`, `41 FP`, `16 FN`, precision `10.8696%`, recall `23.8095%`, F1 `14.9254%`.
- The best-looking development ablation is not promoted. The project explicitly refuses to tune production thresholds against dependent BAS references from this single match.

### Generalization policy

- Both downloaded halves of match `118575` are development recordings.
- The evaluation aggregate reserved for held-out recordings is currently empty.
- `configs/evaluation.heldout.example.json` is preparation only; no held-out match is installed.
- Cross-match accuracy and generalization are therefore unknown.
- Future evaluation must freeze detector configurations before inspecting held-out results.

### Current provider, artifact and service architecture

Offline: video/data → synchronized GSR-first analytics → tactics → canonical evidence → precomputed artifacts. Online: Local/Azure Blob ArtifactStore → deterministic tools → local/Microsoft/Gemini/optional Agent Framework → structured answers → report/API. Providers select tools/statements; deterministic Python remains authoritative.

`src/providers/agent.py` emits an Answer plus an evidence list (fact_id, event_id, timestamp, source, field, value, category), safe provider/fallback status, selected tools, provider latency and small structured conversation references. Categories distinguish observed identity/metadata, inferred measurements, BAS support where present, heuristic labels and unknown values. BAS support is not independent validation. All providers receive the same canonical facts for a question; unrelated tool plans, invented fields/numbers and invalid selections fall back. Unsupported questions bypass providers.

`src/providers/conversation.py` supports event explanation, “why?”, “take me there”, and player follow-ups. References are recording-scoped and must resolve in the current artifacts; a caller-supplied ID/time is not new evidence. The report includes provider selection, suggestions, modes, source disclosure, limits, event cards, timestamp seeking and actor highlighting. Local HTML is network-free. Service-served HTML uses a same-origin API; offline facts/commentary remain available during outages. No model credentials enter HTML.

`src/artifacts/store.py` defines ArtifactStore, LocalArtifactStore and AzureBlobArtifactStore. Local bundles are validated at startup. Blob snapshots use allowlisted filenames, per-file hashes, startup download/cache and the same schema validation. Missing/corrupt startup artifacts fail readiness rather than becoming fabricated measurements. Bundle export excludes raw data/video, secrets and caches. IDs include scope/half; clip/half overlap must not be aggregated twice.

### Microsoft TLS, failure diagnostics and live routing status

Microsoft requests now pass verify=certifi.where() explicitly, preserving certificate/hostname verification without a manual SSL_CERT_FILE export or hard-coded developer path. Session injection, no redirects, bounded requests and existing timeouts are preserved. Certifi is already pinned in both dependency sets. Existing .env contents are untouched; a legacy SSL_CERT_FILE entry is not needed by this provider.

Sanitized fixed-code diagnostics distinguish configuration, TLS, network, timeout, HTTP 400/401/403/404/429/5xx, other HTTP statuses, malformed responses and invalid model plans/selections. JSON logs omit raw exceptions, bodies, prompts, tool arguments, URLs, headers and credentials. Agent logs distinguish tool-plan, argument, evidence-overlap and selection rejection. External API failures still retain the deterministic Answer and generic fallback status.

The remaining saved demo fallback is the formation query selecting get_match_summary. That tool does not support the formation answer. Offline replay using valid empty arguments against actual clip artifacts found 740 formation facts and zero matching summary facts, logged unrelated_tool_plan, and never called the selector. This is a tool-plan/grounding failure, not intentional unsupported behavior or a post-plan Microsoft transport failure. Saved arguments were unavailable, so the earliest historical argument-versus-overlap gate cannot be proven. Wrong model routing remains safely rejected; no model usage is forced.

Intentional player/event follow-ups remain local_followup with fallback false. Unsupported coaching questions remain local with fallback false. A metadata bug marking intentional local paths as fallback when the provider is absent was fixed and regression-tested. No statistics or evidence calculations changed.

```bash
# No network; does not prove authentication or model access.
.venv/bin/python -m scripts.verify_microsoft --without-ssl-cert-file
# Actual local-only HTTP checks; no hosted provider invocation.
MATCHMIND_ARTIFACT_STORE=local MATCHMIND_PROVIDER=local MATCHMIND_API_TOKEN= .venv/bin/python scripts/verify_service.py --local-only
# Run only after approval to send the bounded query/schemas and fastest-player facts to Microsoft:
.venv/bin/python -m scripts.verify_microsoft --live --without-ssl-cert-file
```

The optional verifier prints only configuration validity, CA policy, actual provider/fallback flags and sanitized diagnostic codes. It never prints secrets, endpoint values or fact payloads. Exit codes distinguish configuration/setup failure (2), unverified live response (1), and valid config or grounded live success according to mode (0). The user subsequently supplied a successful post-hardening live verifier result with SSL_CERT_FILE absent, certifi verification enabled, microsoft_foundry / grounded_selection, fallback false, fastest_players / get_fastest_players and empty diagnostics. The frontend task made no new external model calls. See [hardening details](microsoft_hardening.md).

### Service routes and observability

| Route | Behavior |
|---|---|
| GET /health | Liveness; precomputed serving status |
| GET /ready | Readiness; empty registry returns 503 |
| GET /matches/{recording_id}/summary | Grounded summary facts |
| GET /matches/{recording_id}/events | Event facts, optional team/type filters |
| GET /matches/{recording_id}/players/{actor_id} | Actor namespace summary; unknown actor stays unknown |
| POST /matches/{recording_id}/ask | Closed request: question, mode, timestamp, optional event/provider/conversation |
| GET /matches/{recording_id}/events/{event_id}/explain | Grounded event evidence; absent event returns 404 |
| GET /matches/{recording_id}/report | Existing report with public same-origin API configuration |
| GET /matches/{recording_id}/{asset} | Allowlisted PNG; optional configured clip video.mp4 |

Startup loads all registered artifacts once. Requests never rerun analytics. Correlation IDs and structured logs record route template, status, request/provider latency, provider/query/tool selection, fallback and unknown counts. Questions, prompts, headers and secrets are excluded. Uvicorn uses --no-access-log to avoid a second raw-URL log. POST limit: 16 KiB; question limit: 2,000 characters. Optional Bearer auth protects match routes. Hosted browser gateway/login, distributed rate limiting and cloud media hosting remain unfinished.

### Explicit verification status — 2026-10-14

| Component | Status | Actual verification |
|---|---|---|
| Local API and demo | IMPLEMENTED AND VERIFIED | Actual loopback HTTP requests and eight-turn artifact demo |
| Docker service | VERIFIED IN PREVIOUS MILESTONE | Earlier image built/ran; hardening image not rebuilt or runtime-rechecked |
| Microsoft REST provider | POST-HARDENING LIVE-VERIFIED | Saved fastest/difficulty/pressure demo results show microsoft_foundry / fallback false / grounded_selection; user-supplied post-hardening verifier succeeds without SSL_CERT_FILE, using certifi |
| Agent Framework runtime adapter | IMPLEMENTED BUT MOCK-VERIFIED ONLY | Real SDK invocation code exists; fake-SDK unit test; SDK not installed and real agent did not run |
| Gemini query adapter | IMPLEMENTED BUT MOCK-VERIFIED ONLY for hosted calls this milestone | Fact parity/fallback tests; existing commentary remains supported |
| Local ArtifactStore and bundle packaging | IMPLEMENTED AND VERIFIED | Real bundles and corrupt/missing/traversal tests |
| Azure Blob adapter | IMPLEMENTED BUT MOCK-VERIFIED ONLY | SDK client injection, hash/cache/error tests; no upload/download against Azure |
| Container Apps Bicep/script | PREPARED BUT NOT DEPLOYED | Static checks only; no Azure deployment performed or verified in this task |
| Fabric CSV analytical export | IMPLEMENTED AND VERIFIED locally | Six typed/keyed tables with deterministic row counts and hashes |
| Fabric Delta import | PREPARED BUT NOT DEPLOYED | Notebook importer exists; Fabric received no data |
| Azure MCP | PREPARED boundary; real integration NOT IMPLEMENTED | Read-only operator policy; no MCP server ran |

Microsoft REST is POST-HARDENING LIVE-VERIFIED per the user-supplied verifier result: configuration_valid true, tls_verification true, certifi, SSL_CERT_FILE absent/not required, live_verified true, microsoft_foundry, fallback false, grounded_selection, fastest_players / get_fastest_players and diagnostics []. This supersedes the earlier blocked-check status. Frontend verification uses Local only; no new model call or deployment occurred. Agent Framework, Fabric, Azure MCP and Container Apps remain unverified as live integrations.

Historical Docker local measurement (prior milestone; not rebuilt here): image matchmind-service **94,649,434 bytes**, UID **10001**, port **8000/tcp**, readiness about **4.99 seconds**. Three artifact directories were mounted read-only. The optional local clip-media route was verified with an actual HTTP byte-range request; configure MATCHMIND_MEDIA_ROOT for API video playback. The image copies only online code and service dependencies; no raw dataset, outputs, caches, .env or vision packages. Azure Blob dependencies require WITH_AZURE=true; the default verified image is local. Cloud size/startup and load behavior are unmeasured.

### Configuration and exact commands

| Variable | Meaning/default |
|---|---|
| MATCHMIND_PROVIDER | local (default), gemini, microsoft, microsoft-framework |
| MATCHMIND_REGISTRY | configs/serving/local.json; trusted recording aliases to local bundles |
| MATCHMIND_ARTIFACT_STORE | local (default) or azure |
| MATCHMIND_API_TOKEN | Optional server-side match-route Bearer auth; never included in report |
| MATCHMIND_MEDIA_ROOT | Optional trusted directory for clip MP4 files; unset by default |
| AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_DEPLOYMENT / AZURE_OPENAI_API_KEY | Optional resource REST endpoint, model deployment and server secret |
| FOUNDRY_PROJECT_ENDPOINT / FOUNDRY_MODEL | Optional project-backed framework runtime; also requires SDK/Entra login |
| GEMINI_API_KEY | Existing optional server-side Gemini key |
| MATCHMIND_BLOB_ACCOUNT_URL / MATCHMIND_BLOB_CONTAINER / MATCHMIND_RECORDINGS | Blob account/container and JSON recording-ID list |
| MATCHMIND_CACHE | /tmp/matchmind-artifacts, startup Blob snapshot cache |

```bash
.venv/bin/python -m unittest discover -s tests -t . -v
.venv/bin/python -m uvicorn src.serving.app:from_environment --factory --host 127.0.0.1 --port 8000 --no-access-log
# Browser: http://127.0.0.1:8000/matches/118575_clip/report
.venv/bin/python scripts/verify_service.py --local-only
.venv/bin/python -m scripts.demo_matchmind
.venv/bin/python -m src.query --recording outputs/analytics_118575_tactics --question 'Who was the fastest player?' --mode analyst

docker build -f Dockerfile.service -t matchmind-service .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/outputs:/app/outputs:ro" matchmind-service
.venv/bin/python scripts/verify_container.py

# Microsoft: configure AZURE_OPENAI_ENDPOINT/DEPLOYMENT/API_KEY in server environment first.
MATCHMIND_PROVIDER=microsoft .venv/bin/python -m uvicorn src.serving.app:from_environment --factory --host 127.0.0.1 --port 8000 --no-access-log
.venv/bin/python -m scripts.demo_matchmind --provider microsoft

.venv/bin/python -m scripts.refresh_report_ui
.venv/bin/python -m src.artifacts
.venv/bin/python -m src.fabric
```

### Analytical dataset, tests and remaining work

Fabric-ready CSV counts: Match **3**, Player **73**, Event **11,707**, Transfer **905**, TacticalState **60,510**, Evaluation **4**. schema.json defines types, primary keys, nullability and hashes. Match records retain source/configuration/limitations. Actor IDs and tracker IDs remain separate. Timestamps are recording-local seconds, never wall-clock timestamps. Evaluation rows remain development only. The importer verifies counts/keys and creates new Delta tables; it has not run against Fabric.

The previous product milestone added 40 tests covering store loading/corruption/path traversal/hash caching, deterministic Fabric schemas/identity/timing/counts, provider fact parity and outages, optional framework routing with a fake SDK, evidence propagation and rejected fabrication, recording-scoped follow-ups, readiness, body limits, sanitized logs and static deployment/container boundaries. Existing report tests execute offline and API browser-script paths in Node, including provider selection, contextual seeking and source-safe rendering.

Frozen development results are unchanged: transfers 706 TP / 161 FP / 388 FN, precision 81.430219%, recall 64.533821%, F1 72.004080%; shots 5 TP / 41 FP / 16 FN, precision 10.869565%, recall 23.809524%, F1 14.925373%. This product milestone reads preserved baseline artifacts and does not tune/recompute detectors. No second match is installed; cross-match generalization remains unknown. GSR remains primary; fallback projection disagreement remains 11.6831065 m mean, 10.7398110 m median, 24.9560484 m P95.

Remaining work: judge rehearsal of the frontend with the configured provider, optional SDK version resolution/pinning and live framework run; real Blob/Key Vault/Container Apps deployment, browser ingress authentication, media hosting and load/rate-limit verification; Fabric upload/import; authorized MCP connection. Scientific limits remain BAS-dependent 2D ball reconstruction, absent height/verified identities, heuristic possession/tactics/difficulty, full-half formation roster limitations and no independent causal evidence. See docs/microsoft_demo.md and deploy/azure/README.md for implementation choices and setup. No planned cloud capability is counted as live integration.

The current hardening adds 35 tests for explicit certifi verification (including absent/invalid SSL environment settings and injected sessions), categorized HTTP/TLS/network/timeout errors, malformed responses and secret-safe logs, deterministic fallback, replayed formation routing, intentional local paths and verification CLI behavior. output.txt is generated output, ignored and untracked with its local copy preserved; .env remains ignored/untracked. No Agent Framework live run, Container Apps deployment, Fabric cloud ingestion or MCP execution is newly claimed.

## Match Intelligence frontend — current implemented milestone

React/TypeScript/Vite now provides one clean analysis screen for `118575_clip`, using `apple-design.md` for system typography, restrained color, grouping, press feedback and accessibility. Video, team/ball pitch, possession owner, selected actor, timeline, tactical state and Ask jumps share one current timestamp. Samples use the preceding precomputed observation at 5 Hz without interpolation. Formation/pressure remain estimates, actor IDs remain identifiers, missing evidence stays unknown. Event selection includes source/ID and backend-categorized explanations. Ask supports the existing modes, providers, follow-ups, evidence, limitations, fallback state and jump-to-moment.

Architecture remains offline analytics → artifacts → FastAPI/closed tools → optional provider → frontend. New `GET /matches/{match_id}/view` returns a closed readonly presentation projection; event explain optionally accepts `with_evidence=true` while retaining its default contract. Existing Ask/player/media/report APIs are reused. Startup loads `review_frames.json` or safely parses precomputed JSON from older report bundles; no raw tracking/detection runs during requests. Future reports export the sample artifact and artifact stores allowlist it. The clip provides 1,200 samples, 22 actors, 481 canonical events and 1,200 tactical states.

Verification: **263/263 Python tests**, including 12 new review-contract tests; **20/20 frontend tests**; production build; **4/4 Chrome browser checks** against real local artifacts/media, with no console/page errors in the core demo. Browser tests cover missing media/state, simulated fallback, modes, unsupported requests and laptop/mobile layout. All browser model requests use Local. No secrets are sent to browser storage/bundles, and the dev proxy avoids broad CORS. Existing credentials/env names and deterministic analytics are preserved. No deployment/auth flow was added. See [frontend implementation, exact run/test commands and manual demo](frontend.md). Hosted authentication/media ingress and a Foundry-backed judge rehearsal remain next steps; scientific limitations above remain unchanged.

### Possession display update — 2026-10-15

Headline possession now uses confirmed completed-pass share, not frame-control time: team completed observable transfers / combined team completed observable transfers. The API reads canonical transfers.csv (works with older summaries); failed/intercepted/unresolved transfers and unconfirmed control are excluded. Zero completed transfers yields unavailable shares. Clip counts are 16 vs 13, displayed as 55.2% vs 44.8%. Instantaneous pitch ownership is unchanged. Verification: 265 Python tests, 21 frontend tests and production build passed for this update.

## One-command short-clip batch — 2026-10-15

Run `.venv/bin/python -m scripts.prepare_clips --run` from the repository root. It prepares 117092, 117093, 118575, 118576, 118577, 118578, 128057, 128058, 132831 and 132877 sequentially. Already registered, validated clip bundles with existing media are skipped. Missing dependencies are downloaded by exact filename with huggingface_hub; videos come exclusively from mot/clips, never full-half panorama video paths. Full-half GSR/ball annotation data is still required for synchronization. Each newly completed clip is registered only after processing/validation succeeds. Failures are recorded in outputs/clip_batch_status.json and can be retried by rerunning; known ready clips are preserved.

118575_h1 and 118575_h2 were removed from the default serving registry (their disk artifacts are retained). Restart the API and refresh React to remove them from the visible selector and discover newly registered clips. Pending clip configurations stay disabled. The batch has not been executed on all ten recordings during this change; no unprocessed clip is claimed working. Preview/config creation and existing-bundle checks were run without downloads. Verification: 308 backend tests and 32 frontend tests passed, including mocked exact-file download/processing/skip/failure tests. Existing analytics thresholds are unchanged.
