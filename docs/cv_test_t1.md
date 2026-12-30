# T1 · Computer Vision tracking, teams and possession

## Carrier search and offscreen player memory

The GitHub tag [t1-player-persistence-v1](https://github.com/great754/MatchMind/tree/t1-player-persistence-v1) marks the preceding export's code at `daa7b47`. The next pass used its existing 23 clips and 51-minute match. The detector weights stayed frozen.

* [Follow A11 at the right edge](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=1897.445&track=3904). Step past 31:37.44 or select **Player returns** to reach 31:44.14. Track 3904 has 334 missing frames between the two measurements. The linked selection and Ask retained #11 and 16.22 seconds visible before, during and after the gap.
* [Inspect the carrier search at 1:12.24](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=72.245&track=155). Yellow indicates a candidate supported by the image. [Southampton at 18.79 seconds](http://127.0.0.1:5173/computer-vision?clip=southampton&t=18.795&track=38) shows a dashed estimate when the search lacks visual support.

When a player leaves during a pan, T1 remembers the side and camera displacement. It reserves the number during supported exits for up to three seconds, then prefers keeping it free for up to six. Accepted links reserve their number through the entire gap. Within a continuous shot the new edge links require matching sides, kit and body appearance, compatible scale, previous position, and plausible motion. The nine-second maximum and competing-player checks still apply. A camera cut invalidates the screen side. A selected returning player's offscreen indicator marks the last side without drawing a fictitious box. Previously linked identities are preserved, including any earlier mistakes.

| Change from the tag | 23 short clips | Tottenham–Arsenal |
| --- | ---: | ---: |
| Linked returns | 29 → 31 | 442 → 493 |
| Number reused by another track within 3 s of a supported pan exit | 29 → 0 | 182 → 0 |
| Later reuses during the remaining hold | 13 → 3 | 75 → 43 |
| Numbered team boxes | 86,964 → 86,686 of 87,246 | 1,038,315 → 1,037,055 of 1,041,367 |
| Carrier search windows, counted in frames | 105 | 1,774 |
| Image-supported carrier candidates | 6 | 588 |
| New carrier estimates | 9 | 238 |
| Frames with a ball point including estimates, before contact filtering | 7,270 → 7,279 | 66,958 → 67,253 |

The new search uses repeated sightings within 0.36 seconds, a player-relative foot offset and a motion check. T1 examines saved detector candidates near that player and checks their pixels. For the match it also searches native pixels for a compact yellow core. It prefers image evidence over an estimate. An unsupported gap can follow the carrier for up to 0.36 seconds or 0.54 seconds with prior control, with camera translation damping foot jitter. A cut, missing carrier, competing player or conflicting release can end the search. New points do not seed further searches or establish passes, shots or controlled possession. Some visual candidates replace existing estimates, so the two rows of additions cannot be summed as new coverage.

**Limitations.** These are counts of model outputs. Human-verified player identity and ball accuracy remain unknown. The reservation policy leaves slightly more detections unnumbered when 11 slots are occupied. Six seconds of mandatory reservation left only 1,030,331 numbered match boxes in a trial. The release policy above retained all 493 linked returns with numbers. Previously saved shirt labels may change between exports. Track keys remain separate from these numbers.

**Diagnostic.** In non-overlapping windows of roughly 0.16 seconds, hide the ball and its candidates, retaining player detections and camera motion. On the frames where the fallback produced a point, compare it to the original detector center. Median error with camera translation alone versus the blended carrier estimate was 21.30 versus 9.55 pixels across 486 short-clip observations, and 3.85 versus 3.28 pixels across 1,540 match observations. The same footage informed tuning. This diagnostic cannot measure performance on genuinely invisible balls.

Verification passed for 138 Python tests, 19 browser tests, all 8,051 short-clip frames and the full match roster. The frontend built with a bundle-size warning. All 24 recordings were ready. The player overlay, Ask and the pitch share the same selection. The full match retained 142 estimated completed passes and two interceptions. The short clips retained all 56 estimated completions and two interceptions.

Run the commands below from the repository root using the T1 runtime. The first command upgrades existing exports, skipping completed recordings. It preserves the prior linked timelines in `outputs/t1/before-edge-retention`. The audit reads both versions. No videos, model weights or generated exports are part of the Git tag.

```sh
python -m scripts.retain_t1_players --publish
python -m scripts.check_t1_memory
python -m scripts.verify_t1_library
python -m scripts.check_t1_fusion
python -m unittest tests/test*t1*.py tests/test_unified_match.py tests/test_output_archive.py
cd frontend
npm run build
node node_modules/@playwright/test/cli.js test --config playwright.t1.config.ts --reporter=line
```

## Earlier player numbers through occlusion and camera movement

[Watch the Giroud crossing at 13.25 s](http://127.0.0.1:5173/computer-vision?clip=giroud&t=13.25&track=62) or [follow #19 in Tottenham–Arsenal at 3:08](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=188.205&track=463). Ask returned the same player and stats at Giroud frames 331 and 357 and at match frames 9,410 and 9,487. The URL carries an internal track key. The overlay uses 11 numbers per team. A number can be reused after an unrelated track ends. These numbers are estimates and may differ from actual shirt numbers.

T1 now scores returns up to 3.5 seconds using normalized previous position (50%), path prediction from both ends (32%) and masked body appearance from the existing M10 encoder (18%), with separate time, size and ambiguity checks. Within a shot, the previous foot position moves with the camera. Across a cut, the comparison requires pitch coordinates and appearance. Longer gaps retain stricter checks. An additional pass checks for brief changes on a continuous path, including measured fragments between missed frames. It can correct a few boxes without joining the entire histories of two players. Local repairs stop at shot and page boundaries. No new player detections are created.

### Checks on exported recordings

The diagnostic flags an immediate change of display number between isolated same-team detections of similar height. The previous and next feet must be each other's nearest match after camera compensation, within 0.2 body heights, with no competing detection within 0.4. This measures visible flicker under specific conditions. It can miss swaps in crowds and can flag genuine changes.

| Recording | Flags before | Flags after |
| --- | ---: | ---: |
| Giroud | 20 | 5 |
| Southampton | 4 | 0 |
| Team Goal | 2 | 0 |
| All 23 short clips | 55 | 12 |
| Tottenham–Arsenal | 293 | 244 |

The short clips have 13 internal handoffs in this check, 12 of which change the displayed number. Their 133 local reassignments and 29 linked returns leave 998 internal tracks. Full-match returns increased from 386 to 442, including 169 across breaks, 70 near the image edge and 203 across other gaps. The match has 418 local box reassignments, 5,395 tracks and 33,774 estimated positions. Every linked match return has a number. Numbered team detections total 1,038,315 of 1,041,367 in the match and 86,964 of 87,246 in the short clips. The roster check found no simultaneous duplicate numbers. The match retains 142 estimated completed passes, two interceptions and eight shot candidates. Southampton and Team Goal each retain nine estimated completions and zero interceptions.

### Simulated interruptions

The 139 comparison windows use separate pages from the 72 development windows in the same match. The reference comes from uninterrupted tracker IDs. No human-verified identity accuracy or independent-match generalization is established.

| Hidden interval | Continuous references | Previous scoring | Position-weighted scoring |
| --- | ---: | ---: | ---: |
| 1 second | 446 | 284 | 303 |
| 3 seconds | 301 | 110 | 165 |
| 5 seconds | 174 | 38 | 38 |
| Total | 921 | 432 (46.9%) | 506 (54.9%) |

Both methods produced 11 conflicts involving continuous references. Including fragmented references, agreements increased from 651 to 808 and disagreements from 59 to 71. A separate relaxed five-second experiment increased recovery from 38 to 48 but raised continuous-reference conflicts from two to five. It was rejected. In a separate check, an artificial ID replaced one uninterrupted player's ID for 1, 5 or 15 frames in each of 1,070 windows. The local repair recovered 865 full fragments, including 334 of 535 with both boundary detections removed. No injected fragment went to a different reference. This test measures recovery from known disruptions and cannot certify real player identities.

### Reproduction

Use the T1 runtime and local exports. The upgrade skips completed timelines and keeps prior linked exports in `outputs/t1/before-position-retention`. The comparison also needs the original unlinked `outputs/t1/before-retention` timeline and frozen M10 weights. The switches and interruptions commands use local tracking data alone. The comparison used cached features from the same encoder. Verified 133 Python tests, 17 browser tests, 24 ready recordings, HTTP 200 for health and readiness, and HTTP 206 for match playback.

```sh
python -m scripts.retain_t1_players --publish
python -m scripts.check_t1_retention --switches
python -m scripts.check_t1_retention --interruptions
python -m scripts.check_t1_retention --step 1 --comparison-pages
python -m scripts.verify_t1_library
python -m scripts.check_t1_fusion
python -m unittest tests/test*t1*.py tests/test_unified_match.py tests/test_output_archive.py
cd frontend
node node_modules/@playwright/test/cli.js test --config playwright.t1.config.ts --reporter=line
```

## Earlier player retention across camera breaks and pans

The counts and example selections below refer to the previous export. Use the links above for the current roster.

[Follow Team B #13 at 3:08.20](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=188.205&track=381). Use **Last sighting** and **Player returns**. The first pair jumps between frames 9,410 and 9,487. The next pair spans frames 9,645 to 9,753. The pitch, player panel and Ask use the same linked track. The URL uses the internal key 381.

[Inspect the play at 1:22.14](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=82.145). All 13 team-classified players in frame 4107 have different numbers. [Chrome capture](../outputs/t1/numbered-match.png). [Follow Team A #1 through a newly linked return](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=188.205&track=446). Local Ask reported the same player and 17.04 seconds of visibility at frames 9410 and 9487.

**Eleven numbers per team.** Team A uses 1–11 and Team B uses 12–22. The previous nine-second reservation blocked incoming players even when the departing track never returned. The exporter now assigns numbers to the entire linked timeline, including inferred positions and gaps. Tracks that overlap or take opposite ends of a pass must use different numbers. Other tracks can reuse a free number. Selection, Ask and statistics follow the underlying track. A team letter alone marks an unresolved assignment, including excess detections. GK marks an estimated goalkeeper. Numbers are tracking labels. Actual identities and shirt numbers remain unverified.

The full-match viewer refreshes the roster on open and focus. Short clips use the summary from the loaded timeline. The overlay waits for video seeking to finish.

| Verified export | Previous numbered team boxes | Current numbered team boxes |
| --- | ---: | ---: |
| Tottenham–Arsenal | 880,132 / 1,041,367 (84.52%) | 1,038,329 / 1,041,367 (99.71%) |
| 23 short clips | 81,894 / 87,246 (93.87%) | 86,964 / 87,246 (99.68%) |

These counts exclude Unknown and Other. The check found zero simultaneous duplicate numbers and zero assignments to the opposing team. The full match retains all 1,298,297 measured boxes, 34,187 estimated positions, 142 estimated completed passes, two interceptions and eight shot candidates. The short clips have 56 estimated completions including nine each for Southampton and Team Goal.

**Return matching.** T1 searches up to nine seconds after a disappearance. The frozen M10 Soccer-ReID encoder compares several head-masked body crops. At a camera break the tracker compares pitch positions and integrates velocities from both sides of the gap for up to 2.5 seconds. It keeps clear reciprocal matches first, then solves competing pairings together with the option to leave a track unmatched. It checks how much the best assignment would change if each proposed link were forbidden. Ambiguous pairings can stay separate. No new observations are created across a camera break.

The previously retained match had 354 links including 112 across camera breaks or filtered spans. The second pass added 32 links including 29 across breaks. All 386 linked returns now have numbers. Of these, 141 span breaks, 61 occur near the edge of view and 184 cover other gaps. The 5,468 remaining internal fragments are separate selection keys. The short clips retain 14 links. Camera breaks include filtered spans and do not always represent actual edits.

**Development check.** The same 72 windows from this match were used to compare the previous and updated methods. All players were hidden for one, three or five seconds and given new IDs on return. Reference IDs came from the uninterrupted tracker. Human identity accuracy on real cuts remains unknown.

| Simulated absence | Continuous tracks | Rejoined before | Rejoined now |
| --- | ---: | ---: | ---: |
| 1 s | 185 | 75 | 84 |
| 3 s | 148 | 42 | 51 |
| 5 s | 111 | 13 | 16 |
| Total | 444 | 130 | 151 |

One link conflicted with a continuous track under each method. Including fragmented tracks, agreement rose from 207 to 247 links and disagreements rose from 30 to 38. Longer gaps and similar teammates still need human review.

**Reproduction.** Run from the repository root with the T1 runtime. The restore command is only needed if the 2.5 MB M10 checkpoint is archived. The retained-export upgrade preserves prior outputs under `outputs/t1/before-joint-retention` and skips completed upgrades. The benchmark uses the original unlinked timeline in `outputs/t1/before-retention`. The number refresh is optional for regenerating overlays. Verification passed for all 23 short movies across 8,051 frames, the full-match index and pages, 130 Python tests, 17 Chrome tests and the frontend build. The build retained a bundle-size warning. All 24 recordings were ready through the frontend proxy, health and readiness returned 200, and the video range request returned 206.

```sh
python -m scripts.archive_outputs_to_azure --restore eeb778c92cd42033c68a9e2d064cd5e4774ec2ba22101ea3a48c0833b71d9070 ml/soccer_reid_m10/run_moderate/epoch_06.pth
python -m scripts.retain_t1_players --publish
python -m scripts.check_t1_retention --step 3 --start 0
python -m scripts.verify_t1_library
python -m scripts.check_t1_fusion
python -m unittest tests/test*t1*.py tests/test_unified_match.py tests/test_output_archive.py
cd frontend
npm run build
node node_modules/@playwright/test/cli.js test --config playwright.t1.config.ts --reporter=line
```

## Motion-guided recovery and pass review

[Open the passage at 7:59](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=479). Open **Completed passes** to follow the transfer between red shirts at frames 23,961–24,001. The pitch projection helps distinguish a pass away from the camera from short movement on screen. The tracker found contact evidence on 18 of 41 frames. The middle of this pass is still uncertain.

| Tottenham–Arsenal, same 86,722 gameplay frames | Earlier clean run | Current replay |
| --- | ---: | ---: |
| M32 detections selected by T1 | 39,815 | 39,815 |
| Optical recoveries | 14,579 | 19,368 |
| Ball coverage excluding estimates | 62.72% | 68.24% |
| Coverage including estimates | 76.15% | 77.21% |
| Frames with usable contact evidence | 54,128 | 58,701 |
| Player control | 373.22 s | 432.56 s |
| Estimated completions | 129 | 142 |
| Team A / B | 69 / 60 | 68 / 74 |
| Estimated interceptions | 1 | 2 |

The 4,789 added recoveries include 3,148 from searching native pixels between sightings. The search checks a compact bright centre against its surroundings and measures agreement with neighbouring positions after camera motion compensation. The other recoveries use existing colour components. Only windows with independent detector agreement on ball colour enable these searches. Predicted points alone cannot establish a pass. The detector weights are unchanged.

For passes into depth, T1 checks separate players, sustained control before and after, motion in pitch coordinates and intermediate evidence along the flight. It withholds completions on ambiguous ID changes and on abrupt changes of velocity near an opposing player. An intermediate run counted 147 completions. Reviewing source frames identified a challenge around 56,530 and a possible fragmented dribble near 109,839. The current run excludes both. There are three completions crossing page boundaries. Eight shot candidates remain. These counts can include replays.

**Limits of verification.** Masking 2,515 selected detector fixes across 223 continuous windows recovered 2,361 positions, 2,323 within five pixels of the held-out centres. Median disagreement among recoveries was 1.42 pixels. This checks consistency on easy, already-visible runs. No independently labelled long-match precision or recall is available. Replaying the transfer logic on 23 frozen short exports changed the total from 55 to 56, retaining nine each for Southampton and Team Goal. Only two of seven reviewed completions matched both endpoints within 0.25 s in either run. The short exports remain unchanged in the viewer. Further evaluation needs consecutive human-reviewed contacts, passes and non-passes on other matches.

**Checks.** 120 Python tests and 15 Chrome tests passed, as did the frontend build. All 24 CV recordings reported ready and the clean video returned HTTP 206. Use the commands below with the existing source and caches. The comparison directory must be new. Only `fusion` is served.

```sh
python -m scripts.t1_rebuild_match --name motion_comparison
python -m scripts.check_t1_gaps
python -m scripts.check_t1_fusion
python -m unittest tests/test*t1*.py tests/test_unified_match.py tests/test_output_archive.py
```

The earlier clean-source numbers below describe the prior export.

## Clean-source transfer analysis · 29 December 2026

[Watch the passage at 8 minutes](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=480). Choose **Completed passes**, then either team. Select a time to inspect the release and reception. Ask uses the same events and player sightings. Unknown attempts prevent a reliable completion percentage.

The old long-match input was the diagnostic MP4 from `run_full_cv`. That file already contained detector boxes and tracking circles. The viewer now uses the verified original Azure video and overlays a single analysis. The frozen M32 peak file was produced on the original video. T1 reuses those peaks, the earlier player boxes and camera fits. No detector training or changes to SoccerTrack were involved.

| Measure | Previous unified run | Clean-source run |
| --- | ---: | ---: |
| Gameplay frames | 86,722 | 86,722 |
| Primary and recovered ball positions before contact filtering | 42,990 | 54,394 |
| Coverage without estimates | 49.57% | 62.72% |
| Coverage including inferred positions | 70.88% | 76.15% |
| Direct player control | 230.52 s | 373.22 s |
| Estimated completed passes | 54 | 129 |
| Completions across processing boundaries | 0 | 3 |
| Track fragments | 6,053 | 5,854 |
| Frames with a pitch fit | 83,783 | 83,783 |

T1 links candidates after camera motion compensation. It enables fluorescent colour evidence only when at least 60% of 12 or more strong in-play detector peaks agree with it. This passed in 81 of 87 windows. The detector supplied 39,815 selected positions and optical recovery supplied 14,579. Interpolations and forecasts are separate. They cannot establish possession or a transfer. The combined total is coverage, not a measure of correct localization.

Shared context on either side of each page allows transfers to cross storage boundaries. A reception belongs to exactly one page. A short transfer must show distinct players and ball proximity at both ends. A brief ID change can be corrected between consistent sightings of a single player when no competing box is nearby. This changed 3,976 frames. Camera cuts and prolonged occlusion still fragment players.

**Review evidence.** A visual spot check of short transfers found dribbles and a loose-ball challenge counted as passes at frames 22,801, 37,900 and 145,732. The final checks reject those examples. The sequence around 8 minutes still contains a partly hidden short transfer near frame 23,960 without enough measured flight to count it. Replaying possession on the 23 frozen short timelines retained 55 completions and two interceptions. Southampton and Team Goal retained nine completions each. Only two of seven source-reviewed passes matched both timestamps within 0.25 seconds before and after. The short replay checks transfer logic only. It does not validate the colour scan on other matches. Long-match pass accuracy and the identity of players across cuts remain unverified. Independent continuous annotations across broadcasts are needed to measure generalization.

Team A had 69 estimated completions and 185.62 seconds of control. Team B had 60 and 187.60 seconds. One transfer was classified as intercepted. Of the 129 completions, 102 lacked a previous completion with both endpoints within 15 frames. The new run also dropped or retimed some previous events. The absolute count change cannot establish precision or recall.

**Shot limitations.** A strict colour check left two shots and rejected visible airborne finishes. Allowing a sustained image trajectory into the goal mouth retained eight shot candidates including six possible goals. The corner delivery at frame 19,198 is excluded. The shooter is unresolved at 19,342 and 140,243 where the proposed kit conflicted with the goalkeeper. Replays can still duplicate events. Requiring evidence in at least 60% of the frames for a sustained airborne exception removed a false shot at 69,889 where the ball was still being carried. Do not read these totals as a score.

**Verification.** 110 Python tests, 15 Chrome tests and the frontend build passed. The API returned ready with 16 recordings, and the match video served a byte range with HTTP 206. The builder verified unique IDs per frame and direct control at both transfer endpoints.

**Reproduction.** Run from the project root in the existing CV environment with Azure read access. Keep the frozen `unified` pages and `outputs/full_cv/tottenham_arsenal_long/frames.jsonl`. The first two commands resume cached work. The builder refuses to overwrite a completed directory. Use `--name comparison_run` for a separate replay. Only the directory named `fusion` is served.

```sh
python -m scripts.t1_clean_scan
python -m scripts.t1_match_visual
python -m scripts.t1_rebuild_match
python -m scripts.check_t1_fusion
python -m unittest tests/test*t1*.py tests/test_unified_match.py
npm --prefix frontend run build
cd frontend
node node_modules/@playwright/test/cli.js test --config playwright.t1.config.ts --reporter=line
```

## Previous unified Tottenham v Arsenal viewer · 29 December 2026

[Watch the original recording](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=480). The original video clock covers all 154,954 frames. The API serves nearby overlay pages on demand. Ask uses the match-wide event and sighting index. Select a box or pitch marker to restrict answers to one linked track.

Run `python -m scripts.unify_t1_match` once after the enhanced run. The builder requires all 87 enhanced exports and publishes to a new `unified` directory. It preserves the source files and refuses to overwrite an existing populated export. The viewer hides the old annotated download because it carries earlier tracking IDs.

Across adjacent frames T1 checks team, goalkeeper role, height and foot position and declines competing matches. It joined 423 tracks across processing boundaries. The remaining 6,053 IDs represent fragments. Tracking after camera cuts, kit attribution and event accuracy need independent review. Events crossing processing boundaries can still be missed. Only 230.52 seconds had assigned control. The 54 completions and 19 shot candidates are estimates.

Checked all 87 pages for frame alignment, unique IDs per frame, sighting totals and pass senders. The build, 15 Chrome tests and 56 targeted Python tests passed.

## Historical section analysis · 28 December 2026

[Open 07:50.60–08:20.60](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&section=tottenham_arsenal_long_023530). Select a pass, click a player and ask for stats. Chrome verified those interactions. This first section had 1,489 mapped frames out of 1,500, with 273 estimated fits, one estimated completion and 245 frames of direct control. These counts measure model output. Accuracy needs independent review.

The full source remains available under **Full match · tracking only**. The analysis menu contains all 87 published gameplay sections. Of 154,954 source frames, 86,722 passed the gameplay filter. The completed run reuses cached detections and runs pitch calibration, camera motion, kit assignment, identity recovery, trajectory recovery, possession, transfers and shot analysis. The enhanced M32 scan completed for all 87 sections. The section index reports 87 of 87 ready.

Sections last up to 30 seconds. Boundaries prefer filtered frames. Team letters, player IDs and Ask answers are local to each section. A pass crossing a boundary may be missed. The totals cover published sections only. Adjacent sections can play in sequence when no player is selected. Match time follows the source video. The annotated download inside the analysis panel covers the selected section.

From the project root on the Mac, check progress or resume a stopped job with the existing CV runtime. Keep the laptop plugged in and open. The lock prevents duplicate workers. A low disk guard stops the job below 3 GB free. Check the log for failed sections and rerun to retry them.

```sh
tail -f outputs/t1/library/tottenham_arsenal_long/analytics.log
caffeinate -i "$HOME/Library/Caches/TactiqAI/backend-m17/bin/python" -u -m scripts.analyze_t1_match >> outputs/t1/library/tottenham_arsenal_long/analytics.log 2>&1
```

## Ask TactiqAI and ball recovery · 28 December 2026

Open [Southampton at 20.43 s](http://127.0.0.1:5173/computer-vision?clip=southampton&t=20.43). Select **#16** on the pitch or in the video. Ask **Show their shots** below the controls to watch the build-up and finish. Select another player to change focus, or **Clear focus** to ask about the team or clip. The viewer shows one answer at a time. Jumps between release and reception or shot and finish keep the selected player.

The authorized `POST /cv/t1/{recording}/assistant` route checks the export, source hash, current frame and track. The existing SoccerTrack question planner interprets requests. T1 resolves the answer and replay frames from that clip's evidence. Questions about completed passes, receptions, interceptions, direct control, shots, possible goals and ball coverage work across the 23 short clips. Track IDs are anonymous and local to a clip. Events are model estimates. Local interpretation is the default. Cloud interpretation under **Assistant settings** was not exercised.

### Measured change

| Measure | Previous export | Current export |
|---|---:|---:|
| Giroud detector boxes before contact filtering | 247/450 (54.89%) | 317/450 (70.44%) |
| Giroud positions including estimates | 277/450 (61.56%) | 389/450 (86.44%) |
| Giroud selected centers matching reviewed visible balls | 11/31 | 25/31 |
| Short-clip detector boxes before contact filtering | 6,269/7,827 (80.09%) | 6,398/7,827 (81.74%) |
| Short-clip positions including estimates | 7,068/7,827 (90.30%) | 7,270/7,827 (92.88%) |
| Short-clip boxes selected after contact filtering | 6,102 | 6,249 |
| Reviewed visible balls matched after selection | 372/420 (88.57%) | 387/420 (92.14%) |
| Correct selections among detections on reviewed frames | 372/388 (95.88%) | 387/403 (96.03%) |

T1 ran the frozen M32 detector on 1,275 three-frame windows at 1920×1080, targeting losses of approximately 0.45 seconds or longer within a camera shot. It compared candidates across scans, checked their shape and motion relative to the pitch, and rejected stationary marks and likely shoes. Of 129 additional detections across seven clips, 75 came directly from the new scan. Detector coverage held steady on the other 16. No labels entered inference. The same weights and 98,317 player boxes were retained.

Inspect [Giroud frame 320](http://127.0.0.1:5173/computer-vision?clip=giroud&t=12.8) with human boxes enabled. The high-resolution scan recovered the center. The predicted box is smaller than the reference. This check measures center distance within 1% of the image diagonal. It cannot establish box overlap or continuous tracking quality. The 437 sparse reviewed frames mix development, training and validation sources. Giroud remained excluded from training and was used for development checks.

Of 33 visible misses, 17 lacked a nearby candidate in any saved scan. The other 16 had a nearby candidate that the selection process missed. All six Giroud misses lacked a matching candidate, at zero-based frames [191–194](http://127.0.0.1:5173/computer-vision?clip=giroud&t=7.64), [240](http://127.0.0.1:5173/computer-vision?clip=giroud&t=9.6) and [432](http://127.0.0.1:5173/computer-vision?clip=giroud&t=17.28). Two of those frames had a selection in the wrong place. Prioritize small-ball candidate recall there and evaluate on independent sequences.

The refreshed library has 55 completed passes, two interceptions, 22 shots, 21 possible goals and 2,501 direct-control frames. Each is an estimate. Southampton and Team Goal still show nine Team B passes and zero interceptions apiece. The [long match](http://127.0.0.1:5173/computer-vision?clip=tottenham_arsenal_long&t=480) has a separate verified timeline covering 154,954 frames and 1,298,297 player boxes. Its 7,825 tracks include fragments. Ask supports sightings and ball coverage there. Pitch maps and event statistics are unavailable for that export.

### Reproduce the ball and assistant checks

Use the existing CV Python environment with the prepared clips, previews, detector weights and camera caches. The report alone reads saved tracks without regenerating videos.

```sh
python -m scripts.rescan_t1_ball --wide
python -m scripts.publish_t1_library --refresh-ball
python -m scripts.verify_t1_library
python -m scripts.verify_t1_library --ball-report
python -m unittest tests.test_t1_continuity tests.test_t1_teams tests.test_t1_temporal tests.test_t1_occlusion tests.test_t1_camera tests.test_t1_pitch tests.test_cv_t1_library tests.test_cv_t1 tests.test_analytics tests.test_t1_multiview tests.test_t1_ask tests.test_assistant_m18
```

For a completed long export with its original source and both MP4s, `python -m scripts.prepare_t1_long --refresh-summary` verifies the export and indexes sightings without repeating inference. Run `scripts/start_backend_m23.sh` and, from a separate terminal in `frontend`, `npm run dev`. With the app running, use these checks from `frontend`.

```sh
npm run build
npm test -- --maxWorkers=3
node node_modules/@playwright/test/cli.js test --config playwright.t1.config.ts --reporter=line
```

All 23 short exports verified. Local player queries succeeded for all 23 through the frontend proxy. The browser also returned long-match sightings at 8:00. Python passed 173 checks with one optional source-video skip. All 191 frontend unit tests and 14 Chrome tests passed. The build succeeded with a main bundle warning above 500 kB. The original Azure-backed recording list matched before and after the backend restart.

## Earlier possession, transfers and finishing run · 28 December 2026

Open [Southampton](http://127.0.0.1:5173/computer-vision?clip=southampton&t=20.43) or [Team Goal](http://127.0.0.1:5173/computer-vision?clip=team_goal&t=19.09). In **Clip stats**, select a pass to see its release, then use the video badge to see the reception. Select **Shot candidate** to see the release and **Finish** to see the end of the flight. The gold outline follows the estimated posts. The gold diamond is an image-space flight hypothesis and can disagree with the ball detector. Select a player for their individual totals.

Both clips match the supplied counts of nine passes by Team B and zero interceptions. The final Southampton transfer runs from frame 584 to 612. B16 receives the pass and the shot candidate runs from 612 to 623. Team Goal ends with B22 to B21 at 459–477 and a shot candidate from 477 to 485. Times and frame indices are local to the extracted clips. The team letters and numbers are anonymous.

### What changed across the 23 short clips

| Measure | Saved 27 December run | Refreshed |
|---|---:|---:|
| Estimated completed passes | 28 | 52 |
| Estimated interceptions | 21 | 2 |
| Shot candidates | 12 | 22 |
| Clips with a shot candidate | 10 | 22 |
| Shot candidates with a shooter assigned | 3 | 20 |
| Frames credited to a player in control | 2,561 | 2,437 |
| Team A/B control frames without a numbered slot | 35 | 10 |
| Linked player returns | 32 | 35 |
| Internal player tracks across clips | 1,046 | 1,043 |

These are output counts. Matching two user-provided counts does not establish event accuracy. Team Goal and Southampton were used for development. The other clips lack complete event-level references. The new visual check flagged 21 possible goals. It cannot establish goal-line depth, distinguish every cross from a shot or reliably resolve saves. [09:32–09:39](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_09_32_09_39&t=6.96) cuts off with the attacker still approaching goal. No shot or goal was awarded there. In [05:23–05:36](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_05_23_05_36&t=12.2), T1 detects a shot but the video ends before the ball reaches the line. The [08:40–08:52 clip](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_08_40_08_52) shows a cutback and a later shot. T1 now counts only the later attempt.

- **Control and passes.** T1 combines mapped SoccerTrack-style control with camera-adjusted ball movement and player-height-scaled foot contacts. It checks whether the ball separated from both players, handles one-touch redirects and tests motion across short occlusions. Seven completed passes used a touch reception. The event buttons show the observed frame count and longest gap. Some long passes have substantial gaps. For instance, the first Southampton pass has observations on 35 of 63 frames. Inferred points cannot establish contact. A likely player appears in amber and confirmed control in green. The viewer clears the owner during flight.
- **Interceptions.** Require reliable team evidence, a controlled departure, sustained control by the opponent and a distinct flight through open space. A challenge, split kit identity or momentary deflection is insufficient. The two remaining candidates are frames 261–297 of M28 03:33–03:55 and frames 219–268 of M33 19:20–19:35. This conservative rule can miss quick interceptions.
- **Shot evidence.** The offline pass checks pairs of posts and a crossbar over nearby frames. It links moving brightness peaks and selected detector boxes in a camera-stabilized view. It can also test sparse optical evidence following a measured kick or use a measured pitch approach when posts are obscured. It rejects duplicate attempts, competing control and pass overlap. Only a path reaching the estimated mouth in the image can flag a possible goal. Predictions never enter the detector reference checks.
- **Following the finish.** When a shot disappears against the net or advertising, T1 looks for a moving white or yellow object aligned with the incoming path in at least three frames. It compensates for camera movement and stops at cuts or another event. For an attempt identified on the pitch, a second post fit can also corroborate a ball already observed inside the goal mouth. The extra checks raised possible goals from 14 to 21 and rejected one cutback. See [Giroud at frame 434](http://127.0.0.1:5173/computer-vision?clip=giroud&t=17.36). The extra points appear only in the shot overlay. They do not create possession.
- **Penalty marks.** The filter requires a discontinuous jump or recurring lock and a stable multi-frame cluster near the mapped penalty spot. It protects continuous arrivals, departures and restarts. It excluded 59 frames across two clips, including [this sequence at 14 s](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_01_05_01_21&t=14). This depends on a usable camera fit.
- **Player identity.** A second matching pass predicts forward and backward from the last known feet, accounting for camera movement and the movement of nearby players. It rejects close ties, overlapping identities, cuts and incompatible kits or appearances. The 11 slots per side give priority to supported participants. A label such as A~24 is a temporary track with a distinct selection target. There are still 5,804 unnumbered Team A/B boxes, down from 5,842. No real-world identity or shirt number is implied.

For all 52 pass estimates, the displayed carrier agreed with the recorded sender and receiver on the two endpoint frames. No carrier was shown during any of the 22 shot flights or on the 59 filtered mark frames. These checks establish consistency between the displayed state and the event records.

The run preserved all 98,317 measured player boxes, raw and recovered detector outputs, and pitch maps. The original detector and recovery pipeline returned 6,269 boxes across 7,827 eligible frames. The contact filter selected 6,102 boxes, including 272 alternatives. On 437 eligible frames with mixed development labels, 372 of 420 visible balls matched within 1% of the image diagonal after selection, compared with 369 before selection. Both returned 388 boxes on that sample. These are ball-center checks only. During simulated 0.4 s player gaps, 5,443 of 5,590 were reconstructed with median foot error of 0.0484 player heights. Real crossing errors require player identity labels.

### Current per-clip estimates after ball recovery

| Open clip | A passes | B passes | Interceptions | Shots | Possible goals | Mark frames excluded |
|---|---:|---:|---:|---:|---:|---:|
| [test_match](http://127.0.0.1:5173/computer-vision?clip=test_match) | 6 | 0 | 0 | 1 | 1 | 0 |
| [team_goal](http://127.0.0.1:5173/computer-vision?clip=team_goal) | 0 | 9 | 0 | 1 | 1 | 0 |
| [giroud](http://127.0.0.1:5173/computer-vision?clip=giroud) | 2 | 0 | 0 | 1 | 1 | 0 |
| [southampton](http://127.0.0.1:5173/computer-vision?clip=southampton) | 0 | 9 | 0 | 1 | 1 | 0 |
| [m26_youtube_01_22_01_35](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_01_22_01_35) | 0 | 4 | 0 | 1 | 1 | 0 |
| [m26_youtube_02_10_02_20](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_02_10_02_20) | 0 | 1 | 0 | 1 | 1 | 0 |
| [m26_youtube_02_34_02_46](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_02_34_02_46) | 0 | 1 | 0 | 1 | 1 | 0 |
| [m26_youtube_04_06_04_15](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_04_06_04_15) | 0 | 0 | 0 | 1 | 1 | 0 |
| [m26_youtube_07_00_07_10](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_07_00_07_10) | 3 | 0 | 0 | 1 | 1 | 0 |
| [m26_youtube_04_56_05_10](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_04_56_05_10) | 2 | 0 | 0 | 1 | 1 | 0 |
| [m28_youtube_01_05_01_21](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_01_05_01_21) | 2 | 0 | 0 | 1 | 1 | 37 |
| [m28_youtube_02_03_02_16](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_02_03_02_16) | 0 | 0 | 0 | 1 | 1 | 0 |
| [m28_youtube_02_51_03_05](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_02_51_03_05) | 0 | 0 | 0 | 1 | 1 | 0 |
| [m28_youtube_03_33_03_55](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_03_33_03_55) | 1 | 1 | 1 | 1 | 1 | 0 |
| [m28_youtube_04_24_04_43](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_04_24_04_43) | 3 | 0 | 0 | 1 | 1 | 22 |
| [m28_youtube_05_23_05_36](http://127.0.0.1:5173/computer-vision?clip=m28_youtube_05_23_05_36) | 0 | 0 | 0 | 1 | 0 | 0 |
| [youtube_aQds7_Drif0_07_28_07_40](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_07_28_07_40) | 0 | 3 | 0 | 1 | 1 | 0 |
| [youtube_aQds7_Drif0_08_40_08_52](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_08_40_08_52) | 1 | 0 | 0 | 1 | 1 | 0 |
| [youtube_aQds7_Drif0_09_20_09_25](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_09_20_09_25) | 0 | 1 | 0 | 1 | 1 | 0 |
| [youtube_aQds7_Drif0_09_32_09_39](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_09_32_09_39) | 0 | 1 | 0 | 0 | 0 | 0 |
| [youtube_aQds7_Drif0_10_31_10_41](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_10_31_10_41) | 0 | 3 | 0 | 1 | 1 | 0 |
| [youtube_aQds7_Drif0_16_36_16_46](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_16_36_16_46) | 0 | 0 | 0 | 1 | 1 | 0 |
| [youtube_aQds7_Drif0_19_20_19_35](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_19_20_19_35) | 2 | 0 | 1 | 1 | 1 | 0 |

### Reproduce

From the repository root with the existing CV Python environment, FFmpeg, local previews, camera caches and T1 tracks available, run the following commands.

```sh
python -m scripts.publish_t1_library --refresh-possession
python -m scripts.verify_t1_library
python -m scripts.check_t1_continuity
python -m unittest tests.test_t1_continuity tests.test_t1_teams tests.test_t1_temporal tests.test_t1_occlusion tests.test_t1_camera tests.test_t1_pitch tests.test_cv_t1_library tests.test_cv_t1 tests.test_analytics tests.test_t1_multiview
cd frontend
npm run build
npm test -- --run --maxWorkers=3
node node_modules/@playwright/test/cli.js test --config playwright.t1.config.ts
```

The browser suite uses the local app on port 5173. T1 serves each clip's timeline and annotated video from `outputs/t1/library/<clip>/tracks.json` and `tracking.mp4`. The catalog reads the refreshed `ready.json`. There were no uploads, weight changes or changes to pre-annotated SoccerTrack analytics. The separate Tottenham recording was excluded from the short-clip results. Its older summary has since been replaced with the verified player timeline.

Python passed 125 tests. The optional SoccerTrack alignment test skipped because its local video was absent. The frontend build, 191 unit tests and 13 Chrome checks passed, including seeking and HTTP range downloads on all 23 short clips. Ruff passed on the edited Python modules. The build retains a warning about a JavaScript chunk above 500 kB.

The next useful check is an independent review of release and receipt frames, saved shots, crosses and challenged recoveries, including negative examples. The diagnostic counts above should not be used as accuracy scores.


## T1 multi-view ball search and tracking · 27 December 2026

All 23 short Computer Vision clips were reprocessed locally. Both the timeline and annotated MP4 were regenerated. This run kept the frozen M32 fine-tuned detector inside T1 and used the existing player detections. It did not retrain weights, run Gemini, change SoccerTrack analytics or process the separate long match.

### Where to look

- [Test Match at 19.2 s](http://127.0.0.1:5173/computer-vision?clip=test_match&t=19.2) — click A1, then step through frame index 469. A dashed ring marks the inferred foot position on the video and pitch. **Go to next sighting** returns to the observed box at 470. Frame indices here are zero-based.
- [Giroud at 5.08 s](http://127.0.0.1:5173/computer-vision?clip=giroud&t=5.08) — the reverse pass recovered the ball at 127. Use the detection checks to compare it with the human box.
- [Southampton at 7.58 s](http://127.0.0.1:5173/computer-vision?clip=southampton&t=7.58) — inspect the new estimated pass from 227 to 259. The detector has boxes in 26 of 33 frames. The longest gap is five frames, about 0.17 s at 29.97 fps.
- [Camera refit at 0.96 s](http://127.0.0.1:5173/computer-vision?clip=m26_youtube_04_06_04_15&t=0.96) — enable **Pitch lines** to check the fit. The formerly unmapped run from 8 to 40 now has three direct landmark fits and motion support.

### Measured changes

The comparison uses the same 8,051 frames, including 7,827 gameplay frames. Coverage describes output availability. Detection accuracy requires a reference.

| Metric | Previous T1 | Updated T1 |
|---|---:|---:|
| Original detector selections | 5,370 | 5,370 |
| Recovered detector boxes | 784 | 899 |
| With a detector box | 6,154 (78.63%) | 6,269 (80.09%) |
| Inferred ball only | 844 | 799 |
| Any ball position | 6,998 (89.41%) | 7,068 (90.30%) |
| Ball lost | 829 | 759 |
| Pitch mapped | 7,740 (98.89%) | 7,813 (99.82%) |
| Estimated camera poses within mapped frames | 1,585 | 1,651 |
| Motion-adjusted map changes over 3 m | 10 | 0 |
| Marking residual over 2.5 m | 12 of 484 | 9 of 489 |
| Player detection boxes | 98,317 | 98,317 |
| Player positions estimated separately | 0 | 2,807 |
| Team boxes with a roster number | 81,445 of 87,246 | 81,404 of 87,246 |
| Controlled frames | 2,503 | 2,561 |
| Completed / intercepted transfer estimates | 27 / 22 | 28 / 21 |
| Shot candidates | 12 | 12 |

**Ball search.** The M32 model ran on Apple MPS over 2,417 mirrored reverse-time windows and 2,307 local zoom windows. The zoom uses a half-width, half-height native crop at the same location across three frames. Search centres use nearby original detections and pan. The reverse pass maps detections back to native coordinates. Both searches check the shot boundary, motion corridor, nearby kit, pitch bounds and compact bright image support. The viewer identifies 83 extra boxes from zoom and 32 from reverse inference. A sparse velocity fit can tolerate two missing observations if at least four additional points fit tightly and primary support exists. Estimates cannot seed new detections. Offline search uses future frames.

**Human checks.** Of 437 sparse gameplay references, 420 have visible balls. Correct centres within 1% of the native image diagonal increased from 367 to 369, with 388 detections after the change. The two additional matches were Giroud 127 and Southampton 247. Across all recoveries 17 of 21 reviewed frames matched. Across estimates only 9 of 19 matched. Giroud still has just 11 of 31 visible references matched and 173 gameplay frames without a position. These mixed development samples include previously used footage and give limited evidence about unseen matches.

**Pitch.** Eight additional direct fits passed multiple camera starts, held-out marking pixels, projection agreement and field checks. Longer stretches of missing optical flow require agreement from both directions and tracked players supporting the pan. The smoother reprojects a field grid through measured camera steps, pins landmark frames and preserves marking support. It adjusted 166 poses. Across 7,658 comparable adjacent pairs, no median projection change at detected feet exceeded 3 m after allowing for optical motion. A smooth map can still be displaced. Fourteen frames remain unmapped, nine in Southampton and five in M28 03:33–03:55. On simulated half-second camera outages the median disagreement with the existing fit was 0.243 m over 432 paired windows. The one-second result was 0.301 m over 160 windows. These checks share camera data with the pipeline.

**Players.** The recovery step compares forward and backward foot motion in metres when pitch and appearance support it. Two new returns were linked and two former links were declined. The totals remain 32 predicted returns, 210 linked fragments and 1,046 internal tracks. The viewer still assigns at most 11 numbers per team per short clip. It displays the selected player's estimated foot position for supported gaps of up to 0.96 s. Estimated feet are excluded from detections, team voting and possession. When hiding 0.4 s of boxes on continuous tracks, 5,443 of 5,590 gaps received a bridge. Median error on these reconstructions was 0.0484 player heights, compared with 0.2066 holding the last foot still and 0.2590 applying pan alone. This measures reconstruction against withheld tracker boxes on known IDs. Identity-switch accuracy is unmeasured.

**Passes.** A transfer requires observed endpoints, separation from the previous player, ball travel and a supported reception. A single longer obstruction requires independently consistent ball motion on both sides. An interception at M28 02:51–03:05 frames 224–238 was rejected by the separation check. The player and ball estimates provide context only. Event totals have no continuous human verification. Prioritize manual review of the long Giroud losses, crossing identities and changed transfer endpoints before adjusting thresholds.

### Reproduce from the local caches

Use the prepared short-clip library, native previews, frozen weights, camera caches and existing forward scans. The second-scale command reuses its cache. Per-clip results live under `outputs/t1/library/<clip>/` in `tracks.json`, `tracking.mp4` and `ready.json`. Candidate caches are `ball-rescan.json`, `ball-reverse.json` and `ball-local.json`.

```sh
PYTHON="$HOME/Library/Caches/TactiqAI/backend-m17/bin/python"
"$PYTHON" -m scripts.rescan_t1_ball
"$PYTHON" -m scripts.rescan_t1_ball --reverse
"$PYTHON" -m scripts.rescan_t1_ball --local
"$PYTHON" -m scripts.publish_t1_library --refresh-occlusions
"$PYTHON" -m scripts.verify_t1_library
"$PYTHON" -m scripts.check_t1_continuity
"$PYTHON" -m scripts.check_t1_camera
"$PYTHON" -m scripts.check_t1_occlusions
"$PYTHON" -m unittest tests.test_t1_continuity tests.test_t1_teams tests.test_t1_temporal tests.test_t1_occlusion tests.test_t1_camera tests.test_t1_pitch tests.test_cv_t1_library tests.test_cv_t1 tests.test_analytics tests.test_t1_multiview
cd frontend
npm run build
npm test -- --run --maxWorkers=3
node node_modules/@playwright/test/cli.js test --config playwright.t1.config.ts
```

The verifier decoded 8,051 frames in each video set and replayed possession. Recomputing all 23 cached timelines reproduced the same JSON values. The targeted Python suite passed 113 tests and skipped one optional local source-video check. The frontend built, 191 frontend tests and 10 Chrome tests passed, and Ruff passed on the edited Python files. The browser tests use the local API and Vite servers.

## Recovering missing players and limiting roster numbers · 23 December 2026

[Follow #1 in Test Match](http://127.0.0.1:5173/computer-vision?clip=test_match&t=19.2). Select A1, then use **Rejoined after 1 missed frame** to replay the return. Source tracks 39 and 102 are linked across missing frame 469. The selection stays active while the player is out of view. [Watch #19 in Team Goal](http://127.0.0.1:5173/computer-vision?clip=team_goal&t=4.8). After the defender crosses the ball carrier, T1 reconnects the runner at frame 131. This removes the false pass at frames 124–138. Indices are zero-based.

The offline pass compares unmatched starts only with earlier paths that ended at least one missing frame ago. It estimates motion from several pan-corrected positions on each side, checks team, player height and appearance, and rejects close alternatives. A gap longer than one second requires appearance and pitch support. The maximum interval between measurements is three seconds. T1 inserts no boxes during the gap. Existing crossing repair and fragment linking still run.

The short-clip roster reserves #1–11 for Team A and #12–22 for Team B. Longer paths with sustained kit evidence take priority. Numbers are fixed within each processed clip and do not identify real shirt numbers. The video, pitch, player selection, possession, passes and MP4 use the same mapping. A question mark means an unassigned track. Other people remain separate. The original detector key is `source_id`, the linked track key is `id`, and `roster_number` is nullable. Event keys refer to tracks and the viewer resolves them through `summary.roster`. Earlier reports use internal track numbers.

| Verified result | Test Match | All 23 short clips |
|---|---:|---:|
| Internal tracks before → after | 88 → 85 | 1,078 → 1,046 |
| Additional predicted returns | 3 | 32 |
| Team-classified boxes with a roster number | 3,479 / 3,861 | 81,445 / 87,246 (93.35%) |
| Roster numbers | 22 | 13–22 per clip |

All 98,317 source boxes, primary and recovered ball detections and pitch maps were preserved. Completed passes changed from 28 to 27. The roster limit does not prove there were 22 unique people. Unresolved returns may still fragment a player, and similar teammates can be confused. Continuous identity accuracy remains unmeasured. The separate full-match ball run was excluded.

Rebuild from cached T1 tracks with `"$PYTHON" -m scripts.publish_t1_library --refresh-stats`, then run `"$PYTHON" -m scripts.verify_t1_library` using the runtime below. Both video sets decoded for all 8,051 frames each. Checks covered unique roster numbers, kit consistency, actual gaps and possession replay. Python passed 103 tests with one skip. All 191 frontend tests and nine Chrome tests passed. The build passed with a bundle-size warning.

## Same-team crossings, ball recovery and pitch coverage · 23 December 2026

[Watch the Giroud crossing from 15.9 s](http://127.0.0.1:5173/computer-vision?clip=giroud&t=15.9) at 0.25× speed. In zero-based frame 398, #38 is left of #63. At frame 425, #38 is to the right. The old paths exchanged people as a box disappeared. The revised tracker follows the runners through one visually inspected crossing around frame 410. It leaves missing detections empty. The numbers are anonymous clip IDs and can be reassigned when paths are rebuilt.

| 23 short clips · 7,827 gameplay frames | Before | After |
|---|---:|---:|
| Original M32 selections | 5,370 | 5,370 |
| Recovered detector boxes | 759 | 784 |
| Ball coverage with detector boxes | 78.31% | 78.63% |
| Additional inferred positions | 763 | 844 |
| Coverage including estimates | 88.05% | 89.41% |
| Ball still lost | 935 | 829 |
| Mapped pitch frames | 7,593 (97.01%) | 7,740 (98.89%) |

**Identity.** For teammates close together or missing briefly, T1 compares their relative foot motion on separated frames up to 0.48 seconds before and after the encounter. Relative positions cancel shared pan. A switch requires both motion fits to prefer it. Clear differences in appearance that support the existing IDs veto a change. Competing changes in a crowd are left unresolved. The library retained all 98,317 source boxes and original tracker IDs, with 178 fragment links and one new same-team correction. There is no continuous identity reference for a library-wide switch rate.

**Ball.** The second check searches a narrow path between image measurements at the two existing detector scales. Extra weak peaks need compact bright image evidence. Shape, local grass, shirt and pitch checks reduce confusion with socks, numbers and flags seen during inspection. The check favors white and yellow balls and can reject blurred or airborne balls. The tracker uses field motion for interpolation and can project a stable reacquisition backward up to 0.16 seconds. These 73 backward estimates are labelled in the viewer. Estimates cannot create direct possession. Control was assigned on 2,503 frames, with 28 completed and 22 intercepted transfers.

**Pitch.** When camera paths disagree, T1 checks painted lines and arcs against both projections. It accepts a clear winner with nearby, consistent support. All previous mapped frames were preserved. Of 7,740 maps, 1,585 are estimates. [Inspect the 19:20–19:35 clip at 7.44 seconds](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_19_20_19_35&t=7.44). Its 57 missing frames now have estimates. Across the library, 87 frames still lack a camera fit.

**Checks and limits.** A second processing pass reproduced the 23 timelines. The verifier decoded both sets of 8,051 frames and replayed possession. Of the existing sparse checks, 15 of 19 recovered boxes and 10 of 20 estimates were within 1% of the image diagonal of a human centre. None of the 25 extra detector boxes had a human reference. These clips informed development. Coverage alone cannot establish accuracy. Continuous review of occlusions, crowded crossings and pitch alignment is still needed. The full-match ball-only job and SoccerTrack data are separate.

The Python suite passed 101 tests with one skip. All 191 frontend tests passed with three workers after a timeout on the first run. Eight Chrome tests passed. The frontend build passed with a bundle-size warning. Run from the project root with the local previews, camera caches and candidate files present.

```sh
PYTHON="$HOME/Library/Caches/TactiqAI/backend-m17/bin/python"
"$PYTHON" -m scripts.publish_t1_library --refresh-occlusions
"$PYTHON" -m scripts.verify_t1_library
"$PYTHON" -m scripts.check_t1_camera
"$PYTHON" -m scripts.check_t1_occlusions
"$PYTHON" -m unittest tests.test_t1_continuity tests.test_t1_teams tests.test_t1_temporal tests.test_t1_occlusion tests.test_t1_camera tests.test_t1_pitch tests.test_cv_t1_library tests.test_cv_t1 tests.test_analytics
npm --prefix frontend run build
npm --prefix frontend test -- --run --maxWorkers=3
(cd frontend && node_modules/.bin/playwright test --config playwright.t1.config.ts)
```

## Earlier T1 runs

Run on the local `test/t1` branch with the existing M32 fine-tuned checkpoint. No training, cloud writes, Gemini calls or changes to the serving pipeline.

[Watch all 541 frames](../outputs/t1/tracking.mp4) · [Six annotated stills](../outputs/t1/inspection.jpg) · [Native frame data](../outputs/t1/tracks.json) · [Sparse label checks](../outputs/t1/development_check.json)

## Teams and SoccerTrack possession · 19 December 2026

[Open the 14-second example](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_19_20_19_35&t=14). In source frame 350, displayed as frame 351, the five detected claret outfield players are A3, A27, A40, A43 and A44. The five detected white outfield players are B6, B7, B8, B36 and B47. The blue goalkeeper and black-clad official are both marked Other. Some people at the edge or on the ground have no box. The result covers existing player detections only.

The previous nine-frame shirt vote classified two of these claret shirts as white and two as unknown. The new offline pass samples separated views, masks grass, skips overlapping torsos and combines LAB color distributions, HSV histograms and shorts. It learns two recurring kit groups per clip. Coral and blue identify the two groups in the video, pitch map and annotated download. The small swatches in the key show estimated shirt colors. A and B are local to each clip. Other marks a distinct kit and Unknown denotes weak or conflicting evidence. Neither is assigned to a side. Five consistent views within a second on each side of a persistent kit change allow the tracker to separate the evidence and leave a crossing unresolved. The displayed IDs can still switch people.

Across 23 clips the pass assigned 46,006 boxes to Team A and 41,240 to Team B. It left 9,713 as Other and 1,358 as Unknown. There were 42 track IDs with sustained kit changes. These counts describe assignments. The visual check and browser regression on the example do not establish accuracy across matches.

### Player continuity, individual possession and passes · 19 December 2026

[Watch #13 pass to #22](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_19_20_19_35&t=5.2). Click the event in **Clip stats** to seek to release. Click the badge at the bottom of the video to switch between release and reception. Select a player in the video or pitch to see seconds on the ball, passes completed, attempts and receptions. **Next possession** jumps to the next control spell.

| All 23 short clips | Prior T1 | Refreshed T1 |
|---|---:|---:|
| Clip-local IDs | 1,205 | 1,078 |
| IDs lasting three observations or fewer | 278 | 245 |
| IDs assigned both team kits | 42 | 0 |
| Gameplay frames with direct control | 1,117 / 7,827 (14.3%) | 2,450 / 7,827 (31.3%) |
| Clips with direct control | 21 | 22 |
| Detected completed passes | 6 | 28 |
| Clips with a completion | 6 | 14 |
| Opposing receptions | 1 | 22 |
| Shot candidates | 18 | 12 |

These are event counts and coverage. They do not measure correctness. The shot detector still requires independent flight, so assigning more frames to control also changes the shot count. The 23 clips lack continuous human identity, possession and pass labels. Long absences, same-kit crossings, bad camera fits and missed ball detections can still cause errors. The M26 04:06–04:15 clip has no assigned control.

**Player IDs.** T1 keeps the original tracker number in `source_id`. The offline pass separates conflicting kit runs and large jumps, aligns the boundaries of reciprocal kit swaps, then links non-overlapping fragments with a global assignment. It checks forward and backward motion after pan correction, kit, size, appearance and competing assignments. It joined 178 fragments. The program enforces unique IDs per frame and prevents a path from having both team labels. These checks cannot detect a swap between two teammates. A new ID is possible when the gap exceeds 1.6 seconds or the match is ambiguous.

- In the 19:20–19:35 example, #12 stays on Team A and #14 on Team B at frames 24 and 200. The ambiguous kit frames at the crossing stay unclassified. [At 14 s](http://127.0.0.1:5173/computer-vision?clip=youtube_aQds7_Drif0_19_20_19_35&t=14), #44 has control. [Browser capture](../outputs/t1/team-separation.png).
- In [Test Match](http://127.0.0.1:5173/computer-vision?clip=test_match&t=3.4), the red number 10 had source IDs 18, 32 and 39 over frames 81–87. Correcting the spurious pan and linking those detections keeps the displayed ID at #39 and removes a false pass.

**Control.** T1 checks for the same closest player in three of four frames using the distance to the feet scaled by player height, separation from other players, relative motion and nearby primary detector support. This offline check credits the supported frames of a short run. It provided 2,076 frames. The existing five-frame pitch-based check provided 374 more. The video and pitch show control in green. Amber suggests a candidate or inferred owner. Inferred ball locations and the prior controller retained in the historical attribution field cannot add control time. Possession percentages divide assigned control time between teams. The example has 4.04 seconds for A and 1.00 second for B.

**Passing.** A pass attempt starts with control and requires independent, measured ball travel to a different player. The system checks the camera-adjusted path and can use pitch travel for foreshortened passes. Sustained reception or a close touch with a measured slowdown or redirection can qualify. A teammate completes the pass and an opponent intercepts it. A brief touch without sustained control requires an uninterrupted five-frame ball window. Three provisional single-touch events showed unreliable boot detections or gaps on inspection. The final run accepted no isolated touches. The one-touch branch has synthetic test coverage only. Of 50 detected attempts, 28 reached teammates and 22 reached opponents. Pass share uses only completions. The #13 to #22 example spans frame indices 130–144, or 5.20–5.76 s. The model cannot establish the passer's intent.

**Verification.** All 23 annotated downloads and timelines were regenerated. The verifier decoded 8,051 frames per set of videos and checked player IDs, control and transfer endpoints. Repeating identity assignment and possession produced identical timeline data. All 98,317 player boxes retained their source IDs. The ball observations, recovery boxes, pitch fits and reference labels were unchanged. The Python suite passed 91 tests and skipped one optional local SoccerTrack source check. All 191 frontend tests and seven Chrome tests passed. The build passed with the existing bundle-size warning.

Run these commands from the repository root to refresh stats and overlays from cached, mapped tracks. Use `--refresh-teams` instead of `--refresh-stats` to relearn the kit groups too.

```sh
PYTHON="$HOME/Library/Caches/TactiqAI/backend-m17/bin/python"
"$PYTHON" -m scripts.publish_t1_library --refresh-stats
"$PYTHON" -m scripts.verify_t1_library
"$PYTHON" -m unittest tests.test_t1_continuity tests.test_t1_teams tests.test_t1_temporal tests.test_t1_occlusion tests.test_t1_camera tests.test_t1_pitch tests.test_cv_t1_library tests.test_cv_t1 tests.test_analytics
npm --prefix frontend run build
npm --prefix frontend test -- --run
(cd frontend && node_modules/.bin/playwright test --config playwright.t1.config.ts)
```

## Ball and pitch coverage · 19 December 2026

[Open Computer Vision](http://127.0.0.1:5173/computer-vision?clip=test_match). **Next recovery** jumps to an image-supported detection recovered from a gap. **Next estimate** jumps to an inferred location. Green marks original detections, yellow marks recoveries and a dashed cyan ring marks estimates. On Test Match, displayed frame 189 shows the ball inferred near player 39. Frame 376 now has a higher-resolution detection where the previous version had an estimate. The annotated MP4s and timelines are local in `outputs/t1/library/<id>/`.

| Coverage across 7,827 eligible frames | Previous | Current |
| --- | ---: | ---: |
| Pitch map | 7,238 (92.47%) | 7,593 (97.01%) |
| Ball with detector evidence | 5,370 (68.61%) | 6,129 (78.31%) |
| Ball including estimates | 5,502 (70.30%) | 6,892 (88.05%) |

**Pitch.** All 7,238 previous fits were preserved. The second pass added 295 frames using extended camera motion and 60 using pan corroborated by player tracks. It starts at an existing camera fit, compares forward and backward projections on the occupied part of the pitch and fades the influence of distant anchors. Beyond four seconds, up to six seconds, it requires touchline support. Cuts, contradictory fits and insufficient support still leave 234 blank frames. Fifteen clips have a map on every gameplay frame. Camera drift remains possible. In simulated one-second gaps, 160 of 162 windows yielded a projection. The median disagreement with withheld camera fits was 0.301 m versus 4.105 m holding the view still. These are comparisons to the existing pipeline, with no independent survey of the pitch.

**Ball.** The frozen M32 checkpoint rescanned 2,457 missed frames on Apple MPS at 1280 × 720 using the existing local previews. A recovery requires nearby visual support and a motion path to an original observation. Of 759 recovered boxes, 667 came from the higher-resolution pass and 92 from the original 960 × 540 candidates. The original detection, ownership, 40-frame streak, player IDs and human labels were unchanged. Of 208 eligible one-frame gaps with detections on both sides, 145 yielded a box, 45 an estimate and 18 remained open. The other five single-frame gaps were at boundaries.

The 763 estimates include 335 interpolations, 167 short predictions from recent ball motion, 147 following the same player at both ends of the gap, 84 following the ball into a player's lower body and 30 from prior close control. The tracker uses up to 0.24 s of motion history, compensates for camera pan and caps free prediction at 0.20 s. Interpolation can use a future observation up to 0.52 s of missing footage away, or 0.88 s with the same player near both endpoints. Overlap with one player box flagged 533 possible occlusions. This cannot establish actual visibility or possession. Estimates never become anchor observations. Long losses still affect Giroud especially.

**Quality checks.** On the 437 existing sparse references, 420 had a visible ball. Correct visual matches rose from 352 to 367, with precision moving from 352/367 (95.91%) to 367/386 (95.08%) and recall from 352/420 (83.81%) to 367/420 (87.38%). The center tolerance is 1% of the image diagonal. Of the newly located frames with references, 15/19 recovered boxes and 9/18 estimates matched. The labels include training and development footage. They cannot establish accuracy on unseen matches. When 0.20 s of existing detections were hidden, the tracker covered the entire window in 579/663 cases. Median endpoint error against those withheld detector outputs was 0.72% of the diagonal versus 2.03% holding still.

### Reproduce from the existing local library

Run these from the project root with the frozen M32 weights, camera caches and FFmpeg available. The rescan reuses per-clip results when the source, preview hash, model, resolution and list of missed frames match.

```sh
PYTHON="$HOME/Library/Caches/TactiqAI/backend-m17/bin/python"
"$PYTHON" -m scripts.prepare_t1_pitch
"$PYTHON" -m scripts.rescan_t1_ball
"$PYTHON" -m scripts.publish_t1_library --refresh-occlusions
"$PYTHON" -m scripts.verify_t1_library
"$PYTHON" -m scripts.check_t1_camera
"$PYTHON" -m scripts.check_t1_occlusions
"$PYTHON" -m unittest tests.test_t1_temporal tests.test_t1_occlusion tests.test_t1_camera tests.test_t1_pitch tests.test_cv_t1_library tests.test_cv_t1
npm --prefix frontend run build
npm --prefix frontend test -- --run
(cd frontend && node_modules/.bin/playwright test --config playwright.t1.config.ts)
```

Verified 8,051 video frames across the 23 previews and their matching annotated downloads. All 38 Python tests, 191 frontend tests and five live browser tests passed. The build passed with the existing bundle-size warning.

| Clip | Gameplay | Mapped | Visual detections | With estimates |
| --- | ---: | ---: | ---: | ---: |
| test_match | 538 | 100.00% | 90.52% | 94.61% |
| team_goal | 500 | 100.00% | 81.20% | 93.20% |
| giroud | 450 | 100.00% | 51.11% | 55.78% |
| southampton | 660 | 97.88% | 73.48% | 84.09% |
| m26_youtube_01_22_01_35 | 307 | 100.00% | 86.32% | 97.39% |
| m26_youtube_02_10_02_20 | 248 | 100.00% | 69.76% | 77.42% |
| m26_youtube_02_34_02_46 | 298 | 100.00% | 83.89% | 92.95% |
| m26_youtube_04_06_04_15 | 180 | 81.67% | 59.44% | 76.67% |
| m26_youtube_07_00_07_10 | 217 | 100.00% | 77.42% | 83.41% |
| m26_youtube_04_56_05_10 | 336 | 92.26% | 63.99% | 80.95% |
| m28_youtube_01_05_01_21 | 400 | 92.25% | 93.00% | 99.75% |
| m28_youtube_02_03_02_16 | 304 | 100.00% | 83.88% | 97.70% |
| m28_youtube_02_51_03_05 | 340 | 100.00% | 93.82% | 98.24% |
| m28_youtube_03_33_03_55 | 550 | 94.00% | 76.73% | 87.09% |
| m28_youtube_04_24_04_43 | 475 | 95.16% | 77.47% | 90.74% |
| m28_youtube_05_23_05_36 | 311 | 100.00% | 79.10% | 91.64% |
| youtube_aQds7_Drif0_07_28_07_40 | 300 | 94.33% | 76.33% | 90.67% |
| youtube_aQds7_Drif0_08_40_08_52 | 238 | 100.00% | 77.31% | 85.71% |
| youtube_aQds7_Drif0_09_20_09_25 | 125 | 100.00% | 89.60% | 94.40% |
| youtube_aQds7_Drif0_09_32_09_39 | 175 | 100.00% | 62.29% | 68.57% |
| youtube_aQds7_Drif0_10_31_10_41 | 250 | 100.00% | 89.20% | 98.00% |
| youtube_aQds7_Drif0_16_36_16_46 | 250 | 100.00% | 86.80% | 95.60% |
| youtube_aQds7_Drif0_19_20_19_35 | 375 | 84.80% | 76.53% | 87.73% |

## Previous version · short ball occlusions

Open [Test Match](http://127.0.0.1:5173/computer-vision?clip=test_match) and choose **Next estimate**. The dashed cyan ring shows a possible ball location. Green indicates a detector observation. In the previous version, the tracker followed player 68 for one missed frame around 15.64 seconds. The regenerated videos are local at `outputs/t1/library/<id>/tracking.mp4`.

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
