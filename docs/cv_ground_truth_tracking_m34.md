# M34 — Ground-truth ball tracking evaluation

## Review queue

Open [M34 ball-tracking review](http://127.0.0.1:5173/?review=m34) from the
M33 CV Lab. Start with **09:20–09:25 · pilot**, a 125-frame sequence. Draw a
tight box and select **Confirm visible ball**, or select **Ball absent** when
you can tell the ball is out of view and **Can't tell** when the footage is
ambiguous. Each decision saves and advances one frame. Previous frame lets
you correct a saved decision. Reloading resumes at the first unreviewed frame.

For interpolation, save two visible boxes at most 12 frames apart, then
return to a frame between them and select **Preview between saved boxes**.
Check the box against the frame before confirming. Development sequences also
offer optional model suggestions. The sealed sequence hides them. Source stills
are 1920×1080 JPEGs at the original frame clock. Use the video under the frame
controls for context.

| Sequence | Imported source range | Clip-local frames | Partition |
| --- | --- | --- | --- |
| 1 | 09:20–09:25 | 0–124 | Pilot |
| 2 | 07:28–07:40 | 60–184 | Development |
| 3 | 19:20–19:35 | 190–314 | Development |
| 4 | 16:36–16:46 | 80–204 | Sealed |
| 5 | 08:40–08:52 | 170–294 | Expansion |
| 6 | 09:32–09:39 | 45–169 | Expansion |
| 7 | 10:31–10:41 | 60–184 | Expansion |

The pilot plus sequences 2–4 form the first **500-frame** benchmark.
All seven five-second windows are prepared (**875 frames**). Sampled views
from the start, every second, and the final frame show broadcast gameplay
in each selected window. The 08:40 clip contains an earlier close-up, so
its review window starts later. The sampled windows cover wide play, camera
pans, fast movement and crowded attacks with potential ball occlusion.
[Contact sheet of the selected windows](../outputs/m34/review_v1/sequence_contact_sheet.jpg).

## Source identity and overlap

All seven sources were verified against their existing Azure-receipt hashes
and M33 frame clocks. M33 exported three checkpoints across the same 1,775
frames. The annotated exports and their read-only comparison remain accessible.

On-screen goal titles and match reports support these fixture identifications:

- 07:28 shows Anthony Martial against Cardiff City on 22 December 2018.
  [Premier League match report](https://www.premierleague.com/en/news/946994/match-summary).
- 08:40 shows Phil Foden against Nottingham Forest on 23 September 2023.
  [Premier League match report](https://www.premierleague.com/en/news/3694655).
- 16:36 shows Ruben Loftus-Cheek against Fulham on 2 December 2018.
  [Premier League match report](https://www.premierleague.com/en/news/928063).

The other four original fixtures remain unresolved. The two Arsenal-looking
sequences share similar footage and both stay on the development side. No
recording ID matched the M29–M32 source lists. Exact decoded-frame checks
found no matches against the union of 1,178 unique historical training or
validation context images across the prior and expanded manifests. Earlier
datasets include clips with unresolved fixture identity, and
re-encoding or an alternate edit can defeat exact matching. All seven windows
therefore carry diagnostic provenance. The sealed fixture is held out from
M34 parameter comparisons. Its dashboard unlocks when the first 500
decisions are saved, and only the frozen variants are reported there.

## Automated findings

An instrumented replay reproduced M33 states and available track centers for
all checkpoint/clip combinations. The evaluation uses the frozen model outputs
at 0.10, raw top-1, the actual causal Kalman association with separately marked
interpolation, and the saved camera-compensated offline linking path. The
offline path is a single best candidate chain per clip. A chain may leave
multiple legitimate portions untracked.

Tracker-state counts on the **375 pilot and development frames**, before
human review:

| Checkpoint | Observed | Predicted | Interpolated | Lost |
| --- | ---: | ---: | ---: | ---: |
| M30 baseline | 185 | 108 | 27 | 55 |
| M32 ImageNet | 46 | 19 | 1 | 309 |
| M32 fine-tuned | 160 | 100 | 24 | 91 |

The fine-tuned checkpoint emitted candidates on **76 of 91** lost frames.
On each of those 76 frames, all available candidates failed the 0.65
reacquisition confidence requirement. On the other 15 frames, the saved top-K
was empty at 0.10. Raising the detector threshold to 0.15 or 0.25 raised
the fine-tuned tracker’s lost count to 104 or 145. Resetting after four missed
frames instead of eight raised it to 156. Adding the saved optical-flow
translation proxy to the Kalman prediction left it at 91. These comparisons
measure tracker output, and M34 accuracy still awaits source labels.

Two cases to inspect in the fine-tuned diagnostic dashboard are pilot
source frame 19, where available candidates fall below the reacquisition
requirement, and sequence 2 source frame 105, where no candidate reached 0.10.
The dashboard shows each candidate's confidence, rejected/selected reason,
motion-gate distance where available, track state, and the human box after
review. Use **Next lost frame** or **Next reviewed miss** to locate similar cases.

## Scoring and M35 decision

On reviewed visible frames, detection matching uses center distance at
1% of source diagonal (22.03 px here). Review-confirmed absence can contribute
false positives. Uncertain and unreviewed frames are excluded from scoring
and break timing continuity. The dashboard and summary command compute
precision, recall, F1, native-pixel center error, oracle top-5 recall,
observed and inferred correct track coverage, wrong associations, visible
lost gaps and reacquisition delays after a previously correct lock.
Only actual candidate selections count as detections for precision and recall.
The oracle first checks visibility and whether any candidate matches, then
uses the selected candidate and prior verified lock to distinguish association
rejection from a trajectory loss. Reacquisition delay counts scorable visible
frames before lock resumes. Unresolved gaps have no measured delay.

As of preparation, there are **0 human decisions**. Precision, recall,
localization, oracle miss causes and correct-track continuity remain
unmeasured. The single provisional M35 priority is **reacquisition**. Test
whether several consecutive motion-consistent candidates can recover a lost
track, given the observed 76 confidence-gated frames. Confirm the priority
by checking whether the ball is among those candidates and measuring wrong
associations on the sealed sequence. If the human evidence shows those
candidates are wrong, the current counts do not support changing that gate.

## Reproduction and verification

```sh
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python -m scripts.prepare_m34_review
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python -m scripts.report_m34_review
/Users/greatabhieyighan/Library/Caches/TactiqAI/backend-m17/bin/python -m unittest tests.test_cv_m34 tests.test_cv_m30 tests.test_cv_m31 tests.test_cv_m32
scripts/start_backend_m23.sh
npm --prefix frontend run dev
```

Preparation writes `outputs/m34/review_v1` and refuses to overwrite an
existing review manifest. Human decisions are append-only revisions in each
sequence folder. The report aggregates within partitions. It omits accuracy
metrics when no frames are reviewed and holds back sealed results until the
first benchmark is complete.

Thirteen backend tests passed, including exact replay decisions, exclusion
of uncertain frames, durable idempotent saves, box bounds and sealed review.
The frontend production build passed. Chrome verified the seven sequence
entries, 21 diagnostic routes, source stills, sealed lock, native-coordinate
dragging, explicit interpolation confirmation and automatic save/advance.
Browser write tests used intercepted requests. The real queue remains empty.
[Review screenshot](../outputs/m34/review_v1/browser_review.png) ·
[Failure dashboard screenshot](../outputs/m34/review_v1/browser_dashboard.png).
