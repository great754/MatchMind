# M32 — Expanded Dataset Training and Ball Tracking Evaluation

## Live status — 2026-12-06

M32 has passed its data-integrity audit and high-resolution overfit gate. The
ImageNet-initialized and partition-compatible M30 960×540 configurations have
completed on local CPU.
Apple MPS is unavailable in this runtime.
No Gemini API worker is running. Cached Gemini proposals are retained but are
not labels and are not present in either experiment.

## Verified pre-training audit

| check | result |
| --- | --- |
| human annotation records before de-duplication | 483 |
| eligible training rows | 465 |
| visible / confirmed-absent rows | 421 / 44 |
| M31 human rows eligible | 159 |
| source recordings | 16, excluding protected Giroud |
| conflicting duplicate source-frame groups | 9 groups / 18 records withheld from training |
| exact duplicate images after exclusion | 0 |
| train / validation rows | 432 / 33 |
| shared temporal context frames across split | 0 |
| Gemini labels used | 0 |

The split holds complete clip IDs out of the opposite partition. It remains a
preliminary clip-disjoint result: several source-match identities are
unconfirmed, so it cannot establish independent match generalization.

## Coordinate-pipeline gate

The first mixed first-16 visible-row gate did not memorize reliably (best F1
0.476), so it is retained as a failed diagnostic rather than hidden. A second,
explicitly scoped 16-frame plumbing gate with eight M31 and eight legacy,
resolvable visible boxes passed after 50 epochs: precision 1.000, recall 1.000,
F1 1.000, mean native-pixel box IoU 0.740, and 4.06 native-pixel center error.
This validates letterboxing, target mapping and decoding only; it is not a
claim about small-ball or held-out performance.

## Completed ImageNet configuration

`full_960_imagenet_v1` stopped through its validation-based early-stop rule
after 24 epochs. Its selected checkpoint is epoch 11 (selection order: F1,
then IoU, then validation loss):

| metric | verified preliminary validation result |
| --- | --- |
| precision | 1.000 (20 TP, 0 FP) |
| recall | 0.6061 (13 FN) |
| F1 | 0.7547 |
| mean IoU, true positives | 0.4796 |
| mean center error | 3.31 native pixels |
| top-5 center recall | 0.6061 |
| inference speed | 9.98 FPS |
| elapsed training/evaluation time | 2,125.18 seconds |

This improves neither recall nor IoU enough to meet M32's 90% precision, 85%
recall/F1 and 65% IoU targets. It is therefore not promoted or served. The
33-row validation set is clip-disjoint only, not independent match evaluation.
The saved annotated validation video and loss curve are
`outputs/m32/full_960_imagenet_v1/annotated_validation.mp4` and
`outputs/m32/full_960_imagenet_v1/loss_curve.svg`.

## Completed M30-checkpoint fine-tuning configuration

```sh
The M30-initialized run selected its initial epoch-one checkpoint after 24
executed epochs (same selection order: F1, then IoU, then validation loss):

| metric | verified preliminary validation result |
| --- | --- |
| precision | 0.9583 (23 TP, 1 FP) |
| recall | 0.6970 (10 FN) |
| F1 | 0.8070 |
| mean IoU, true positives | 0.4925 |
| mean center error | 3.31 native pixels |
| top-5 center recall | 0.6970 |
| inference speed | 10.03 FPS |
| elapsed training/evaluation time | 1,929.00 seconds |

This is the better M32 configuration by F1 (+0.0523) and recall (+0.0909)
versus ImageNet initialization, but it still misses the 85% recall/F1 and 65%
IoU targets. It is not promoted or served. Its loss curve and validation video
are `outputs/m32/full_960_m30_finetune_v1/loss_curve.svg` and
`outputs/m32/full_960_m30_finetune_v1/annotated_validation.mp4`.

## Remaining evaluation

M32 still needs raw-versus-trajectory-linked full-clip rendering and measured
continuity/reacquisition evaluation wherever continuous ground truth exists.
No candidate may be exposed in the frontend until those results and a serving
integration review are complete.

## Tests run

`python -m unittest tests.test_cv_m30 tests.test_cv_m32` passed 5 tests.
The M32 checks verify human-only data, uncertain/Gemini/Giroud exclusion,
deduplication and a zero-overlap temporal split.
