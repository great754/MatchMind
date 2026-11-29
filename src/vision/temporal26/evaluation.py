"""Honest M26 metrics; predicted/interpolated locations never count as detections."""
from __future__ import annotations
import math
import numpy as np


def _distance(a, b): return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def frame_metrics(reference: list[dict], predictions: list[dict | None], *, tolerance_px: float) -> dict:
    if len(reference) != len(predictions) or tolerance_px <= 0: raise ValueError('Aligned frames and positive tolerance required')
    tp = fp = fn = 0; errors = []
    for truth, prediction in zip(reference, predictions):
        if truth.get('state') == 'uncertain': continue
        visible = truth.get('state') == 'visible'
        observed = prediction is not None and prediction.get('state', 'OBSERVED') == 'OBSERVED'
        if visible and observed and _distance(truth['center'], prediction['center']) <= tolerance_px:
            tp += 1; errors.append(_distance(truth['center'], prediction['center']))
        elif visible: fn += 1
        elif observed: fp += 1
    precision = tp / (tp + fp) if tp + fp else None; recall = tp / (tp + fn) if tp + fn else None
    return {'tp':tp,'fp':fp,'fn':fn,'precision':precision,'recall':recall,
            'f1':None if precision is None or recall is None or precision + recall == 0 else 2*precision*recall/(precision+recall),
            'mean_localization_error_px':float(np.mean(errors)) if errors else None,'metric_policy':'observed visual candidates only; predicted/interpolated points excluded'}


def tracking_metrics(points, reference_visible_frames: set[int]) -> dict:
    observed = {point.frame for point in points if point.state == 'OBSERVED'}
    supported = {point.frame for point in points if point.state in {'OBSERVED','PREDICTED','INTERPOLATED'}}
    ordered = sorted(observed); fragments = sum(1 for a,b in zip(ordered,ordered[1:]) if b > a + 1) + (1 if ordered else 0)
    return {'observed_coverage':len(observed & reference_visible_frames) / len(reference_visible_frames) if reference_visible_frames else None,
            'supported_coverage':len(supported & reference_visible_frames) / len(reference_visible_frames) if reference_visible_frames else None,
            'track_fragments':fragments,'observed_frames':len(observed),'predicted_frames':sum(p.state=='PREDICTED' for p in points),'interpolated_frames':sum(p.state=='INTERPOLATED' for p in points),'lost_frames':sum(p.state=='LOST' for p in points)}
