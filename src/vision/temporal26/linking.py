"""Offline dynamic-programming links of *real* visual candidates."""
from __future__ import annotations
import math
import numpy as np


def camera_translation(previous: np.ndarray | None, current: np.ndarray | None) -> tuple[float, float]:
    """Median matched-feature translation; unavailable motion is deliberately zero."""
    if previous is None or current is None or previous.shape != current.shape or previous.size == 0:
        return 0., 0.
    delta = np.asarray(current, float) - np.asarray(previous, float)
    median = np.median(delta, axis=0)
    return float(median[0]), float(median[1])


def link_candidates(layers: list[list[dict]], *, translations: list[tuple[float,float]] | None = None, maximum_gap: int = 3, gate_px: float = 90.) -> list[dict | None]:
    """Highest-score causal DAG path, with explicit gaps and camera compensation.

    It selects only candidates passed by the detector.  It never creates boxes;
    gap filling belongs to ``BallTrack.interpolate_short_gaps``.
    """
    translations = translations or [(0., 0.)] * max(0, len(layers) - 1)
    if len(translations) != max(0, len(layers) - 1):
        raise ValueError('One camera motion value per adjacent frame is required')
    nodes = []
    for frame, layer in enumerate(layers):
        for candidate in layer:
            center = candidate.get('center')
            if not isinstance(center, (list, tuple)) or len(center) != 2:
                continue
            reward = math.log(max(float(candidate.get('confidence', 0.001)), .001)) + 2.0
            best, parent = reward, None
            for prior in reversed(nodes):
                gap = frame - prior['frame']
                if gap > maximum_gap: break
                moved = np.asarray(prior['center'], float) + np.sum(np.asarray(translations[prior['frame']:frame], float), axis=0)
                distance = float(np.linalg.norm(np.asarray(center, float) - moved))
                if distance > gate_px * gap: continue
                score = prior['score'] + reward - distance / (gate_px * gap) - .15 * (gap - 1)
                if score > best: best, parent = score, prior
            nodes.append({'frame':frame,'candidate':candidate,'center':tuple(map(float,center)),'score':best,'parent':parent})
    if not nodes: return [None] * len(layers)
    best = max(nodes, key=lambda row: row['score']); result = [None] * len(layers)
    while best is not None:
        result[best['frame']] = best['candidate']; best = best['parent']
    return result
