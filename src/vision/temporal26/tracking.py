"""Image-space Kalman ball tracker with explicit provenance states.

It is intentionally conservative: a prediction is never turned into a visual
observation, and a long-loss reacquisition needs a new candidate rather than a
loosened Mahalanobis gate.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class TrackPoint:
    frame: int
    center: tuple[float, float]
    state: str  # OBSERVED, PREDICTED, INTERPOLATED, LOST
    confidence: float | None = None
    source_candidate: str | None = None
    support_frames: tuple[int, int] | None = None


def _inside(point: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    x, y, w, h = box
    return x <= point[0] <= x + w and y <= point[1] <= y + h


class BallTrack:
    """Constant-acceleration six-state filter in raw image pixels."""
    def __init__(self, *, gate_squared: float = 16.0, maximum_missing: int = 8, occlusion_missing: int = 16):
        self.gate_squared = float(gate_squared)
        self.maximum_missing = int(maximum_missing)
        self.occlusion_missing = int(occlusion_missing)
        if self.gate_squared <= 0 or self.maximum_missing < 0 or self.occlusion_missing < self.maximum_missing:
            raise ValueError('Invalid M26 tracking configuration')
        self.x: np.ndarray | None = None
        self.p: np.ndarray | None = None
        self.last_frame: int | None = None
        self.missing = 0
        self.points: list[TrackPoint] = []
        self.had_track = False

    def reset(self) -> None:
        self.x = self.p = None; self.last_frame = None; self.missing = 0

    def _predict(self, frame: int, camera_translation: tuple[float, float] = (0., 0.)) -> None:
        if self.x is None or self.last_frame is None:
            return
        dt = frame - self.last_frame
        if dt <= 0:
            raise ValueError('Frames must be strictly increasing')
        f = np.array([[1,0,dt,0,.5*dt*dt,0],[0,1,0,dt,0,.5*dt*dt],[0,0,1,0,dt,0],[0,0,0,1,0,dt],[0,0,0,0,1,0],[0,0,0,0,0,1]], float)
        q = max(1., dt) * np.diag([3.,3.,2.,2.,1.,1.])
        self.x = f @ self.x; self.x[:2] += np.asarray(camera_translation, float)
        self.p = f @ self.p @ f.T + q
        self.last_frame = frame

    def _innovation(self, center: tuple[float, float]) -> tuple[float, np.ndarray, np.ndarray]:
        assert self.x is not None and self.p is not None
        h = np.zeros((2, 6)); h[0, 0] = h[1, 1] = 1
        r = np.eye(2) * 9.
        residual = np.asarray(center, float) - h @ self.x
        covariance = h @ self.p @ h.T + r
        return float(residual @ np.linalg.solve(covariance, residual)), h, covariance

    def step(self, frame: int, candidates: list[dict], *, player_boxes: list[tuple[float,float,float,float]] = (), camera_translation: tuple[float,float] = (0.,0.)) -> TrackPoint:
        """Associate one current-frame candidate, or emit a bounded prediction.

        Candidate fields: ``center`` (x,y), optional ``confidence`` and ``id``.
        A visually strong candidate can reacquire a lost track outside the gate;
        this is an observed event with a ``REACQUIRED`` reason, never smoothing.
        """
        if self.last_frame is not None and frame <= self.last_frame:
            raise ValueError('Frames must be strictly increasing')
        self._predict(frame, camera_translation)
        parsed = []
        for i, candidate in enumerate(candidates):
            center = candidate.get('center')
            if not isinstance(center, (tuple, list)) or len(center) != 2 or not all(math.isfinite(float(v)) for v in center):
                continue
            parsed.append((candidate, (float(center[0]), float(center[1]))))
        chosen = None; innovation = math.inf
        if self.x is None:
            # An initial track may start from the detector's configured input.
            # After a declared loss, though, a weak isolated candidate must not
            # silently become a fresh ball track.
            minimum = .65 if self.had_track else 0.
            eligible = [row for row in parsed if float(row[0].get('confidence', 0.)) >= minimum]
            chosen = max(eligible, key=lambda row: float(row[0].get('confidence', 0.)), default=None)
        else:
            scored = [(self._innovation(center)[0], candidate, center) for candidate, center in parsed]
            allowed = [row for row in scored if row[0] <= self.gate_squared]
            if allowed:
                innovation, candidate, center = min(allowed, key=lambda row: (row[0], -float(row[1].get('confidence', 0.))))
                chosen = candidate, center
            elif self.missing >= self.maximum_missing:
                # New visual measurement permits reacquisition, but only at an
                # explicit strong confidence; no prediction supports it.
                strong = [row for row in parsed if float(row[0].get('confidence', 0.)) >= .65]
                chosen = max(strong, key=lambda row: float(row[0].get('confidence', 0.)), default=None)
        if chosen is not None:
            candidate, center = chosen
            if self.x is None or self.missing >= self.maximum_missing and innovation > self.gate_squared:
                self.x = np.array([center[0], center[1], 0., 0., 0., 0.]); self.p = np.diag([16.,16.,100.,100.,100.,100.])
            else:
                _, h, covariance = self._innovation(center); gain = self.p @ h.T @ np.linalg.inv(covariance)
                self.x += gain @ (np.asarray(center) - h @ self.x); self.p = (np.eye(6) - gain @ h) @ self.p
            self.last_frame = frame; self.missing = 0
            self.had_track = True
            point = TrackPoint(frame, tuple(self.x[:2]), 'OBSERVED', float(candidate.get('confidence', 0.)), str(candidate.get('id', 'candidate')))
        elif self.x is not None:
            self.missing += 1
            occluded = any(_inside(self.x[:2], box) for box in player_boxes)
            limit = self.occlusion_missing if occluded else self.maximum_missing
            if self.missing <= limit:
                point = TrackPoint(frame, tuple(self.x[:2]), 'PREDICTED')
            else:
                point = TrackPoint(frame, tuple(self.x[:2]), 'LOST')
                self.reset()
        else:
            self.last_frame = frame; point = TrackPoint(frame, (math.nan, math.nan), 'LOST')
        self.points.append(point)
        return point

    def interpolate_short_gaps(self, maximum_gap: int = 3) -> list[TrackPoint]:
        """Offline-only linear fills between two observed anchors, clearly marked."""
        output = list(self.points)
        observed = [i for i, point in enumerate(output) if point.state == 'OBSERVED']
        for left, right in zip(observed, observed[1:]):
            gap = right - left - 1
            if not 0 < gap <= maximum_gap or any(output[i].state != 'PREDICTED' for i in range(left + 1, right)):
                continue
            a, b = output[left], output[right]
            for i in range(left + 1, right):
                fraction = (i - left) / (right - left)
                center = tuple((1 - fraction) * np.asarray(a.center) + fraction * np.asarray(b.center))
                output[i] = TrackPoint(output[i].frame, center, 'INTERPOLATED', support_frames=(a.frame, b.frame))
        return output
