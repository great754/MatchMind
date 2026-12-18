"""Offline T1 experiment. Never publishes player identities or possession."""

from collections import Counter, defaultdict, deque
from math import dist

import numpy as np

from src.vision.world.schema import Detection
from src.vision.world.tracking import ShortTermTracker


def shirt_votes(shirt, preset):
    """Count pixels from the upper torso. Hue uses OpenCV's 0..179 scale."""
    if preset not in ("test_match", "clasico", "colors"):
        raise ValueError("Unknown kit preset")
    counts = Counter()
    total = sum(n for _, _, _, n in shirt)
    for h, s, v, n in shirt:
        red = (h >= 160 or h < 10) and s >= 80 and v >= 48
        if preset == "colors":
            # Most clips have no fixture or kit metadata. Describe the shirt,
            # never infer a club or an official from a particular hue.
            if v < 65:
                counts["Dark"] += n
            elif s <= 48 and v >= 160:
                counts["White"] += n
            elif s <= 48:
                counts["Grey"] += n
            elif red:
                counts["Red"] += n
            elif h < 22:
                counts["Orange"] += n
            elif h <= 37 and v >= 144:
                counts["Yellow"] += n
            elif 78 <= h <= 100:
                counts["Cyan"] += n
            elif 100 < h <= 130:
                counts["Blue"] += n
            elif h > 130:
                counts["Purple"] += n
        elif preset == "clasico":
            if red or (103 <= h <= 135 and s >= 80 and v >= 48):
                counts["Barcelona"] += n
            elif s <= 48 and v >= 176:
                counts["Real Madrid"] += n
            elif 80 <= h <= 102 and s >= 80 and v >= 112:
                counts["Referee"] += n
        elif red:
            counts["Red"] += n
        elif 17 <= h <= 37 and s >= 80 and v >= 144:
            counts["Yellow"] += n
        elif 90 <= h <= 107 and 48 <= s <= 112 and v >= 112:
            counts["Cyan"] += n
        elif s <= 48 and 80 <= v <= 208:
            counts["Referee"] += n
    return {k: n / total for k, n in counts.items()}


def classify(votes):
    ordered = Counter()
    for vote in votes:
        ordered.update(vote)
    if ordered:
        label, best = ordered.most_common(1)[0]
        second = max((score for k, score in ordered.items() if k != label), default=0)
        if best >= 0.18 * len(votes) and best - second >= 0.08 * len(votes):
            return label
    return "Unknown"


class Players:
    def __init__(self, preset):
        self.preset = preset
        self.tracker = ShortTermTracker()
        self.votes = defaultdict(lambda: deque(maxlen=9))
        self.stable_kit = {}

    def step(self, row, seconds, size):
        if not row["eligible"]:
            self.tracker.reset()
            self.votes.clear()
            self.stable_kit.clear()
            return []
        dx, dy = row["pan"]
        # Move every active prior (also missed tracks) into this camera frame.
        # The tracker's velocity then estimates residual player motion only.
        for key, (prior, seen) in self.tracker.active.items():
            x, y, w, h = prior.bbox
            # A brief overlap can obscure the shirt. Retain the last stable
            # team through that overlap so a different kit cannot inherit its ID.
            team = self.stable_kit.get(key, prior.team)
            shifted = prior.model_copy(
                update={"bbox": (x + dx, y + dy, w, h), "team": team}
            )
            self.tracker.active[key] = (shifted, seen)
        detections = []
        colors = []
        kit = {
            "Red": "team_a",
            "Yellow": "team_b",
            "Barcelona": "team_a",
            "Real Madrid": "team_b",
        }
        for person in row["people"]:
            votes = shirt_votes(person["shirt"], self.preset)
            colors.append(votes)
            appearance = tuple(
                votes.get(k, 0.0)
                for k in (
                    "Red",
                    "Yellow",
                    "Barcelona",
                    "Real Madrid",
                    "Referee",
                    "Cyan",
                    "Blue",
                    "White",
                    "Grey",
                    "Dark",
                    "Orange",
                    "Purple",
                )
            )
            label = classify([votes])
            team = kit.get(label) if votes.get(label, 0) >= 0.45 else None
            detections.append(
                Detection(
                    bbox=person["box"],
                    # M33 stores accepted boxes only. Use the known YOLOX
                    # acceptance floor for the required (unused) tracker field.
                    # Never expose it as a measured score.
                    detection_confidence=0.4
                    if person["score"] is None
                    else person["score"],
                    appearance=appearance,
                    team=team,
                )
            )
        tracks = self.tracker.update(detections, seconds, size)
        result = []
        for track, vote in zip(tracks, colors, strict=True):
            key = int(track.track_id.split("_")[-1])
            self.votes[key].append(vote)
            label = classify(self.votes[key])
            if label in kit and len(self.votes[key]) >= 4:
                self.stable_kit.setdefault(track.track_id, kit[label])
            result.append(
                dict(
                    id=key,
                    box=track.bbox,
                    foot=track.foot,
                    team=label,
                    residual_px_s=track.image_velocity,
                )
            )
        return result


class Possession:
    def __init__(self):
        self.nearest = None
        self.streak = 0

    def step(self, people, observed):
        choices = (
            [
                (dist(observed, p["foot"]), p["id"])
                for p in people
                if p["team"] != "Referee"
            ]
            if observed is not None
            else []
        )
        distance, key = min(choices, default=(float("inf"), None))
        if distance > 45 or sum(d == distance for d, _ in choices) > 1:
            key = None
        self.streak = (
            self.streak + 1
            if key is not None and key == self.nearest
            else int(key is not None)
        )
        self.nearest = key
        return key if self.streak >= 40 else None


def associate(rows, threshold=0.15):
    """Offline path with explicit gaps and restarts.

    Each candidate earns its score. Entering a new path costs 0.65, so a
    weak isolated peak cannot start a track. Adjacent visual hits share that
    cost when their camera-corrected displacement is consistent. The best
    chain can restart after a cut or jump. No empty frame gets a detection.
    """
    offset = np.zeros(2)
    recent = deque()
    best = None
    for i, row in enumerate(rows):
        if not row["eligible"]:
            recent.clear()
            offset[:] = 0
            continue
        offset += row["pan"]
        while recent and i - recent[0][0] > 4:
            recent.popleft()
        layer = []
        for candidate in row["candidates"]:
            if candidate["score"] < threshold:
                continue
            pos = np.asarray(candidate["center"]) - offset
            parent = best
            value = (best[2] if best else 0.0) - 0.65
            for prior in recent:
                dt = i - prior[0]
                speed = dist(pos, prior[1]) / dt
                if speed > 64:
                    continue
                score = prior[2] - 0.08 * (dt - 1) - 0.14 * (speed / 64) ** 2
                if score > value:
                    value, parent = score, prior
            layer.append((i, pos, value + candidate["score"], parent, candidate))
        for node in layer:
            if node[2] >= (best[2] if best else 0.0):
                best = node
        recent.extend(layer)
    selected = [None] * len(rows)
    while best:
        selected[best[0]] = best[4]
        best = best[3]
    return selected
