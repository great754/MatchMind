"""Clip-local kit discovery from multiple views of each tracked player."""

from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from src.vision.world.player_appearance import foreground

TEAMS = ("Team A", "Team B")


def sample(image, box):
    """Keep dark fabric and white numbers as separate parts of the distribution."""
    evidence, _ = foreground(image, box)
    if evidence["quality"] < 0.1:
        return None
    x, y, w, h = box
    # A second vertical band helps when the shirts have similar sleeves.
    # Reuse the foreground mask's local grass reference for both bands.
    shorts = image[
        max(0, int(y + 0.49 * h)) : int(y + 0.65 * h),
        max(0, int(x + 0.23 * w)) : int(x + 0.77 * w),
    ]
    if not shorts.size:
        return None
    lab = cv2.cvtColor(shorts, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    grass = evidence["background_lab"]
    if grass is not None:
        lab = lab[np.linalg.norm(lab - grass, axis=1) > 20]
    if len(lab) < 4:
        return None
    torso = np.array(evidence["lab_quantiles"])
    # Normalize brightness relative to the local turf, retaining absolute
    # lightness to separate genuinely dark and light kits.
    lower = np.median(lab, axis=0)
    light = np.clip((grass[0] - 125) * 0.45, -32, 32) if grass is not None else 0
    torso[:, 0] -= light
    lower[0] -= light
    color = np.array([0.47, 1.0, 1.0])
    vec = np.r_[
        (torso * color / np.sqrt(3)).ravel(),
        lower * color * 0.51,
        np.array(evidence["histogram"]) * 19,
    ]
    return float(evidence["quality"]), vec


def collect(path, frames, clip):
    video = cv2.VideoCapture(str(path))
    samples = defaultdict(list)
    last = {}
    try:
        for i, f in enumerate(frames):
            if not video.grab():
                raise ValueError("Incomplete T1 preview")
            players = f["players"]
            if not players:
                continue
            active = [
                p
                for p in players
                if i - last.get(p["id"], -100) >= round(clip["fps"] * 0.12)
            ]
            if not active:
                continue
            ok, image = video.retrieve()
            if not ok or image.shape[:2] != (clip["height"], clip["width"]):
                raise ValueError("Incorrect T1 preview geometry")
            for p in active:
                track = p["id"]
                x, y, w, h = p["box"]
                if (
                    w <= 0
                    or h < 18
                    or x <= 1
                    or x + w >= clip["width"] - 1
                    or y < 1
                    or y + 0.65 * h >= clip["height"]
                ):
                    continue
                # Reject views in which another box obscures much of the shirt.
                if any(
                    min(x + 0.8 * w, u + a) - max(x + 0.2 * w, u) > 0.25 * w
                    and min(y + 0.5 * h, v + b) - max(y + 0.18 * h, v) > 0.16 * h
                    for other in players
                    if other is not p
                    for u, v, a, b in [other["box"]]
                ):
                    continue
                result = sample(image, p["box"])
                if result is not None:
                    samples[track].append((i, *result))
                    last[track] = i
    finally:
        video.release()
    return samples


def assign(samples):
    """Find two recurring outfield populations, downweight fragments and reject outliers."""
    profiles = {}
    for key, views in samples.items():
        if not views:
            continue
        cutoff = min(0.35, np.median([q for _, q, _ in views]))
        profiles[key] = np.median([v for _, q, v in views if q >= cutoff], axis=0)
    keys = [k for k in profiles if len(samples[k]) >= 3]
    if len(keys) < 5:
        return {}, []
    data = np.stack([profiles[k] for k in keys])
    weights = np.array([min(len(samples[k]), 30) for k in keys])
    distances = cdist(data, data)
    # Find dense modes rather than spending one of two clusters on a
    # distinctive goalkeeper, an official, or a small number of spectators.
    support = np.exp(-0.5 * (distances / 24) ** 2) @ weights
    a = int(np.argmax(support))
    b = int(np.argmax(support * np.minimum(distances[a] / 48, 1) ** 2))
    centers = data[[a, b]]
    for _ in range(4):
        separation = np.linalg.norm(centers[0] - centers[1])
        if separation < 24:
            return {}, []
        d = cdist(data, centers)
        updated = []
        for j in range(2):
            mask = (d[:, j] < min(43, 0.64 * separation)) & (d[:, j] < d[:, 1 - j])
            if mask.sum() < 2 or weights[mask].sum() < 0.075 * weights.sum():
                return {}, []
            updated.append(np.average(data[mask], axis=0, weights=weights[mask]))
        centers = np.stack(updated)
    centers = centers[np.argsort(centers[:, 3])]
    labels = {}
    for key, profile in profiles.items():
        d = cdist([profile], centers)[0]
        chosen = int(np.argmin(d))
        gap = (d[1 - chosen] - d[chosen]) / max(d[1 - chosen], 1.0)
        views = samples[key]
        votes = cdist([v for _, _, v in views], centers)
        agreement = float(np.mean(votes.argmin(axis=1) == chosen))
        if d[chosen] > min(46, 0.74 * separation):
            label = "Other" if len(views) >= 3 else "Unknown"
        elif gap < 0.2 or agreement < 0.65 or (len(views) < 3 and gap < 0.55):
            label = "Unknown"
        else:
            label = TEAMS[chosen]
        labels[key] = (label, len(views), round(float(gap * agreement), 3))
    return labels, centers


def split_evidence(views, centers, fps):
    """A persistent contradiction can indicate an ID swap during a crossing."""
    if len(views) < 10 or len(centers) != 2:
        return []
    d = cdist([v for _, _, v in views], centers)
    strength = np.abs(d[:, 0] - d[:, 1]) / np.maximum(d.max(axis=1), 1.0)
    usable = (strength > 0.38) & (
        d.min(axis=1) < min(40, 0.65 * np.linalg.norm(centers[0] - centers[1]))
    )
    # Five clear views of the same kit within a second establish support.
    runs = []
    for i in range(len(views) - 4):
        j = i + 5
        if views[j - 1][0] - views[i][0] > fps:
            continue
        votes = d[i:j].argmin(axis=1)
        if usable[i:j].all() and np.all(votes == votes[0]):
            team = TEAMS[votes[0]]
            left, right = views[i][0], views[j - 1][0]
            if runs and runs[-1][2] == team:
                runs[-1] = (runs[-1][0], right, team)
            else:
                runs.append((left, right, team))
    return runs if len(runs) > 1 else []


def apply_teams(result, samples):
    labels, centers = assign(samples)
    splits = {
        k: runs
        for k, views in samples.items()
        if (runs := split_evidence(views, centers, result["summary"]["fps"]))
    }
    counts = Counter()
    for f in result["frames"]:
        for p in f["players"]:
            p.setdefault("shirt", p["team"])
            label, n, margin = labels.get(p["id"], ("Unknown", 0, 0.0))
            if runs := splits.get(p["id"]):
                # Leave the unobserved crossing unresolved. Do not transfer an
                # earlier kit's identity through occlusion or into a new owner.
                label = next(
                    (
                        side
                        for j, (a, b, side) in enumerate(runs)
                        if (j == 0 or a <= f["frame"])
                        and (j == len(runs) - 1 or f["frame"] <= b)
                    ),
                    "Unknown",
                )
                margin = None
            p.update(team=label, kit_samples=n, kit_margin=margin)
            counts[label] += 1
    result["summary"]["kit_splits"] = sorted(splits)
    result["summary"]["labels"] = dict(counts)
    result["summary"]["kits"] = {}
    for name, c in zip(TEAMS, centers, strict=False):
        lab = np.uint8(np.clip(c[3:6] * np.sqrt(3) / [0.47, 1.0, 1.0], 0, 255))
        rgb = cv2.cvtColor(lab.reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0]
        result["summary"]["kits"][name] = "#" + "".join(f"{i:02x}" for i in rgb)
