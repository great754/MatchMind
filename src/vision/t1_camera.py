"""Recover gaps in T1 pitch mapping from measured inter-frame camera motion."""

import cv2
import numpy as np

from src.vision.t1_pitch import mapping


def scene(image, players):
    # Include stationary detail around the touchline when the grass is textureless.
    height, width = image.shape[:2]
    scale = min(1.0, 768 / width)
    small = cv2.resize(
        image,
        (round(width * scale), round(height * scale)),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    grass = cv2.inRange(
        cv2.cvtColor(small, cv2.COLOR_BGR2HSV), (25, 30, 25), (98, 255, 255)
    )
    field = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    mask = np.full_like(gray, 255)
    # Exclude score bugs, broadcast graphics and edge padding.
    mask[: int(h * 0.14)] = 0
    mask[int(h * 0.02) : int(h * 0.14), int(w * 0.30) : int(w * 0.74)] = 255
    mask[int(h * 0.81) :] = 0
    mask[: int(h * 0.26), int(w * 0.79) :] = 0
    for player in players:
        x, y, bw, bh = player["box"]
        a = (round((x - 0.16 * bw) * scale) - 4, round((y - 0.1 * bh) * scale) - 4)
        b = (round((x + 1.16 * bw) * scale) + 4, round((y + 1.1 * bh) * scale) + 4)
        cv2.rectangle(mask, a, b, 0, -1)
    return gray, mask, field, np.diag([w / width, h / height, 1.0])


def camera_step(previous, current, pan=None):
    """Return previous-to-current native-pixel motion or None for a broken link."""
    a, mask, field, scale = previous
    b, valid, _, _ = current
    # Separate quotas keep high-contrast crowd detail from drowning out pitch markings.
    features = []
    for zone in (field, cv2.bitwise_not(field)):
        p = cv2.goodFeaturesToTrack(a, 300, 0.0005, 6, mask=cv2.bitwise_and(mask, zone))
        if p is not None:
            features.append(p)
    if not features or sum(map(len, features)) < 16:
        return None
    p = np.concatenate(features)
    initial = None
    flags = 0
    if pan is not None:
        initial = p + (scale[:2, :2] @ pan).astype(np.float32)
        flags = cv2.OPTFLOW_USE_INITIAL_FLOW
    q, ok, err = cv2.calcOpticalFlowPyrLK(
        a,
        b,
        p,
        initial,
        winSize=(19, 19),
        maxLevel=4 if pan is None else 1,
        flags=flags,
    )
    if q is None:
        return None
    back, rev, _ = cv2.calcOpticalFlowPyrLK(
        b,
        a,
        q,
        None if pan is None else p.copy(),
        winSize=(19, 19),
        maxLevel=4 if pan is None else 1,
        flags=flags,
    )
    if back is None:
        return None
    x, y = np.rint(q[:, 0]).astype(int).T
    h, w = a.shape
    good = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    good[good] &= valid[y[good], x[good]] > 0
    good &= (
        (ok[:, 0] > 0)
        & (rev[:, 0] > 0)
        & (err[:, 0] < 18)
        & (np.linalg.norm(back[:, 0] - p[:, 0], axis=1) < 1.0)
    )
    if good.sum() < max(16, 0.24 * len(p)):
        return None
    src, dst = p[good, 0], q[good, 0]
    m, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=2.0)
    if m is None or not np.isfinite(m).all():
        return None
    support = inliers.ravel().astype(bool)
    if support.sum() < 14 or support.mean() < 0.62:
        return None
    if (
        np.ptp(src[support, 0]) < 0.24 * w
        or cv2.contourArea(cv2.convexHull(src[support])) < 0.02 * w * h
    ):
        return None
    if not 0.95 < np.linalg.norm(m[0, :2]) < 1.05 or abs(m[0, 1]) > 0.04:
        return None
    if (
        np.linalg.norm(m @ np.array([w / 2, h / 2, 1]) - np.array([w / 2, h / 2]))
        > 0.16 * w
    ):
        return None
    # If field and surrounding background disagree, do not follow a moving ad board.
    x, y = np.rint(src).astype(int).T
    pitch = field[y, x] > 0
    errors = np.linalg.norm(src @ m[:, :2].T + m[:, 2] - dst, axis=1)
    if pitch.sum() >= 10 and np.median(errors[pitch]) > 2.5:
        # A running player can account for nearly all corners in featureless grass.
        # Require a broad stationary consensus and agreement with T1's separate
        # low-resolution pan measurement before trusting the surrounding scene.
        if pan is None or support.sum() < 70 or support.mean() < 0.65:
            return None
        delta = m @ [w / 2, h / 2, 1] - [w / 2, h / 2]
        residual = np.median(errors[support])
        # Independent support on both surfaces can outweigh a noisy pan seed.
        corroborated = (
            support.mean() >= 0.75
            and residual < 0.35
            and np.count_nonzero(errors[pitch] < 1.5) >= 20
        )
        if not corroborated and (
            np.linalg.norm(delta - scale[:2, :2] @ pan) > 1.8 or residual > 0.65
        ):
            return None
    if np.median(errors[support]) > 1.1:
        return None
    native = np.linalg.inv(scale) @ np.vstack([m, [0.0, 0.0, 1.0]]) @ scale
    return native.tolist()


def measure_steps(path, clip, frames):
    video = cv2.VideoCapture(str(path))
    steps = []
    previous = None
    try:
        for frame in frames:
            ok, image = video.read()
            if not ok or image.shape[:2] != (clip["height"], clip["width"]):
                raise ValueError("Preview frame or dimensions differ from clip")
            current = scene(image, frame["players"])
            step = None
            if previous is not None:
                step = camera_step(previous, current)
                if step is None:
                    step = camera_step(previous, current, frame["pan"])
            steps.append(step)
            previous = current
    finally:
        video.release()
    return steps


def plausible(pitch, players):
    """A view that projects almost the entire lineup off the field is unusable."""
    if pitch is None or len(players) < 5:
        return True
    h = np.array(pitch["h"]).reshape(3, 3)
    x, y, z = (np.asarray([[*player["foot"], 1.0] for player in players]) @ h.T).T
    inside = (z > 1e-7) & (x >= 0) & (x <= 105 * z) & (y >= 0) & (y <= 68 * z)
    return inside.mean() >= 0.4


def touchline_matches(h, marks, width, height):
    """A partial field line can constrain slow drift even without a full fit."""
    line = marks.get("Side line top", [])
    if len(line) < 24:
        return False
    xy = np.asarray(line) * [width, height]
    if np.ptp(xy[:, 0]) < 0.3 * width:
        return False
    points = np.column_stack([xy, np.ones(len(xy))]) @ h.T
    if (points[:, 2] <= 1e-7).any():
        return False
    distance = np.abs(points[:, 1] / points[:, 2])
    return np.median(distance) < 1.5 and np.quantile(distance, 0.9) < 3


def recover(frames, steps, width, height, fps, cuts=(), markings=None):
    """Fill only gaps. Never restart the age budget at an estimated frame."""
    if len(frames) != len(steps):
        raise ValueError("Camera clock mismatch")
    cuts = set(cuts)
    for f in frames:
        if f.get("pitch") and (
            f["pitch"]["source"] == "estimated"
            or not plausible(f["pitch"], f["players"])
        ):
            f["pitch"] = None
    center = np.array([width / 2, height / 2, 1.0])
    grid = np.array(
        [
            [
                [width * x, height * y]
                for y in (0.3, 0.5, 0.7, 0.9)
                for x in (0.15, 0.38, 0.62, 0.85)
            ]
        ]
    )
    estimates = [[] for _ in frames]
    for origin, frame in enumerate(frames):
        anchor = frame.get("pitch")
        if not frame["eligible"] or not anchor or anchor["source"] == "estimated":
            continue
        base = np.asarray(anchor["h"]).reshape(3, 3)
        for direction in (-1, 1):
            relative = np.eye(3)
            travel = 0.0
            line_age = 0
            filtered = 0
            for age in range(1, round(4 * fps) + 1):
                i = origin + direction * age
                if not 0 <= i < len(frames) or frames[i].get("pitch"):
                    break
                index = i if direction == 1 else i + 1
                filtered = filtered + 1 if not frames[i]["eligible"] else 0
                if (
                    index in cuts
                    or steps[index] is None
                    or filtered > round(0.16 * fps)
                ):
                    break
                # Relative maps pixels in the current frame back to the reference.
                step = np.asarray(steps[index], dtype=float)
                if (
                    step.shape != (3, 3)
                    or not np.isfinite(step).all()
                    or not np.allclose(step[2], [0, 0, 1])
                    or not 0.90 < np.linalg.det(step) < 1.11
                ):
                    break
                travel += np.linalg.norm((step @ center - center)[:2] / [width, height])
                if travel > 0.8 or (age > 1.5 * fps and travel > 0.48):
                    break
                relative = relative @ (np.linalg.inv(step) if direction == 1 else step)
                shift = (relative @ center - center)[:2]
                if (
                    np.linalg.norm(shift / [width, height]) > 0.6
                    or not 0.75 < np.linalg.norm(relative[0, :2]) < 1.33
                ):
                    break
                h = base @ relative
                # Beyond three seconds require recent, repeated touchline support.
                if markings is not None and str(i) in markings:
                    if touchline_matches(h, markings[str(i)], width, height):
                        line_age = age
                    elif age > 3 * fps:
                        break
                if age > 3 * fps and (
                    not line_age or age - line_age > round(0.5 * fps)
                ):
                    break
                if frames[i]["eligible"]:
                    estimates[i].append((age, origin, h, shift))

    for i, choices in enumerate(estimates):
        if not choices:
            continue
        choices.sort(key=lambda row: row[0])
        age, origin, h, shift = choices[0]
        if len(choices) == 2:
            # Check agreement over the observed pitch, excluding the stands.
            age2, _, other, _ = choices[1]
            a, b = [cv2.perspectiveTransform(grid, m)[0] for m in (h, other)]
            visible = np.stack(
                [((p >= [0, 0]) & (p <= [105, 68])).all(axis=1) for p in (a, b)]
            ).any(axis=0)
            if (
                visible.sum() < 5
                or np.quantile(np.linalg.norm(a[visible] - b[visible], axis=1), 0.9) > 4
            ):
                continue
            target = (a * age2 + b * age) / (age + age2)
            h, _ = cv2.findHomography(grid[0, visible], target[visible], 0)
            if h is None:
                continue
        pitch = mapping((h, "estimated"), width, height)
        if pitch is not None and plausible(pitch, frames[i]["players"]):
            pitch.update(
                anchor=origin,
                shift_px=shift.round(2).tolist(),
                bidirectional=len(choices) == 2,
            )
            frames[i]["pitch"] = pitch
