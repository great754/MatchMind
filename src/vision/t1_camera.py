"""Recover gaps in T1 pitch mapping from measured inter-frame camera motion."""

import cv2
import numpy as np

from src.vision.t1_pitch import FIELD, fit, mapping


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
    cuts.update(i for i, frame in enumerate(frames) if frame.get("cut"))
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

    # A second pass handles weak feature support and differences in perspective
    # near the horizon. Keep every successful first-pass projection unchanged.
    recover_context(frames, steps, width, height, fps, cuts, markings)


def _shared_pan(previous, current, width, adjacent):
    """Back up an isolated failed flow step with independent pan and persistent IDs."""
    if "pan" not in current:
        return None
    old = {p["id"]: p["foot"] for p in previous["players"] if "id" in p}
    delta = np.array(
        [
            np.subtract(p["foot"], old[p["id"]])
            for p in current["players"]
            if p.get("id") in old
        ]
    )
    pan = np.asarray(current["pan"])
    if len(delta) < 4 or np.linalg.norm(pan) > 0.06 * width:
        return None
    # If the players run against the pan, ask for consistent optical flow
    # immediately before AND after the missing link.
    corroborated = len(adjacent) == 2 and all(
        s is not None
        and np.shape(s) == (3, 3)
        and np.linalg.norm(np.asarray(s)[:2, 2] - pan) < 0.005 * width
        for s in adjacent
    )
    if (
        np.median(np.linalg.norm(delta - pan, axis=1))
        > (0.016 if corroborated else 0.009) * width
    ):
        return None
    m = np.eye(3)
    m[:2, 2] = pan
    return m


def _mark_error(h, groups, width, height):
    """Median distance in metres per painted line or arc. Weight groups equally."""
    errors = []
    for label, pixels in groups.items():
        if len(pixels) < 24:
            continue
        xy = np.asarray(pixels) * [width, height]
        if np.linalg.norm(np.ptp(xy, axis=0)) < 0.05 * width:
            continue
        points = np.column_stack([xy, np.ones(len(xy))]) @ h.T
        if not np.isfinite(points).all() or (points[:, 2] <= 1e-7).any():
            return None
        pitch = points[:, :2] / points[:, 2, None]
        if label in FIELD.segments:
            a, b = FIELD.segments[label]
            line = np.cross([*a, 1], [*b, 1])
            distance = abs(pitch @ line[:2] + line[2]) / np.linalg.norm(line[:2])
        elif label in FIELD.circle_centers:
            distance = abs(
                np.linalg.norm(pitch - FIELD.circle_centers[label], axis=1) - 9.15
            )
        else:
            continue
        errors.append(np.median(distance))
    if len(errors) >= 2:
        return float(np.mean(np.minimum(errors, 10)))
    return None


def _resolve_markings(options, markings, width, height, fps):
    """Break a tie only with fresh line evidence comparing the same two paths."""
    votes = {}
    for i, choices in options.items():
        if len(choices) != 2 or str(i) not in markings:
            continue
        errors = [
            _mark_error(row[2], markings[str(i)], width, height) for row in choices
        ]
        if None in errors or min(errors) > 1.65 or abs(errors[0] - errors[1]) < 0.85:
            continue
        pair = tuple(row[1] for row in choices)
        votes.setdefault(pair, []).append((i, int(np.argmin(errors))))
    for i, choices in options.items():
        if len(choices) != 2:
            continue
        pair = tuple(row[1] for row in choices)
        winners = {k for t, k in votes.get(pair, []) if abs(t - i) <= round(0.56 * fps)}
        if len(winners) == 1:
            yield i, choices[winners.pop()]


def refine_camera(frames, steps, width, height, fps, cuts, markings):
    """Retry ambiguous landmark samples before extending motion across holes."""
    for f in frames:
        if "pitch_prior" in f:
            f["pitch"] = f.pop("pitch_prior")
    previous = [f.get("pitch") for f in frames]
    for key, groups in (markings or {}).items():
        i = int(key)
        f = frames[i]
        if not f["eligible"]:
            continue
        old = f.get("pitch")
        if old:
            error = _mark_error(np.reshape(old["h"], (3, 3)), groups, width, height)
            if error is None or error <= 2.5 or old["source"] == "landmarks":
                continue
        h = fit(groups, multistart=True)
        if h is None:
            continue
        pose = mapping(
            (h @ np.diag([1 / width, 1 / height, 1]), "landmarks"), width, height
        )
        if not pose or not plausible(pose, f["players"]):
            continue
        residual = _mark_error(np.reshape(pose["h"], (3, 3)), groups, width, height)
        if residual is not None and residual < 1.25:
            f["pitch"] = dict(pose, refined=True)
    # At the edge of a gap the old motion-only run can be just a few
    # frames long. Reproject that short stub from the new direct fit.
    for i, f in enumerate(frames):
        if not (f.get("pitch") or {}).get("refined"):
            continue
        for direction in (-1, 1):
            h = np.reshape(f["pitch"]["h"], (3, 3))
            updates = {}
            for age in range(1, round(0.24 * fps) + 2):
                j = i + age * direction
                k = max(j, j - direction)
                if (
                    not 0 <= j < len(frames)
                    or k in cuts
                    or frames[k].get("cut")
                    or not frames[j]["eligible"]
                ):
                    break
                if not frames[j]["pitch"]:
                    for t, value in updates.items():
                        frames[t]["pitch"] = value
                    break
                if (
                    frames[j]["pitch"]["source"] != "motion"
                    or steps[k] is None
                    or str(j) in markings
                ):
                    break
                m = np.asarray(steps[k])
                if (
                    m.shape != (3, 3)
                    or not 0.9 < np.linalg.det(m) < 1.11
                    or not np.allclose(m[2], [0, 0, 1])
                ):
                    break
                h = h @ (m if direction < 0 else np.linalg.inv(m))
                pose = mapping((h, "motion"), width, height)
                if not pose or not plausible(pose, frames[j]["players"]):
                    break
                updates[j] = dict(pose, stabilized=True)
    recover_context(frames, steps, width, height, fps, cuts, markings)
    if markings:
        _stabilize_joins(frames, steps, width, height, fps, cuts, markings)
    for f, old in zip(frames, previous, strict=True):
        if f.get("pitch") is not old:
            f["pitch_prior"] = old


def _stabilize_joins(frames, steps, width, height, fps, cuts, markings):
    """Ease abrupt map changes in motion-compensated coordinates, pinning landmarks."""
    poses = [f.get("pitch") for f in frames]

    def matrix(i):
        return np.reshape(poses[i]["h"], (3, 3))

    # Split at a cut, missing measurement, unreliable motion or landmark.
    edges = {}
    for i in range(1, len(frames)):
        if (
            not poses[i - 1]
            or not poses[i]
            or i in cuts
            or frames[i].get("cut")
            or steps[i] is None
        ):
            continue
        step = np.asarray(steps[i])
        if (
            step.shape != (3, 3)
            or not np.isfinite(step).all()
            or not np.allclose(step[2], [0, 0, 1])
            or not 0.90 < np.linalg.det(step) < 1.11
            or np.linalg.norm(step[:2, 2] / [width, height]) > 0.16
        ):
            continue
        edges[i] = step
    spans = []
    radius = round(0.56 * fps)
    for i, step in edges.items():
        if len(frames[i]["players"]) < 3:
            continue
        pts = np.array([[p["foot"] for p in frames[i]["players"]]], float)
        a, b = [
            cv2.perspectiveTransform(pts, m)[0]
            for m in (matrix(i - 1) @ np.linalg.inv(step), matrix(i))
        ]
        if np.median(np.linalg.norm(a - b, axis=1)) <= 3:
            continue
        left, right = i - 1, i
        while (
            left in edges and i - left < radius and poses[left]["source"] != "landmarks"
        ):
            left -= 1
        while (
            right + 1 in edges
            and right - i < radius
            and poses[right]["source"] != "landmarks"
        ):
            right += 1
        if spans and spans[-1][1] > left:
            spans[-1] = spans[-1][0], max(right, spans[-1][1])
        else:
            spans.append((left, right))
    grid = np.array(
        [
            [
                [x * width, y * height]
                for x in (0.15, 0.38, 0.62, 0.85)
                for y in (0.36, 0.52, 0.68, 0.84)
            ]
        ]
    )
    while spans:
        left, right = spans.pop()
        transforms = [np.eye(3)]
        for k in range(left + 1, right + 1):
            transforms.append(edges[k] @ transforms[-1])
        changes = {}
        for i in range(left + 1, right):
            inv = np.linalg.inv(transforms[i - left])
            a, b = [
                cv2.perspectiveTransform(grid, m)[0]
                for m in (matrix(left) @ inv, matrix(right) @ transforms[-1] @ inv)
            ]
            inside = (
                (np.minimum(a, b) >= [-8, -6]) & (np.maximum(a, b) <= [113, 74])
            ).all(axis=1)
            if (
                inside.sum() < 6
                or np.median(np.linalg.norm(a[inside] - b[inside], axis=1)) > 15
            ):
                break
            target = a + (b - a) * ((i - left) / (right - left))
            h, _ = cv2.findHomography(grid[0, inside], target[inside], 0)
            pose = (
                mapping((h, poses[i]["source"]), width, height)
                if h is not None
                else None
            )
            if not pose or not plausible(pose, frames[i]["players"]):
                break
            if str(i) in markings:
                err = [
                    _mark_error(m, markings[str(i)], width, height)
                    for m in (matrix(i), np.reshape(pose["h"], (3, 3)))
                ]
                if err[0] is not None and (
                    err[1] is None or err[1] > max(1.25, err[0] + 0.2)
                ):
                    # Retain this independently supported map and ease up
                    # to it from either side instead of sliding past the line.
                    spans.extend([(left, i), (i, right)])
                    break
            changes[i] = {**poses[i], **pose, "stabilized": True}
        else:
            for i, pose in changes.items():
                frames[i]["pitch"] = pose


def recover_context(frames, steps, width, height, fps, cuts, markings):
    """Use longer motion paths and validate agreement in the occupied field area."""
    missing = {
        i
        for i, f in enumerate(frames)
        if f["eligible"] and not f["pitch"] and len(f["players"]) >= 3
    }
    if not missing:
        return
    anchors = {
        i
        for i, f in enumerate(frames)
        if f["eligible"] and f["pitch"] and f["pitch"]["source"] != "estimated"
    }
    center = np.array([width / 2, height / 2, 1.0])
    options = {i: [] for i in missing}
    for origin in sorted(anchors):
        base = np.reshape(frames[origin]["pitch"]["h"], (3, 3))
        for direction in (-1, 1):
            if origin + direction in anchors:
                continue
            relative = np.eye(3)
            travel = filtered = fallback = 0
            for age in range(1, round(6 * fps) + 1):
                i = origin + direction * age
                if not 0 <= i < len(frames) or i in anchors:
                    break
                k = max(i, i - direction)
                filtered = 0 if frames[i]["eligible"] else filtered + 1
                if k in cuts or frames[k].get("cut") or filtered > round(0.16 * fps):
                    break
                step = steps[k]
                if step is None:
                    step = _shared_pan(
                        frames[k - 1], frames[k], width, steps[k - 1 : k + 2 : 2]
                    )
                    fallback += 1
                if step is None or fallback > round(1.2 * fps):
                    break
                m = np.asarray(step)
                if (
                    m.shape != (3, 3)
                    or not np.isfinite(m).all()
                    or not np.allclose(m[2], [0, 0, 1])
                    or not 0.90 < np.linalg.det(m) < 1.11
                ):
                    break
                distance = np.linalg.norm((m @ center - center)[:2] / [width, height])
                travel += distance
                if distance > 0.16 or travel > 1.42:
                    break
                relative = relative @ (np.linalg.inv(m) if direction == 1 else m)
                if not 0.70 < np.linalg.norm(relative[0, :2]) < 1.45:
                    break
                if i not in missing:
                    continue
                h = base @ relative
                shift = (relative @ center - center)[:2]
                if np.linalg.norm(shift / [width, height]) > 1.24:
                    continue
                # Long, one-sided views need a stable touchline. Do not restart
                # the clock at a propagated pose.
                supported = age <= round(4 * fps)
                if not supported and markings:
                    nearby = [
                        j
                        for j in range(i, i - direction * round(0.55 * fps), -direction)
                        if str(j) in markings
                    ]
                    if nearby:
                        j = nearby[0]
                        back = np.eye(3)
                        for n in range(j, i, direction):
                            step = steps[max(n, n + direction)]
                            if step is None:
                                break
                            back = (
                                np.asarray(step)
                                if direction == 1
                                else np.linalg.inv(step)
                            ) @ back
                        else:
                            supported = touchline_matches(
                                h @ back, markings[str(j)], width, height
                            )
                if not supported:
                    continue
                options[i].append((age, origin, h, shift, fallback))

    grid = np.array(
        [
            [
                [width * x, height * y]
                for y in (0.4, 0.55, 0.7, 0.85)
                for x in (0.15, 0.38, 0.62, 0.85)
            ]
        ]
    )
    preferred = dict(_resolve_markings(options, markings or {}, width, height, fps))
    for i, choices in options.items():
        if not choices:
            continue
        # Longer textureless pans need independently anchored projections
        # from both sides, each supported by player motion at every step.
        short = [row for row in choices if row[4] <= round(0.16 * fps)]
        if len(short) < len(choices):
            consensus = False
            if len(choices) == 2:
                feet = np.array([[p["foot"] for p in frames[i]["players"]]], float)
                a, b = [cv2.perspectiveTransform(feet, row[2])[0] for row in choices]
                error = np.linalg.norm(a - b, axis=1)
                consensus = np.median(error) <= 5.5 and np.quantile(error, 0.9) <= 9
            if not consensus:
                choices = short
                if not choices:
                    continue
        if i in preferred:
            choices = [row for row in choices if row is preferred[i]] or choices
        people = frames[i]["players"]
        choices.sort(key=lambda item: item[0])
        age, origin, h, shift, fallback = choices[0]
        if len(choices) == 2:
            other_age, _, other, _, other_fallback = choices[1]
            # Two transforms can disagree over stands and at extreme image
            # corners. Compare on feet visible now before blending the local grid.
            feet = np.array([[p["foot"] for p in people]], float)
            a, b = [cv2.perspectiveTransform(feet, m)[0] for m in (h, other)]
            errors = np.linalg.norm(a - b, axis=1)
            if np.median(errors) > 10 or np.quantile(errors, 0.9) > 17:
                continue
            a, b = [cv2.perspectiveTransform(grid, m)[0] for m in (h, other)]
            inside = np.logical_and.reduce(
                [((p >= [-8, -6]) & (p <= [113, 74])).all(axis=1) for p in (a, b)]
            )
            if (
                inside.sum() < 6
                or np.median(np.linalg.norm(a[inside] - b[inside], axis=1)) > 12
            ):
                continue
            # Fade a distant anchor out as its support expires, avoiding a
            # sudden map jump at the boundary between one and two views.
            horizon = round(4 * fps)
            w1 = other_age * min(1.0, max(0.01, (horizon - age + 1) / fps))
            w2 = age * min(1.0, max(0.01, (horizon - other_age + 1) / fps))
            target = (a * w1 + b * w2) / (w1 + w2)
            h, _ = cv2.findHomography(grid[0, inside], target[inside], 0)
            if h is None:
                continue
            fallback += other_fallback
        pitch = mapping((h, "estimated"), width, height)
        if pitch is None or not plausible(pitch, people):
            continue
        pts = (
            np.array([[*p["foot"], 1.0] for p in people])
            @ np.reshape(pitch["h"], (3, 3)).T
        )
        x, y, z = pts.T
        if (
            np.mean((z > 0) & (x >= 0) & (x <= 105 * z) & (y >= 0) & (y <= 68 * z))
            < 0.65
        ):
            continue
        pitch.update(
            anchor=origin,
            shift_px=shift.round(2).tolist(),
            bidirectional=len(choices) == 2,
            assumption="marking_support"
            if i in preferred
            else ("player_pan" if fallback else "extended_motion"),
        )
        frames[i]["pitch"] = pitch
