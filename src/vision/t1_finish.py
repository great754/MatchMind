"""Follow an existing T1 shot against the net, where a turf mask fails."""

from itertools import combinations

import cv2
import numpy as np

from src.vision.t1_evidence import contact_hit
from src.vision.t1_goal import goal_posts, locate_goals


def _net_peaks(cur, before, after):
    """Find small moving white and yellow peaks without requiring grass."""
    b, g, r = cv2.split(cur.astype(np.int16))
    yellow = (r > 140) & (g > 128) & (b < r - 32) & (b < g - 20)
    white = (r > 148) & (g > 145) & (b > 136) & (abs(b - r) < 55)
    red = cv2.GaussianBlur(cur[:, :, 2], (3, 3), 0.8)
    net = cv2.subtract(red, cv2.blur(red, (13, 13)))
    ref = cv2.max(before[:, :, 2], after[:, :, 2])
    diff = cv2.subtract(red, cv2.GaussianBlur(ref, (3, 3), 0.8))
    joint = cv2.min(net, diff)
    peaks = np.where(
        (joint >= 20)
        & (yellow | white)
        & (joint == cv2.dilate(joint, np.ones((5, 5), np.uint8)))
    )
    return np.column_stack([peaks[1], peaks[0], joint[peaks]])


def _mouth(g, xy):
    x, y, h, u, v, k = g
    along = (xy[0] - x) / (u - x)
    down = (xy[1] - y - along * (v - y)) / max(1, h + along * (k - h))
    return np.array([along, down])


def _continue(start, velocity, peaks):
    """Require three distinct frames on one path, with a point inside the posts.

    Coordinates are fractions of goal width/height. The last flight sample
    anchors the search, but no predicted point is added to the evidence.
    """
    best = 0
    support = {}
    for (i, pt), (j, next_pt) in combinations(peaks, 2):
        if not 1 <= j - i <= 2:
            continue
        reach = (pt - start) / i
        if np.linalg.norm(reach - velocity) > 0.115 or np.linalg.norm(reach) < 0.06:
            continue
        step = (next_pt - pt) / (j - i)
        if not 0.06 < np.linalg.norm(step) < 0.36 or abs(step[0] - reach[0]) > 0.095:
            continue
        # An incoming lob can drop after hitting the bar or net.
        if not -0.09 < step[1] - reach[1] < 0.23:
            continue
        for k, last in peaks:
            if not 1 <= k - j <= 2:
                continue
            if np.linalg.norm(last - next_pt - step * (k - j)) > 0.085:
                continue
            if np.linalg.norm(last - pt) < 0.19:
                continue
            if not any(
                0.025 < p[0] < 0.975 and 0.02 < p[1] < 1.01 for p in (pt, next_pt, last)
            ):
                continue
            score = (
                np.linalg.norm(last - pt)
                - np.linalg.norm(reach - velocity)
                - 2 * np.linalg.norm(step - reach)
            )
            # Four consecutive peaks are much harder to obtain from
            # passing advertising text than an isolated three-point arc.
            if any(
                t == k + 1 and np.linalg.norm(p - last - step) < 0.07 for t, p in peaks
            ):
                score += 0.5
            if score > best:
                support = {i: pt, j: next_pt, k: last}
                best = score
    return support


def _views(path, start, stop, clip):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError("Cannot seek T1 shot preview")
        for i in range(start, stop):
            ok, im = cap.read()
            if not ok:
                raise ValueError("Incomplete T1 shot preview")
            yield (
                i,
                cv2.resize(
                    im,
                    (704, round(704 * clip["height"] / clip["width"])),
                    interpolation=cv2.INTER_AREA,
                ),
            )
    finally:
        cap.release()


def _candidates(images, pan, g, i):
    x, y, h, u, v, k = g
    x1, x2 = max(0, int(x - 40)), min(704, int(u + 40))
    y1, y2 = (
        max(0, int(min(y, v) - 19)),
        min(images[i].shape[0], int(max(y + h, v + k) + 25)),
    )
    if x2 <= x1 or y2 <= y1:
        return
    aligned = []
    for j in (i, i - 2, i + 2 if i + 2 in images else i - 4):
        if j not in images:
            return
        dx, dy = np.rint(pan[i] - pan[j]).astype(int)
        # Never wrap the other side of the frame into the mouth.
        if x1 < dx or y1 < dy or x2 - dx > 704 or y2 - dy > images[j].shape[0]:
            return
        aligned.append(images[j][y1 - dy : y2 - dy, x1 - dx : x2 - dx])
    peaks = _net_peaks(*aligned)
    for px, py, _ in sorted(peaks, key=lambda p: -p[2])[:35]:
        pos = _mouth(g, (px + x1, py + y1))
        if -0.18 < pos[0] < 1.18 and 0 < pos[1] < 1.14:
            yield pos


def _point(frame, scale):
    peak = frame.get("shot_view", {}).get("peak")
    if peak is not None:
        return np.array(peak) * scale
    hit = contact_hit(frame)
    return np.array(hit["center"]) * scale if hit else None


def _cutback(start, observed):
    """A ball played across the face and back into play below the goal."""
    if start[1] < 1.45:
        return False
    for i in range(len(observed) - 3):
        group = observed[i : i + 4]
        if any(p is None for p in group):
            continue
        if np.linalg.norm(group[0] - start) > 0.3:
            continue
        if (
            all(p[1] > 1.4 for p in group)
            and group[-1][1] - group[0][1] > 0.06
            and abs(group[-1][0] - group[0][0]) > 0.12
        ):
            return True
    return False


def extend_finishes(stats, frames, clip, rows, preview):
    pending = [
        e for e in stats["events"] if e["kind"] == "shot" and not e["goal_candidate"]
    ]
    if not pending:
        return
    scale = 704 / clip["width"]
    goals, pan = locate_goals(rows, frames, clip)
    for event in pending:
        a, b = event["start"], event["end"]
        stop = min(len(frames), b + round(0.56 * clip["fps"]) + 3)
        # Never carry evidence across a new touch, cut or excluded footage.
        for i in range(b + 1, stop):
            if (
                frames[i].get("cut")
                or not frames[i]["eligible"]
                or any(e["start"] == i for e in stats["events"])
            ):
                stop = i
                break
        images = dict(_views(preview, max(0, a - round(0.4 * clip["fps"])), stop, clip))
        fits = goals
        unstable = any(
            np.max(abs(goals[j] - goals[b] - np.tile([*(pan[j] - pan[b]), 0], 2)))
            > 0.5 * goals[b][2]
            for j in range(b + 1, stop)
            if b in goals and j in goals
        )
        if event["basis"] == "pitch" or unstable:
            # Bright advertisements can merge the uprights with the net.
            # Check the brightest whites separately on metric attempts.
            strict = list(rows)
            for j, im in images.items():
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                strict[j] = (goal_posts((gray > 212).astype(np.uint8) * 255, True), [])
            alternative, _ = locate_goals(strict, frames, clip)
            if b in alternative and (
                b not in fits or alternative[b][2] > 1.16 * fits[b][2]
            ):
                fits = alternative
        if b not in fits:
            continue
        g = fits[b]
        # Bridge a short post gap with measured camera translation. Always
        # demand fresh image evidence for the ball itself.
        fits = dict(fits)
        for i in range(b + 1, min(stop, b + 1 + round(0.3 * clip["fps"]))):
            fits.setdefault(i, g + np.tile([*(pan[i] - pan[b]), 0], 2))
        point = _point(frames[b], scale)
        if point is None:
            continue
        start = _mouth(g, point)
        if event["basis"] == "pitch":
            if not (0 <= start[0] <= 1 and 0 <= start[1] <= 1):
                continue
            trace = {b: start}
        else:
            prev = next(
                (
                    i
                    for i in range(b - 3, a - 1, -1)
                    if _point(frames[i], scale) is not None
                ),
                None,
            )
            if prev is None:
                continue
            prior = _point(frames[prev], scale) + pan[b] - pan[prev]
            velocity = (start - _mouth(g, prior)) / (b - prev)
            observed = []
            for i in range(b + 1, stop):
                hit = contact_hit(frames[i])
                observed.append(
                    _mouth(g, np.array(hit["center"]) * scale + pan[b] - pan[i])
                    if hit
                    else None
                )
            if _cutback(start, observed):
                stats["events"].remove(event)
                for frame in frames[a : b + 1]:
                    frame.pop("shot_view", None)
                continue
            peaks = []
            for i in range(b + 1, stop):
                if i not in fits or i - 2 < a:
                    continue
                if (
                    np.max(abs(fits[i] - g - np.tile([*(pan[i] - pan[b]), 0], 2)))
                    > 0.5 * g[2]
                ):
                    continue
                peaks.extend((i - b, p) for p in _candidates(images, pan, fits[i], i))
            trace = {b + dt: p for dt, p in _continue(start, velocity, peaks).items()}
            if not trace:
                continue
        event.update(
            end=max(trace),
            goal_candidate=True,
            basis="visual",
            finish_samples=len(trace),
        )
        for i in range(a, event["end"] + 1):
            x, y, h, u, v, k = fits.get(i, g + np.tile([*(pan[i] - pan[b]), 0], 2))
            peak = _point(frames[i], scale) if i <= b else None
            if i in trace:
                t, w = trace[i]
                peak = np.array(
                    [x + (u - x) * t, y + (v - y) * t + (h + (k - h) * t) * w]
                )
            frames[i]["shot_view"] = {
                "posts": (np.array([[x, y + h], [x, y], [u, v], [u, v + k]]) / scale)
                .round(2)
                .tolist(),
                "peak": (peak / scale).round(2).tolist() if peak is not None else None,
                "goal_candidate": True,
            }
