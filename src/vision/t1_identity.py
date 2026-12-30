"""Link anonymous T1 track fragments offline. Never invent missing boxes."""

import itertools
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import dist, log

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.vision.t1 import Possession
from src.vision.t1_teams import TEAMS


@dataclass
class Fragment:
    source: int
    team: str
    rows: list
    start: int
    end: int
    epoch: int
    first: np.ndarray
    last: np.ndarray
    incoming: np.ndarray
    outgoing: np.ndarray
    height: float
    appearance: np.ndarray | None = None


def _pieces(rows):
    # Split a persistent kit contradiction inside the unresolved crossing.
    # Prefer the detection gap over the arbitrary end of a kit vote.
    start = 0
    team = "Unknown"
    seen = 0
    for k, (i, p) in enumerate(rows):
        side = p["team"]
        if side == "Unknown":
            continue
        if team != "Unknown" and side != team:
            middle = (seen + k + 1) / 2
            cut = max(
                range(seen + 1, k + 1),
                key=lambda j: (rows[j][0] - rows[j - 1][0], -abs(j - middle)),
            )
            yield team, rows[start:cut]
            start = cut
        team, seen = side, k
    yield team, rows[start:]


def _crossings(groups, fps):
    # If two opposing tracks swap, use one shared boundary even when their
    # last reliable shirt samples occur on different frames.
    pieces = {key: list(_pieces(rows)) for key, rows in groups.items()}
    changes = []
    for key, runs in pieces.items():
        for j, ((a, left), (b, right)) in enumerate(itertools.pairwise(runs)):
            start = max(i for i, p in left if p["team"] == a)
            end = min(i for i, p in right if p["team"] == b)
            changes.append((key, j, a, b, start, end))
    used = set()
    for n, (key, j, a, b, start, end) in enumerate(changes):
        if n in used:
            continue
        choices = []
        for m, (other, k, x, y, s, e) in enumerate(changes):
            if m in used or m == n or key[0] != other[0] or (x, y) != (b, a):
                continue
            lo, hi = max(start, s), min(end, e)
            if hi <= lo:
                continue
            first = dict(groups[key])
            second = dict(groups[other])
            for t in range(lo + 1, hi + 1):
                if t not in first or t not in second:
                    continue
                p, q = first[t], second[t]
                separation = dist(p["foot"], q["foot"]) / max(
                    1, p["box"][3], q["box"][3]
                )
                if separation < 0.6:
                    choices.append(
                        (separation + 0.025 * (t - lo) / fps, t, m, other, k)
                    )
        if choices:
            _, t, m, other, k = min(choices)
            used.update((n, m))
            for group, index in ((key, j), (other, k)):
                (side, left), (after, right) = pieces[group][index : index + 2]
                merged = left + right
                pieces[group][index : index + 2] = [
                    (side, [r for r in merged if r[0] < t]),
                    (after, [r for r in merged if r[0] >= t]),
                ]
    return pieces


def _velocity(rows, offset):
    i, p = rows[0]
    speeds = [
        (np.asarray(q["foot"]) - p["foot"] - offset[j] + offset[i]) / (j - i)
        for j, q in rows[1:10]
        if 2 <= abs(j - i) <= 12
    ]
    return np.median(speeds, axis=0) if speeds else np.zeros(2)


def _appearance(parts, path):
    # Compare multiple bands (hair, shirt, shorts and socks) over a few views
    # near each endpoint. Small crops are supporting evidence only.
    requests = defaultdict(list)
    for j, part in enumerate(parts):
        for i in sorted(
            set(range(0, min(12, len(part.rows)), 4))
            | set(range(len(part.rows) - 1, max(-1, len(part.rows) - 13), -4))
        ):
            t, p = part.rows[i]
            requests[t].append((j, p["box"]))
    for j, signature in _signatures(requests, path).items():
        parts[j].appearance = signature


def _signatures(requests, path):
    samples = defaultdict(list)
    video = cv2.VideoCapture(str(path))
    try:
        for t in range(max(requests, default=-1) + 1):
            if not video.grab():
                raise ValueError("Truncated T1 video")
            if t not in requests:
                continue
            ok, image = video.retrieve()
            if not ok:
                raise ValueError("Unreadable T1 frame")
            for j, (x, y, w, h) in requests[t]:
                if (
                    h < 18
                    or x < 1
                    or y < 1
                    or x + w >= image.shape[1] - 1
                    or y + h >= image.shape[0] - 1
                ):
                    continue
                crop = image[int(y) : int(y + h), int(x + 0.27 * w) : int(x + 0.73 * w)]
                if crop.size:
                    samples[j].append(
                        cv2.resize(crop, (1, 8), interpolation=cv2.INTER_AREA).astype(
                            float
                        )
                    )
    finally:
        video.release()
    return {j: np.median(views, axis=0) for j, views in samples.items()}


def _cost(a, b, fps):
    gap = b.start - a.end
    if a.epoch != b.epoch or not 0 < gap <= 1.6 * fps:
        return 2.0
    if a.team != b.team and "Unknown" not in (a.team, b.team):
        return 2.0
    uncertain = a.team not in TEAMS or b.team not in TEAMS
    if uncertain and gap > 0.4 * fps:
        return 2.0
    scale = abs(log(a.height / b.height))
    if scale > 0.52:
        return 2.0
    h = (a.height + b.height) / 2
    delta = b.first - a.last
    elapsed = gap / fps
    travel = np.linalg.norm(delta) / h
    # Extrapolate both endpoints after removing pan. Limit extrapolation
    # through long gaps where sprint direction may have changed.
    if travel > 0.42 + 5.0 * elapsed:
        return 2.0
    dt = min(gap, 0.68 * fps)
    residuals = [np.linalg.norm(delta - v * dt) / h for v in (a.outgoing, b.incoming)]
    error = 0.65 * min(residuals) + 0.35 * max(residuals)
    if error > 0.48 + 1.4 * elapsed:
        return 2.0
    difference = 0.35
    if a.appearance is not None and b.appearance is not None:
        difference = float(np.mean(abs(a.appearance - b.appearance))) / 50
        if difference > 1.45:
            return 2.0
    return (
        0.47 * error / (0.36 + elapsed)
        + 0.14 * travel / (0.4 + 2 * elapsed)
        + 0.30 * scale
        + 0.23 * difference
        + 0.18 * elapsed
        + 0.12 * uncertain
    )


def _links(parts, fps):
    # Disjoint paths with an explicit unmatched alternative. Decline a join
    # if a nearly equivalent global assignment exists.
    n = len(parts)
    cost = np.full((n, 2 * n), 0.91)
    for i, a in enumerate(parts):
        for j, b in enumerate(parts):
            cost[i, j] = _cost(a, b, fps)
    rows, cols = linear_sum_assignment(cost)
    best = cost[rows, cols].sum()
    links = {}
    for i, j in zip(rows, cols):
        if j >= n or cost[i, j] >= 0.91:
            continue
        saved = cost[i, j]
        cost[i, j] = 2.0
        alternate = linear_sum_assignment(cost)
        margin = cost[alternate].sum() - best
        cost[i, j] = saved
        if margin >= 0.075:
            links[int(j)] = int(i)
    return links


def _remap(frame, ids):
    for p in frame["players"]:
        p["id"] = ids[p["id"]]
    estimate = frame.get("ball_estimate", {})
    for field in ("player_id", "blocker"):
        if field in estimate:
            estimate[field] = ids[estimate[field]]


def _endpoint(rows, offsets, fps):
    """Estimate the foot and velocity from several views in a pan-stabilized frame."""
    t = rows[0][0]
    window = [(i, p) for i, p in rows[:12] if abs(i - t) <= round(0.44 * fps)]
    xy = np.array([p["foot"] - offsets[i] for i, p in window])
    dt = np.array([i - t for i, _ in window], float)
    height = max(1, float(np.median([p["box"][3] for _, p in window])))
    velocity = np.zeros(2)
    if len(window) >= 3:
        # Pairwise median slopes resist a single jittery box at the disappearance.
        a, b = np.triu_indices(len(window), 2)
        velocity = np.median((xy[b] - xy[a]) / (dt[b] - dt[a])[:, None], axis=0)
    foot = np.median(xy - dt[:, None] * velocity, axis=0)
    return foot, velocity, height


def _field_endpoint(rows, frames, fps):
    """Fit a robust local velocity in metres/s, including changes in zoom."""
    t = rows[0][0]
    samples = []
    for i, p in rows[:12]:
        if abs(i - t) > 0.44 * fps or not frames[i].get("pitch"):
            break
        x, y, z = np.reshape(frames[i]["pitch"]["h"], (3, 3)) @ [*p["foot"], 1]
        if z <= 1e-7 or not (-2 * z <= x <= 107 * z and -2 * z <= y <= 70 * z):
            break
        samples.append([(i - t) / fps, x / z, y / z])
    if len(samples) < 5:
        return None
    data = np.asarray(samples)
    dt, xy = data[:, 0], data[:, 1:]
    a, b = np.triu_indices(len(data), 3)
    v = np.median((xy[b] - xy[a]) / (dt[b] - dt[a])[:, None], axis=0)
    intercepts = xy - dt[:, None] * v
    point = np.median(intercepts, axis=0)
    if (
        np.linalg.norm(v) > 10.5
        or np.quantile(np.linalg.norm(intercepts - point, axis=1), 0.8) > 0.75
    ):
        return None
    return point, v


def _field_match(a, b, elapsed, appearance, scale):
    if a is None or b is None or appearance is None or appearance > 24:
        return None
    delta = b[0] - a[0]
    if np.linalg.norm(delta) > 0.9 + 9.5 * elapsed:
        return None
    # Forward and backward estimates must meet. A stationary nearby player
    # must not inherit a runner's ID just because the shirts are similar.
    step = min(elapsed, 1.6)
    residuals = [np.linalg.norm(delta - v * step) for v in (a[1], b[1])]
    bound = 1.1 + 1.75 * elapsed
    if max(residuals) > 1.65 * bound or np.mean(residuals) > bound:
        return None
    return (
        0.46 * np.mean(residuals) / bound
        + 0.18 * appearance / 24
        + 0.28 * scale
        + 0.08 * elapsed
    )


def _motion_returns(paths, sides, offset, frames, fps):
    """Recover short fragments using two-sided predictions relative to nearby players."""
    starts, ends = {}, {}
    for key, path in paths.items():
        samples = [row for part in path for row in part.rows]
        starts[key] = _endpoint(samples, offset, fps)
        ends[key] = _endpoint(samples[::-1], offset, fps)
    forward, backward = defaultdict(list), defaultdict(list)
    for old, (x, v, h) in ends.items():
        a = paths[old][-1]
        for new, (y, w, k) in starts.items():
            b = paths[new][0]
            gap = b.start - a.end
            if (
                not 1 < gap <= 1.3 * fps
                or a.epoch != b.epoch
                or sides[old] != sides[new]
            ):
                continue
            if any(
                f.get("cut") or not f["eligible"]
                for f in frames[a.end + 1 : b.start + 1]
            ):
                continue
            if max(len(a.rows), len(b.rows)) < 4 or abs(log(h / k)) > 0.35:
                continue
            if min(len(a.rows), len(b.rows)) < 3 and gap > 0.32 * fps:
                continue
            appearance = None
            if a.appearance is not None and b.appearance is not None:
                appearance = float(np.mean(abs(a.appearance - b.appearance)))
                if appearance > 29:
                    continue
            if gap > 0.65 * fps and (appearance is None or appearance > 19):
                continue
            # The displacement of nearby, continuously observed players
            # helps when zoom or a camera pan distorts constant velocity.
            base = {
                p["id"]: p["foot"] - offset[a.end] for p in frames[a.end]["players"]
            }
            peers = []
            for p in frames[b.start]["players"]:
                origin = base.get(p["id"])
                if origin is not None and p["id"] not in (a.source, b.source):
                    peers.append(
                        (dist(x, origin), p["foot"] - offset[b.start] - origin)
                    )
            peers.sort(key=lambda t: t[0])
            common = (
                np.median([d for _, d in peers[:4]], axis=0)
                if len(peers) >= 3
                else np.zeros(2)
            )
            blend = min(0.5, gap / fps * 0.6)
            errors = [
                np.linalg.norm(y - x - ((1 - blend) * s * gap + blend * common))
                for s in (v, w)
            ]
            bound = (h + k) * 0.5 * (0.43 + 1.1 * gap / fps)
            if max(errors) > 1.55 * bound or np.mean(errors) > bound:
                continue
            cost = (
                np.mean(errors) / bound
                + 0.6 * abs(log(h / k))
                + 0.15 * gap / fps
                + (appearance or 0) / 95
            )
            forward[old].append((cost, new))
            backward[new].append((cost, old))

    def choice(options):
        ranking = sorted(options)
        if (
            ranking
            and ranking[0][0] < 0.93
            and (len(ranking) == 1 or ranking[1][0] - ranking[0][0] > 0.19)
        ):
            return ranking[0][1]
        return None

    return {
        new: old
        for old, values in forward.items()
        if (new := choice(values)) is not None and choice(backward[new]) == old
    }


def _lost_links(parts, ids, sides, offset, frames, fps):
    """Give unmatched starts one chance to reacquire a dormant same-team path."""
    paths = defaultdict(list)
    for part, pid in zip(parts, ids, strict=True):
        if sides[pid] in TEAMS:
            paths[pid].append(part)
    starts, ends = {}, {}
    field_start, field_end = {}, {}
    for pid, path in paths.items():
        rows = [row for part in path for row in part.rows]
        if len(rows) >= 3:
            starts[pid] = _endpoint(rows, offset, fps)
            ends[pid] = _endpoint(rows[::-1], offset, fps)
            field_start[pid] = _field_endpoint(rows, frames, fps)
            field_end[pid] = _field_endpoint(rows[::-1], frames, fps)
    costs = defaultdict(list)
    alternatives = defaultdict(list)
    for old, (foot, velocity, height) in ends.items():
        a = paths[old][-1]
        for new, (entry, incoming, size) in starts.items():
            b = paths[new][0]
            gap = b.start - a.end
            if not 1 < gap <= 3 * fps or sides[old] != sides[new] or a.epoch != b.epoch:
                continue
            elapsed = gap / fps
            scale = abs(log(size / height))
            if scale > 0.38:
                continue
            appearance = None
            if a.appearance is not None and b.appearance is not None:
                appearance = float(np.mean(abs(a.appearance - b.appearance)))
                if appearance > 35:
                    continue
            field_cost = _field_match(
                field_end[old], field_start[new], elapsed, appearance, scale
            )
            if field_cost is not None and not any(
                not f["eligible"] or f.get("cut")
                for f in frames[a.end + 1 : b.start + 1]
            ):
                costs[new].append((field_cost, old))
                alternatives[old].append((field_cost, new))
            # Compare the returning track to a forward prediction and check
            # whether its motion also leads back to the lost player.
            h = (height + size) / 2
            delta = entry - foot
            if np.linalg.norm(delta) / h > 0.40 + 5.0 * elapsed:
                continue
            dt = min(gap, 1.25 * fps)
            errors = [np.linalg.norm(delta - v * dt) / h for v in (velocity, incoming)]
            residual = 0.65 * errors[0] + 0.35 * errors[1]
            if max(errors) > 0.52 + 1.7 * elapsed or residual > 0.36 + 1.0 * elapsed:
                continue
            # For longer gaps require additional identity evidence. Project
            # measured feet only, never add predicted boxes to the timeline.
            if elapsed > 1.0:
                if appearance is None or appearance > 22:
                    continue
                points = []
                for i, p in (a.rows[-1], b.rows[0]):
                    pitch = frames[i].get("pitch")
                    if pitch:
                        x, y, z = np.reshape(pitch["h"], (3, 3)) @ [*p["foot"], 1]
                        if z > 0 and -2 * z <= x <= 107 * z and -2 * z <= y <= 70 * z:
                            points.append((x / z, y / z))
                if len(points) != 2 or dist(*points) > min(15, 1.5 + 8 * elapsed):
                    continue
            score = (
                0.52 * residual / (0.36 + elapsed)
                + 0.35 * scale
                + 0.20 * (appearance if appearance is not None else 22) / 35
                + 0.10 * elapsed
            )
            costs[new].append((score, old))
            alternatives[old].append((score, new))
    links = {}
    for new, choices in costs.items():
        score, old = min(choices)
        # Decline a near tie in either direction, including two new players
        # competing for one lost player. Active IDs never enter this assignment.
        if score > 0.69 or any(v < score + 0.12 for v, k in choices if k != old):
            continue
        if any(v < score + 0.12 for v, k in alternatives[old] if k != new):
            continue
        links[new] = old
    for new, old in _motion_returns(paths, sides, offset, frames, fps).items():
        if new not in links and old not in links.values():
            links[new] = old
    return links


def bridge_players(frames, offsets, clip):
    """Draw a separate, bounded foot estimate between two views of the same ID.

    Never feed these points into player detection, kit votes or possession.
    """
    paths = defaultdict(list)
    fps = clip["fps"]
    for i, f in enumerate(frames):
        f.pop("player_estimates", None)
        for p in f["players"]:
            if p["team"] in TEAMS:
                paths[p["id"], p["team"]].append((i, p))
    total = 0
    for (pid, team), path in paths.items():
        for j, ((a, first), (b, last)) in enumerate(itertools.pairwise(path)):
            span = b - a
            if (
                span <= 1
                or span - 1 > round(0.96 * fps)
                or any(
                    not f["eligible"]
                    or f.get("cut")
                    or (f["frame"] != b and any(p["id"] == pid for p in f["players"]))
                    for f in frames[a + 1 : b + 1]
                )
            ):
                continue
            left = path[max(0, j - 7) : j + 1][::-1]
            right = path[j + 1 : j + 9]
            if (
                min(len(left), len(right)) < 3
                or left[2][0] < a - 4
                or right[2][0] > b + 4
            ):
                continue
            x = first["foot"] - offsets[a]
            y = last["foot"] - offsets[b]
            fit_x, v, h = _endpoint(left, offsets, fps)
            fit_y, u, k = _endpoint(right, offsets, fps)
            scale = (h + k) / 2
            # A clipped detection on the edge of the overlap can pull
            # the last foot point away from the runner. Bound the correction.
            if max(dist(x, fit_x), dist(y, fit_y)) <= 0.30 * scale:
                x = (x + fit_x) / 2
                y = (y + fit_y) / 2
            if abs(log(h / k)) > 0.35 or np.linalg.norm(y - x) > scale * (
                0.32 + 5 * span / fps
            ):
                continue
            residual = max(np.linalg.norm(y - x - vel * span) for vel in (v, u))
            if residual > scale * (0.34 + 1.8 * span / fps):
                continue
            pending = []
            for i in range(a + 1, b):
                t = (i - a) / span
                # Hermite bridge with measured endpoint velocity and pan.
                along = t * t * (3 - 2 * t)
                curve = t * (1 - t) * span * ((1 - t) * v - t * u)
                foot = x + (y - x) * along + curve + offsets[i]
                if not (0 <= foot[0] < clip["width"] and 0 <= foot[1] < clip["height"]):
                    break
                pending.append(
                    {
                        "id": pid,
                        "team": team,
                        "foot": foot.tolist(),
                        "start": a,
                        "end": b,
                    }
                )
            else:
                for index, p in enumerate(pending, a + 1):
                    frames[index].setdefault("player_estimates", []).append(p)
                    total += 1
    return total


def _roster(frames, counts, fps, participants=(), events=(), clip=None):
    """Reserve one number per supported path for the entire short clip."""
    votes = {team: Counter() for team in TEAMS}
    for f in frames:
        for p in f["players"]:
            if p["team"] in votes:
                votes[p["team"]][p["id"]] += 1
    roster = {}
    for side, team in enumerate(TEAMS):
        # Prefer sustained kit evidence over fleeting detections. Reserve
        # 1-11 for A and 12-22 for B, leaving other tracks unassigned.
        candidates = [
            key for key, n in votes[team].items() if n >= max(3, round(0.2 * fps))
        ]
        candidates.sort(key=lambda k: (-votes[team][k], -counts[k], k))
        # Preserve stable numbers for the established paths. Prefer an
        # identified passer or receiver to a fringe track without a contact.
        for key in candidates[11:]:
            if key not in participants:
                continue
            for idx in range(10, -1, -1):
                if candidates[idx] not in participants:
                    candidates[idx] = key
                    break
        for number, key in enumerate(candidates[:11], 1 + side * 11):
            roster[str(key)] = number
    # Keep established numbers where possible. A short-lived player can use
    # a free number after its previous track has left the field of view.
    from src.vision.t1_roster import MatchRoster

    timeline = MatchRoster(clip)
    previous = {}
    for i, f in enumerate(frames):
        timeline.observe({**f, "frame": i})
        for p in f["players"]:
            if p.get("roster_number") is not None:
                previous.setdefault(str(p["id"]), p["roster_number"])
    stats = {"clip_stats": {"events": events}}
    timeline.assign(stats, roster | previous, participants)
    roster = stats["roster"]
    for f in frames:
        for p in f["players"]:
            p["roster_number"] = roster.get(str(p["id"]))
    return roster


def number_participants(result, fps, clip=None):
    frames = result["frames"]
    summary = result["summary"]
    counts = Counter(p["id"] for f in frames for p in f["players"])
    participants = {
        e[k]
        for e in summary["clip_stats"]["events"]
        for k in ("player_id", "receiver_id")
    }
    controlled = Counter(f.get("owner") for f in frames)
    participants.update(
        pid
        for pid, n in controlled.items()
        if pid is not None and n >= max(4, round(0.28 * fps))
    )
    summary["roster"] = _roster(
        frames, counts, fps, participants, summary["clip_stats"]["events"], clip
    )


def restore_sources(result):
    """Allow kit and identity refreshes to start from the original tracker."""
    for f in result["frames"]:
        _remap(f, {p["id"]: p.get("source_id", p["id"]) for p in f["players"]})


def camera_motion(frames, clip, preview):
    """Prefer the robust field transform to the detector's noisy global pan."""
    path = preview.with_name("pitch-camera-v5.json") if preview else None
    if path and path.exists():
        cache = json.loads(path.read_text())
        if cache["sha256"] != clip["sha256"] or len(cache["steps"]) != len(frames):
            raise ValueError("Mismatched camera motion")
        center = np.array([clip["width"] / 2, clip["height"] / 2, 1.0])
        for f, step in zip(frames, cache["steps"], strict=True):
            if step is not None:
                xy = np.asarray(step) @ center
                f["field_pan"] = (xy[:2] / xy[2] - center[:2]).tolist()
    return np.cumsum([f.get("field_pan", f["pan"]) for f in frames], axis=0)


def _names(mapping):
    # Retain the best-supported original number for each continuous path.
    votes = Counter((pid, raw) for frame in mapping for raw, pid in frame.items())
    names = {}
    used = set()
    fresh = max((raw for _, raw in votes), default=0) + 1
    for (pid, raw), _ in votes.most_common():
        if pid not in names and raw not in used:
            names[pid] = raw
            used.add(raw)
    for pid, raw in votes:
        if pid not in names:
            names[pid] = fresh
            fresh += 1
    return names


def _pair_turn(shared, t, fps):
    """Test both assignments using relative motion, which cancels camera pan."""
    radius = round(0.48 * fps)
    wings = []
    for direction in (-1, 1):
        # Learn motion on separated boxes only. Foot positions are unreliable
        # while the detector sees one player through the other.
        times = [
            i
            for age in range(1, radius + 1)
            if (i := t + direction * age) in shared
            and np.linalg.norm(shared[i]) >= 0.42
        ][:7]
        if len(times) < 3:
            return None
        dt = np.array(times) - t
        points = np.array([shared[i] for i in times])
        velocity, intercept = np.linalg.lstsq(
            np.column_stack((dt, np.ones(len(dt)))), points, rcond=None
        )[0]
        residual = points - intercept - dt[:, None] * velocity
        if np.median(np.linalg.norm(residual, axis=1)) > 0.09:
            return None
        wings.append((velocity, intercept, dt, points))

    # Both extrapolations must prefer the opposite continuation. A real
    # near miss usually retains the same transverse offset on both sides.
    for (v, b, _, _), (_, _, dt, points) in (wings, wings[::-1]):
        expected = b + dt[:, None] * v
        keep = np.median(np.linalg.norm(expected - points, axis=1))
        swap = np.median(np.linalg.norm(expected + points, axis=1))
        if swap > 0.42 or keep - swap < 0.46:
            return None
    v, b, before, _ = wings[0]
    u, a, after, _ = wings[1]
    dv = (v - u) / 2
    if np.linalg.norm(dv) * fps < 1.1:
        return None
    crossing = float((a - b) @ dv / (2 * (dv @ dv)))
    if not before[0] < crossing < after[0] or np.linalg.norm(b + v * crossing) > 0.24:
        return None
    # Place the handoff where the observed paths best match the two
    # continuations. Missing boxes stay missing.
    times = [i for i in shared if before[0] <= i - t <= after[0]]

    def error(cut):
        return sum(
            np.linalg.norm(
                shared[i] - (b + v * (i - t) if i < cut else a + u * (i - t))
            )
            for i in times
        )

    return min(
        range(t + before[0] + 1, t + after[0] + 1),
        key=lambda i: (error(i), abs(i - t - crossing)),
    )


def _appearance_veto(frames, mapping, events, fps, preview):
    """Distinct appearance that stays with the current IDs vetoes a swap."""
    if not events or preview is None:
        return set()
    requests = defaultdict(list)
    for t, x, y in events:
        for sign in (-1, 1):
            for age in range(round(0.20 * fps), round(0.55 * fps), 2):
                i = t + sign * age
                if not 0 <= i < len(frames):
                    continue
                pair = {mapping[i][p["id"]]: p for p in frames[i]["players"]}
                if x not in pair or y not in pair:
                    continue
                for key in (x, y):
                    p = pair[key]
                    if all(
                        other == key or dist(p["foot"], q["foot"]) > 0.55 * p["box"][3]
                        for other, q in pair.items()
                    ):
                        requests[i].append(((t, key, sign), p["box"]))
    signatures = _signatures(requests, preview)
    rejected = set()
    for t, x, y in events:
        if all((t, k, s) in signatures for k in (x, y) for s in (-1, 1)):

            def difference(a, b, time=t):
                return np.mean(abs(signatures[time, a, -1] - signatures[time, b, 1]))

            if (
                difference(x, y) + difference(y, x)
                > difference(x, x) + difference(y, y) + 12
            ):
                rejected.add((t, x, y))
    return rejected


def _resolve_teammates(frames, mapping, sides, fps, preview=None):
    """Repair same-kit bounces after fragment linking, before naming paths."""
    pairs = defaultdict(dict)
    close = defaultdict(list)
    for i, (frame, ids) in enumerate(zip(frames, mapping, strict=True)):
        players = {ids[p["id"]]: p for p in frame["players"]}
        for x, y in itertools.combinations(sorted(players), 2):
            if sides[x] not in TEAMS or sides[x] != sides[y]:
                continue
            a, b = players[x], players[y]
            h = max(1, (a["box"][3] + b["box"][3]) / 2)
            if dist(a["foot"], b["foot"]) > 3 * h:
                continue
            delta = np.subtract(a["foot"], b["foot"]) / h
            pairs[x, y][i] = delta
            if np.linalg.norm(delta) < 0.52:
                close[x, y].append(i)
    events = []
    # The tracker can lose one or both boxes for the entire overlap. Test
    # the middle of short absences bounded by two nearby, separated views.
    for pair, shared in pairs.items():
        for start, end in itertools.pairwise(shared):
            if not 2 <= end - start <= round(0.32 * fps):
                continue
            if max(np.linalg.norm(shared[start]), np.linalg.norm(shared[end])) >= 0.95:
                continue
            middle = (start + end) // 2
            if not any(abs(i - middle) <= round(0.48 * fps) for i in close[pair]):
                close[pair].append(middle)
    for pair, times in close.items():
        shared = pairs[pair]
        # Treat repeated overlaps as one encounter.
        for t in times:
            nearby = [i for i in times if abs(t - i) <= round(0.48 * fps)]
            if t != min(nearby, key=lambda i: np.linalg.norm(shared.get(i, (0, 0)))):
                continue
            cut = _pair_turn(shared, t, fps)
            if cut is not None:
                events.append((int(cut), *pair))
    # A three-way tangle is ambiguous. Decline conflicting changes.
    accepted = []
    vetoed = _appearance_veto(frames, mapping, events, fps, preview)
    for t, x, y in sorted(events):
        if (t, x, y) in vetoed:
            continue
        if any(
            abs(t - u) <= round(0.48 * fps) and {x, y} & {a, b}
            for u, a, b in events
            if (u, a, b) != (t, x, y)
        ):
            continue
        accepted.append((t, x, y))
    names = {key: key for key in sides}
    changes = iter(accepted)
    event = next(changes, None)
    for i, ids in enumerate(mapping):
        while event and event[0] == i:
            _, x, y = event
            names[x], names[y] = names[y], names[x]
            event = next(changes, None)
        for raw, pid in ids.items():
            ids[raw] = names[pid]
    return accepted


def stabilize(result, clip, preview=None):
    frames = result["frames"]
    result["summary"].pop("returns", None)
    result["summary"].pop("reid_sha256", None)
    restore_sources(result)
    groups = defaultdict(list)
    offset = camera_motion(frames, clip, preview)
    piece = Counter()
    epoch = 0
    filtered = 0
    for i, f in enumerate(frames):
        filtered = 0 if f["eligible"] else filtered + 1
        if i and (
            filtered > round(0.16 * clip["fps"])
            or dist(f.get("field_pan", f["pan"]), (0, 0)) > 0.12 * clip["width"]
            or f.get("cut")
        ):
            epoch += 1
        for p in f["players"]:
            p.pop("reacquired_after", None)
            p["source_id"] = p["id"]
            key = p["id"]
            items = groups[epoch, key, piece[key]]
            if items:
                j, prev = items[-1]
                delta = p["foot"] - offset[i] - (prev["foot"] - offset[j])
                if np.linalg.norm(delta) > max(p["box"][3], prev["box"][3]) * (
                    0.48 + 5 * (i - j) / clip["fps"]
                ):
                    piece[key] += 1
            groups[epoch, key, piece[key]].append((i, p))
    parts = []
    for (epoch, key, _), runs in _crossings(groups, clip["fps"]).items():
        for team, segment in runs:
            start, a = segment[0]
            end, b = segment[-1]
            parts.append(
                Fragment(
                    key,
                    team,
                    segment,
                    start,
                    end,
                    epoch,
                    a["foot"] - offset[start],
                    b["foot"] - offset[end],
                    _velocity(segment, offset),
                    _velocity(segment[::-1], offset),
                    max(1, float(np.median([p["box"][3] for _, p in segment]))),
                )
            )
    parts.sort(key=lambda p: (p.start, p.source))
    if preview is not None:
        _appearance(parts, preview)
    links = _links(parts, clip["fps"])
    fresh = max((p.source for p in parts), default=0) + 1
    ids = []
    sides = {}
    used = set()
    mapping = [{} for _ in frames]
    for j, part in enumerate(parts):
        prev = links.get(j)
        # An unknown fragment cannot bridge two opposing kits.
        if (
            prev is not None
            and sides[ids[prev]] not in ("Unknown", part.team)
            and part.team != "Unknown"
        ):
            prev = None
        if prev is not None:
            pid = ids[prev]
        elif part.source not in used:
            pid = part.source
        else:
            pid = fresh
            fresh += 1
        used.add(pid)
        ids.append(pid)
        if part.team != "Unknown" or pid not in sides:
            sides[pid] = part.team
        for i, p in part.rows:
            mapping[i][part.source] = pid
    returns = _lost_links(parts, ids, sides, offset, frames, clip["fps"])
    ends = {pid: part.end for pid, part in zip(ids, parts, strict=True)}
    marked = set()
    for pid, part in zip(ids, parts, strict=True):
        if pid in returns and pid not in marked:
            part.rows[0][1]["reacquired_after"] = part.start - ends[returns[pid]] - 1
            marked.add(pid)
    for remap in mapping:
        for raw, pid in remap.items():
            while pid in returns:
                pid = returns[pid]
            remap[raw] = pid
    repairs = _resolve_teammates(frames, mapping, sides, clip["fps"], preview)
    names = _names(mapping)
    proximity = Possession()
    counts = Counter()
    seen = {}
    for f, remap in zip(frames, mapping, strict=True):
        if len(set(remap.values())) != len(f["players"]):
            raise ValueError("Overlapping player identities")
        _remap(f, {key: names[pid] for key, pid in remap.items()})
        counts.update(names[pid] for pid in remap.values())
        i = f["frame"]
        for p in f["players"]:
            previous = seen.get(p["id"])
            foot = p["foot"] - offset[i]
            p["residual_px_s"] = None
            if previous is not None:
                j, prior = previous
                p["residual_px_s"] = ((foot - prior) * clip["fps"] / (i - j)).tolist()
            seen[p["id"]] = (i, foot)
        # Legacy pixel support for ball recovery is separate from control.
        support = proximity.step(
            [dict(p, team=p.get("shirt", p["team"])) for p in f["players"]],
            f["ball"]["center"] if f["ball"] else None,
        )
        f.update(
            nearest=proximity.nearest,
            streak=proximity.streak,
            proximity_support=support,
        )
    summary = result["summary"]
    summary.update(
        player_estimates=bridge_players(frames, offset, clip),
        tracks=len(counts),
        roster=_roster(frames, counts, clip["fps"], clip=clip),
        predicted_returns=len(returns),
        short_tracks=sum(n <= 3 for n in counts.values()),
        longest_streak=max((f["streak"] for f in frames), default=0),
        source_tracks=len({part.source for part in parts}),
        identity_links=len(parts) - len(counts),
        teammate_repairs=len(repairs),
        source_kit_splits=summary.get("kit_splits")
        or summary.get("source_kit_splits", []),
        kit_splits=[],
    )
