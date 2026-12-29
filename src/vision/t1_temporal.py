"""Offline ball recovery. Original detector selections and ownership are immutable."""

from itertools import groupby, pairwise
from math import dist, hypot

import cv2
import numpy as np

from src.vision.t1 import associate
from src.vision.t1_occlusion import infer


def search_crops(rows, clip):
    """Fixed native-pixel window per triple, positioned using only primary hits."""
    width, height = clip["width"], clip["height"]
    w, h = width // 2, height // 2
    limit = round(0.85 * clip["fps"])
    offsets = np.cumsum([r["pan"] for r in rows], axis=0)
    crops = {}
    for i, row in enumerate(rows):
        if (
            i < 2
            or row["ball"]
            or not row["eligible"]
            or not all(x["eligible"] for x in rows[i - 2 : i])
            or row.get("cut")
            or rows[i - 1].get("cut")
        ):
            continue
        origins = []
        weights = []
        for sign in (-1, 1):
            for age in range(1, limit + 1):
                j = i + age * sign
                if (
                    not 0 <= j < len(rows)
                    or not rows[j]["eligible"]
                    or rows[max(j, j - sign)].get("cut")
                ):
                    break
                if rows[j]["ball"]:
                    origins.append(rows[j]["ball"]["center"] - offsets[j] + offsets[i])
                    weights.append(1 / age)
                    break
        if origins:
            x, y = np.average(origins, axis=0, weights=weights)
            crops[str(i)] = [
                max(0, min(width - w, round(x - w / 2))),
                max(0, min(height - h, round(y - h / 2))),
                w,
                h,
            ]
    return crops


def _break(previous, row, width):
    if (
        row.get("cut")
        or not previous["eligible"]
        or not row["eligible"]
        or row["frame"] != previous["frame"] + 1
    ):
        return True
    before = {p["id"] for p in previous["players"]}
    after = {p["id"] for p in row["players"]}
    return hypot(*row["pan"]) > 0.12 * width or (
        min(len(before), len(after)) >= 3 and not before.intersection(after)
    )


def _measure(row):
    return row["ball"] or row.get("ball_recovery")


def _select(rows, offsets, unit):
    # Lock the original observations and link the remaining peaks at both
    # scales. Rank bonuses are internal and never replace detector scores.
    layers = []
    for row in rows:
        options = []
        if row["ball"]:
            options = [dict(row["ball"], score=1.0)]
        else:
            scales = [row.get("candidates", []), row.get("rescan", [])]
            for j, pool in enumerate(scales):
                for c in pool:
                    if c["score"] < 0.065:
                        continue
                    corroborated = any(
                        dist(c["center"], other["center"]) < 0.65 * unit
                        for other in scales[1 - j]
                    )
                    options.append(
                        dict(
                            c,
                            score=c["score"] + (0.08 if corroborated else 0),
                            original=c,
                            scale=(960, 1280)[j],
                            both=corroborated,
                        )
                    )
        layers.append({"eligible": True, "pan": row["pan"], "candidates": options})
    hits = associate(layers, 0.065)
    for i, hit in enumerate(hits):
        if not hit or rows[i]["ball"]:
            continue
        c = hit["original"]
        # Require nearby image evidence at a different time. Prefer an
        # agreement from both sides over a single weak continuation.
        point = c["center"] - offsets[i]
        neighbours = []
        for sign in (-1, 1):
            for age in (1, 2, 3):
                k = i + sign * age
                if not 0 <= k < len(rows):
                    break
                if hits[k]:
                    delta = (hits[k]["center"] - offsets[k] - point) / (k - i)
                    if np.linalg.norm(delta) <= unit * 2.3:
                        neighbours.append((delta, age))
                    break
        if not neighbours:
            continue
        paired = (
            len(neighbours) == 2
            and np.linalg.norm(neighbours[0][0] - neighbours[1][0]) < 1.45 * unit
        )
        if not paired and (
            c["score"] < (0.12 if hit["both"] else 0.21)
            or min(n[1] for n in neighbours) > 1
        ):
            continue
        if c["score"] < 0.10 and not (
            hit["both"]
            or (
                paired
                and np.linalg.norm(neighbours[0][0] - neighbours[1][0]) < 0.65 * unit
            )
        ):
            continue
        rows[i]["ball_recovery"] = dict(c, scale=hit["scale"], both=hit["both"])
    # Trace each weak chain back to an original observation. A sequence
    # of peaks on a spectator or a sock cannot self-confirm a new track.
    supported = set()
    for direction in (1, -1):
        prior = None
        for k in range(len(rows)) if direction == 1 else reversed(range(len(rows))):
            if rows[k]["ball"]:
                prior = origin = k
            elif hit := rows[k].get("ball_recovery"):
                if prior is None or abs(k - prior) > 3 or abs(k - origin) > 12:
                    continue
                displacement = (hit["center"] - offsets[k]) - (
                    _measure(rows[prior])["center"] - offsets[prior]
                )
                if np.linalg.norm(displacement) <= unit * (1.7 * abs(k - prior) + 0.45):
                    supported.add(k)
                    prior = k
    for i, row in enumerate(rows):
        if i not in supported:
            row.pop("ball_recovery", None)
        else:
            row.pop("ball_estimate", None)


def _bracketed_peaks(rows, offsets, unit, fps):
    """Look in a narrow motion corridor between fixed image measurements.

    Use the original pools, including peaks below the global association
    threshold. Never let a new weak peak extend its own support window.
    """
    hits = [i for i, row in enumerate(rows) if _measure(row)]
    for left, right in pairwise(hits):
        span = right - left
        if not 2 <= span <= round(0.56 * fps):
            continue
        if not (rows[left]["ball"] or rows[right]["ball"]):
            continue
        start = _measure(rows[left])["center"] - offsets[left]
        velocity = (_measure(rows[right])["center"] - offsets[right] - start) / span
        if np.linalg.norm(velocity) > 2.3 * unit:
            continue
        for i in range(left + 1, right):
            row = rows[i]
            target = start + (i - left) * velocity + offsets[i]
            options = []
            pools = [row.get("candidates", []), row.get("rescan", [])]
            for j, pool in enumerate(pools):
                for hit in pool:
                    delta = dist(hit["center"], target) / unit
                    if hit["score"] < 0.025 or delta > 0.75:
                        continue
                    # A jersey number can follow a smooth, ball-like path.
                    u, v = hit["center"]
                    if any(
                        x + 0.15 * w < u < x + 0.85 * w
                        and y + 0.1 * h < v < y + 0.56 * h
                        for x, y, w, h in (p["box"] for p in row["players"])
                    ):
                        continue
                    both = any(
                        dist(hit["center"], other["center"]) < 0.45 * unit
                        for other in pools[1 - j]
                        if other["score"] >= 0.025
                    )
                    if not both and (delta > 0.55 or hit["score"] < 0.05 or span > 10):
                        continue
                    # Do not upgrade a marginal single-scale sideline peak
                    # when its ground projection falls outside the field.
                    if not both and hit["score"] < 0.1 and row.get("pitch"):
                        x, y, z = np.reshape(row["pitch"]["h"], (3, 3)) @ [u, v, 1]
                        if z <= 0 or not (-z <= x <= 106 * z and -z <= y <= 69 * z):
                            continue
                    options.append(
                        (
                            hit["score"] + 0.1 * both - 0.2 * delta,
                            dict(hit, scale=(960, 1280)[j], both=both),
                        )
                    )
            if options:
                yield row["frame"], max(options, key=lambda x: x[0])[1]


def _context_peaks(rows, offsets, unit, fps):
    """Search forward and backward from measured endpoints independently.

    Reverse peaks never extend their own horizon. Use a narrow chord between
    observations or require agreement with a measured velocity and a second
    frame. Scores stay in detector space even when another pass agrees.
    """
    measured = [i for i, f in enumerate(rows) if _measure(f)]
    radius = round(0.36 * fps)
    for left, right in pairwise([-1, *measured, len(rows)]):
        if right - left <= 1:
            continue
        ends = []
        for j, sign in ((left, -1), (right, 1)):
            if 0 <= j < len(rows):
                origin = _measure(rows[j])["center"] - offsets[j]
                v, n = _history(rows, offsets, j, sign, 6, unit)
                ends.append((j, origin, v, n))
        if not ends or not any(rows[j]["ball"] or n >= 3 for j, _, _, n in ends):
            continue
        for i in range(left + 1, right):
            row = rows[i]
            # The input consists of three consecutive images in this shot.
            pools = {
                "reverse": row.get("reverse", []) if i + 2 < len(rows) else [],
                "local": row.get("local", []) if i >= 2 else [],
            }
            if not any(pools.values()):
                continue
            targets = []
            if len(ends) == 2 and right - left <= round(0.8 * fps):
                velocity = (ends[1][1] - ends[0][1]) / (right - left)
                if np.linalg.norm(velocity) < 2.3 * unit:
                    targets.append((ends[0][1] + velocity * (i - left), 0.85, True))
            for j, origin, v, n in ends:
                age = abs(i - j)
                if v is not None and n >= 3 and age <= radius:
                    targets.append((origin + v * (i - j), 0.58 + 0.15 * age, False))
            if not targets:
                continue
            options = []
            for mode, hit in ((key, p) for key, pool in pools.items() for p in pool):
                u, v = hit["center"]
                if any(
                    x + 0.1 * w < u < x + 0.9 * w and y + 0.08 * h < v < y + 0.82 * h
                    for x, y, w, h in (p["box"] for p in row["players"])
                ):
                    continue
                if row.get("pitch"):
                    x, y, z = np.reshape(row["pitch"]["h"], (3, 3)) @ [u, v, 1]
                    if z <= 0 or not (-2 * z <= x <= 107 * z and -2 * z <= y <= 70 * z):
                        continue
                point = hit["center"] - offsets[i]
                delta, one_sided = min(
                    (dist(point, t) / (unit * bound), not two)
                    for t, bound, two in targets
                )
                if delta > 1:
                    continue
                agreement = any(
                    dist(hit["center"], p["center"]) < 0.48 * unit
                    and p["score"] >= 0.025
                    for pool in (
                        row.get("candidates", []),
                        row.get("rescan", []),
                        pools["reverse" if mode == "local" else "local"],
                    )
                    for p in pool
                )
                if not agreement and (hit["score"] < 0.11 or delta > 0.72):
                    continue
                if one_sided:
                    if not agreement and hit["score"] < 0.23:
                        continue
                    # Require another nearby response in a separate frame.
                    if not any(
                        dist(point, p["center"] - offsets[k]) < 1.9 * unit
                        for k in (i - 1, i + 1)
                        if 0 <= k < len(rows)
                        for p in (
                            [_measure(rows[k])]
                            if _measure(rows[k])
                            else rows[k].get(mode, [])
                        )
                    ):
                        continue
                options.append(
                    (
                        hit["score"] + 0.12 * agreement - 0.2 * delta,
                        dict(
                            hit,
                            scale=960,
                            both=False,
                            view=mode,
                            corroborated=agreement,
                        ),
                    )
                )
            if options:
                yield row["frame"], max(options, key=lambda pair: pair[0])[1]


def _compact_ball(image, hit):
    """Require a compact bright component for extra weak peaks on white/yellow balls."""
    x, y = map(round, hit["center"])
    radius = round(sum(hit["bbox"][2:]) / 4)
    size = 2 * radius
    if (
        radius < 2
        or x < size
        or y < size
        or x + size > image.shape[1]
        or y + size > image.shape[0]
    ):
        return False
    patch = cv2.resize(image[y - size : y + size, x - size : x + size], (40, 40))
    if not hit.get("both"):
        # Single-scale extras need local turf evidence. Sideline flags and
        # stadium graphics can be bright and compact too.
        blue, green, red = cv2.split(patch.astype(float))
        if np.mean((green > red + 8) & (green > blue + 8)) < 0.12:
            return False
    # Both green and red are high on white or yellow, but rarely on turf.
    light = np.minimum(patch[:, :, 2], patch[:, :, 1]).astype(float)
    v, u = np.indices(light.shape) - 19.5
    distance = np.hypot(u, v)
    peak = np.quantile(light[distance < 7], 0.7)
    background = np.median(light[distance > 13])
    if peak - background < 30:
        return False
    mask = light > max(125, background + 0.52 * (peak - background))
    _, labels = cv2.connectedComponents(mask.astype(np.uint8))
    center = labels[distance < 6]
    if not center.any():
        return False
    component = labels == np.bincount(center[center > 0]).argmax()
    if not 50 <= component.sum() <= 420 or distance[component].max() > 18:
        return False
    # Reject a long sock, line or advertising strip crossing the search window.
    points = np.column_stack([u[component], v[component]])
    major, minor = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    return bool(major < 1.85 * minor and np.linalg.norm(points.mean(axis=0)) < 7)


def _check_peaks(rows, preview, peaks):
    if not peaks:
        return
    video = cv2.VideoCapture(str(preview))
    try:
        for i in range(max(peaks) + 1):
            if not video.grab():
                raise ValueError("Truncated ball preview")
            if i not in peaks:
                continue
            ok, image = video.retrieve()
            if not ok or rows[i]["frame"] != i:
                raise ValueError("Invalid ball preview timeline")
            if _compact_ball(image, peaks[i]):
                rows[i]["ball_recovery"] = peaks[i]
                rows[i].pop("ball_estimate", None)
    finally:
        video.release()


def _reacquire_candidates(image, row, unit):
    """Gather compact, turf-adjacent detector peaks outside player torsos."""
    pools = {
        "wide": 1920,
        "rescan": 1280,
        "local": 960,
        "reverse": 960,
        "candidates": 960,
    }
    votes = []
    for mode, scale in pools.items():
        for hit in row.get(mode, []):
            x, y = hit["center"]
            if hit["score"] < 0.05 or any(
                u < x < u + w and v < y < v + 0.60 * h
                for u, v, w, h in (p["box"] for p in row["players"])
            ):
                continue
            compact = _compact_ball(image, hit)
            if not compact and hit["score"] < 0.12:
                continue
            value = dict(hit, scale=scale, both=False, reacquired=True, compact=compact)
            if mode in ("local", "reverse", "wide"):
                value["view"] = mode
            votes.append((mode, value))
    # Multiple views at one time are still just one observation.
    unique = []
    for mode, hit in sorted(votes, key=lambda v: -v[1]["score"]):
        if any(dist(p["center"], hit["center"]) < 0.42 * unit for p in unique):
            continue
        hit["corroborated"] = any(
            other != mode and dist(hit["center"], p["center"]) < 0.42 * unit
            for other, p in votes
        )
        unique.append(hit)
    return unique


def _moving_runs(layers, offsets, unit):
    """Reacquire from a local trajectory even with no primary detection nearby.

    Fit velocity to pairs of measured points and require independent support
    on other frames. Never reuse predictions or output as input.
    """
    for i, candidates in enumerate(layers):
        scores = []
        for hit in candidates:
            origin = hit["center"] - offsets[i]
            nearby = [
                (j - i, p["center"] - offsets[j] - origin, p)
                for j in range(max(0, i - 8), min(len(layers), i + 9))
                if j != i
                for p in layers[j]
            ]
            best = 0
            for step, delta, _ in nearby:
                if abs(step) < 2:
                    continue
                velocity = delta / step
                speed = np.linalg.norm(velocity) / unit
                if not 0.12 < speed < 2.65:
                    continue
                support = {0: hit}
                for dt, shift, other in nearby:
                    if np.linalg.norm(shift - dt * velocity) <= unit * (
                        0.31 + 0.045 * abs(dt)
                    ):
                        support.setdefault(dt, other)
                if len(support) < 4 or not ({-1, 1} & support.keys()):
                    continue
                confirmed = [dt for dt, p in support.items() if p["compact"]]
                if len(confirmed) < 4 or max(np.diff(sorted(support))) > 3:
                    continue
                if speed < 0.50 and len(confirmed) < 6:
                    continue
                if not hit["compact"] and not (min(confirmed) < 0 < max(confirmed)):
                    continue
                strong = sum(support[t]["score"] >= 0.23 for t in confirmed)
                multi = sum(support[t]["corroborated"] for t in confirmed)
                if strong < 2 or (multi < 2 and strong < 4):
                    continue
                best = max(best, len(support) + 0.4 * strong + 0.25 * multi)
            if best:
                scores.append((best + hit["score"], hit))
        scores.sort(key=lambda pair: -pair[0])
        if scores and (len(scores) == 1 or scores[0][0] - scores[1][0] > 1):
            yield i, scores[0][1]


def _separated_run(run, frames):
    """Reject small peaks attached to a foot and unsupported sideline objects."""
    distances, diameters = [], []
    for i, hit in run:
        foot = min(
            frames[i]["players"],
            key=lambda p: dist(p["foot"], hit["center"]),
            default=None,
        )
        if foot is None or foot["box"][3] <= 0:
            continue
        height = foot["box"][3]
        distances.append(dist(foot["foot"], hit["center"]) / height)
        diameters.append(hit["bbox"][2] / height)
    if not distances or np.median(distances) > 2:
        return False
    if np.median(distances) < 0.30:
        # A sock follows a perfectly smooth path too. A new ball track at
        # the feet needs sustained, ball-sized support across several views.
        if len(run) < 7 or np.median(diameters) < 0.115:
            return False
        if sum(hit["corroborated"] for _, hit in run) < len(run) * 0.6:
            return False
    return True


def _reacquire(segments, rows, preview, unit):
    needed = [i for i, f in enumerate(rows) if "wide" in f and not _measure(f)]
    if not needed:
        return
    pools = {}
    video = cv2.VideoCapture(str(preview))
    try:
        next_frame = 0
        for i in needed:
            while next_frame <= i:
                if not video.grab():
                    raise ValueError("Truncated reacquisition preview")
                next_frame += 1
            ok, image = video.retrieve()
            if not ok or rows[i]["frame"] != i:
                raise ValueError("Invalid reacquisition preview")
            pools[i] = _reacquire_candidates(image, rows[i], unit)
    finally:
        video.release()
    for segment, offsets in segments:
        for missing, group in groupby(
            range(len(segment)), lambda k, rows=segment: not _measure(rows[k])
        ):
            if not missing:
                continue
            gap = list(group)
            layers = [pools.get(segment[k]["frame"], []) for k in gap]
            paths = dict(_moving_runs(layers, offsets[gap], unit))
            # Break at every missing observation or implausible jump.
            runs = []
            for k, hit in paths.items():
                j = gap[k]
                if (
                    not runs
                    or runs[-1][-1][0] != j - 1
                    or dist(
                        hit["center"] - offsets[j],
                        runs[-1][-1][1]["center"] - offsets[j - 1],
                    )
                    > unit * 2.65
                ):
                    runs.append([])
                runs[-1].append((j, hit))
            for run in runs:
                if len(run) < 2 or not _separated_run(run, segment):
                    continue
                for j, hit in run:
                    segment[j]["ball_recovery"] = hit
                    segment[j].pop("ball_estimate", None)


def _history(rows, offsets, i, sign, limit, unit):
    samples = []
    for age in range(limit):
        k = i + age * sign
        if not 0 <= k < len(rows) or not (hit := _measure(rows[k])):
            break
        p = hit["center"] - offsets[k]
        if samples and dist(p, samples[-1]) > 2.8 * unit:
            break
        samples.append(p)
    if len(samples) < 2:
        return None, len(samples)
    changes = np.diff(samples, axis=0) * sign
    v = np.median(changes, axis=0)
    if (
        np.linalg.norm(changes[0] - v) > 0.8 * unit
        or np.median(np.linalg.norm(changes - v, axis=1)) > 0.52 * unit
    ):
        return None, len(samples)
    return v, len(samples)


def _blocker(row, point):
    # Overlap is evidence of a possible occlusion, not proof of possession.
    overlaps = []
    for p in row["players"]:
        x, y, w, h = p["box"]
        if x - 0.1 * w <= point[0] <= x + 1.1 * w and y <= point[1] <= y + 1.03 * h:
            overlaps.append(p["id"])
    return overlaps[0] if len(overlaps) == 1 else None


def _carrier(rows, start, end):
    # A tracked player near both endpoints supports a longer occlusion.
    def close(row):
        center = _measure(row)["center"]
        return {
            p["id"]: p
            for p in row["players"]
            if p.get("shirt", p["team"]) != "Referee"
            and dist(p["foot"], center) < 0.40 * p["box"][3]
        }

    left, right = close(rows[start]), close(rows[end])
    if len(left) != 1 or left.keys() != right.keys():
        return None
    key = next(iter(left))
    players = []
    for row in rows[start : end + 1]:
        p = next(
            (
                p
                for p in row["players"]
                if p["id"] == key and p.get("shirt", p["team"]) != "Referee"
            ),
            None,
        )
        if not p or (
            players
            and (
                dist(np.add(players[-1]["foot"], row["pan"]), p["foot"])
                > 0.32 * p["box"][3]
                or not 0.7 < p["box"][3] / players[-1]["box"][3] < 1.4
            )
        ):
            return None
        players.append(p)
    a, b = [
        np.subtract(_measure(rows[i])["center"], p["foot"]) / p["box"][3]
        for i, p in [(start, left[key]), (end, right[key])]
    ]
    return [
        (np.asarray(p["foot"]) + p["box"][3] * (a + (b - a) * k / (end - start)), key)
        for k, p in enumerate(players)
    ]


def _screened(rows, left, end, velocity, offsets, fps):
    """Follow a nearby player's feet if the forward path enters their legs."""
    if left < 1 or velocity is None or not _measure(rows[left - 1]):
        return {}
    a, b = rows[left], rows[left + 1]
    last = np.asarray(_measure(a)["center"])
    first = last + velocity + offsets[left + 1] - offsets[left]
    key = _blocker(b, first)
    if key is None:
        return {}
    samples = {}
    offset = None
    previous = None
    for k in range(left - 1, min(end, left + round(0.36 * fps) + 1)):
        player = next(
            (
                p
                for p in rows[k]["players"]
                if p["id"] == key and p.get("shirt", p["team"]) != "Referee"
            ),
            None,
        )
        if not player:
            break
        height = player["box"][3]
        foot = np.asarray(player["foot"])
        if height <= 0 or (
            previous is not None
            and dist(foot, previous + rows[k]["pan"]) > 0.27 * height
        ):
            break
        previous = foot
        if k <= left:
            relative = (_measure(rows[k])["center"] - foot) / height
            if np.linalg.norm(relative) > 0.38 or (
                offset is not None and dist(offset, relative) > 0.12
            ):
                return {}
            offset = relative
            continue
        if k == left + 1:
            if dist(first, foot) > 0.30 * height:
                break
            offset = (first - foot) / height
        point = foot + offset * height * np.exp(-2 * (k - left) / fps)
        if _blocker(rows[k], point) != key:
            break
        samples[k] = (point, key)
    return samples


def _sparse_motion(rows, offsets, i, sign, fps, unit):
    """Allow two missing images in a short track with a tight linear fit."""
    origin = _measure(rows[i])["center"] - offsets[i]
    times = []
    delta = []
    primary = False
    for age in range(1, max(6, round(0.32 * fps))):
        j = i + sign * age
        if not 0 <= j < len(rows):
            break
        if hit := _measure(rows[j]):
            times.append(j - i)
            delta.append(hit["center"] - offsets[j] - origin)
            primary |= bool(rows[j]["ball"])
        elif age - len(times) > 2:
            break
    if not primary or len(times) < 4 or len(times) == abs(times[-1]):
        return None, 0
    dt = np.asarray(times)[:, None]
    v = np.sum(dt * delta, axis=0) / np.sum(dt**2)
    if (
        np.linalg.norm(v) > 1.6 * unit
        or np.linalg.norm(delta - dt * v, axis=1).max() > 0.50 * unit
    ):
        return None, 0
    return v, len(times) + 1


def _backcast(rows, offsets, start, end, clip, unit):
    """Back-project a short, stable reacquisition into an otherwise lost gap."""
    if end == len(rows) or end - start < 4:
        return
    fps = clip["fps"]
    v, n = _history(rows, offsets, end, 1, max(4, round(0.24 * fps)), unit)
    origin = _measure(rows[end])["center"] - offsets[end]
    if n < 4:
        v, n = _sparse_motion(rows, offsets, end, 1, fps, unit)
        if v is None:
            return
    elif (
        v is None
        or np.linalg.norm(v) > 1.6 * unit
        or not any(row["ball"] for row in rows[end : end + n])
        or any(
            dist(_measure(rows[end + k])["center"] - offsets[end + k], origin + k * v)
            > 0.6 * unit
            for k in range(1, n)
        )
    ):
        return
    for age in range(1, min(end - start, round(0.16 * fps)) + 1):
        i = end - age
        if rows[i].get("ball_estimate"):
            break
        point = origin - age * v + offsets[i]
        if not (0 <= point[0] < clip["width"] and 0 <= point[1] < clip["height"]):
            break
        if (
            i > start
            and (prev := rows[i - 1].get("ball_estimate"))
            and (dist(point - offsets[i], prev["center"] - offsets[i - 1]) > 2 * unit)
        ):
            break
        rows[i]["ball_estimate"] = {
            "basis": "backcast",
            "anchor": rows[end]["frame"],
            "support": n,
            "center": point.tolist(),
            "radius_px": unit * (0.42 + 0.16 * age),
        }


def _fill(rows, offsets, start, end, clip, unit):
    if start == 0:
        return
    left = start - 1
    fps = clip["fps"]
    history = max(3, round(0.24 * fps))
    v, n = _history(rows, offsets, left, -1, history, unit)
    if n < 3:
        robust, count = _sparse_motion(rows, offsets, left, -1, fps, unit)
        if robust is not None:
            v, n = robust, count
    origin = _measure(rows[left])["center"] - offsets[left]
    span = end - left
    line = carrier = None
    if end < len(rows) and span - 1 <= round(0.88 * fps):
        target = _measure(rows[end])["center"] - offsets[end]
        mean = (target - origin) / span
        after, n_after = _history(rows, offsets, end, 1, history, unit)
        residuals = [
            np.linalg.norm(u - mean) / unit for u in (v, after) if u is not None
        ]
        carrier = _carrier(rows, left, end)
        if (
            (
                span - 1 <= round(0.52 * fps)
                or (
                    min(n, n_after) >= 3
                    and len(residuals) == 2
                    and max(residuals) < 0.45
                )
            )
            and np.linalg.norm(mean) <= 2.6 * unit
            and (
                span <= 4
                or (
                    residuals
                    and min(residuals) < 0.84
                    and (span <= 8 or max(residuals) < 0.96)
                )
            )
        ):
            # Cubic Hermite interpolation uses recent motion on both sides.
            # Bound departures from the chord at a sudden turn or a kick.
            def line(t):
                correction = np.zeros(2)
                if v is not None:
                    correction += t * (1 - t) ** 2 * (v - mean)
                if after is not None:
                    correction -= t * t * (1 - t) * (after - mean)
                correction *= span
                return (
                    origin
                    + t * (target - origin)
                    + correction
                    * min(1, 1.25 * unit / max(0.001, np.linalg.norm(correction)))
                )

        if span <= 4 and line is None and carrier is None:
            return
    screened = {} if carrier or line else _screened(rows, left, end, v, offsets, fps)
    for i in range(start, end):
        row = rows[i]
        age = i - left
        if row.get("ball_estimate"):
            continue
        track = None
        if carrier:
            point, track = carrier[age]
            basis = "carrier"
        elif line:
            point = line(age / span) + offsets[i]
            basis = "interpolated"
        elif i in screened:
            point, track = screened[i]
            basis = "screened"
        elif v is not None and n >= 3 and not screened and age <= round(0.20 * fps):
            point = origin + v * age + offsets[i]
            basis = "predicted"
        else:
            break
        if not (0 <= point[0] < clip["width"] and 0 <= point[1] < clip["height"]):
            break
        estimate = {
            "basis": basis,
            "anchor": rows[left]["frame"],
            "support": n,
            "center": point.tolist(),
            "radius_px": unit
            * (
                0.42
                + 0.16
                * (age if basis in ("predicted", "screened") else min(age, span - age))
            ),
        }
        if basis in ("interpolated", "carrier"):
            estimate["until"] = rows[end]["frame"]
        if track is not None:
            estimate["player_id"] = track
        row["ball_estimate"] = estimate


def recover_ball(result, clip, preview=None):
    rows = result["frames"]
    for f in rows:
        f.pop("ball_recovery", None)
    infer(result, clip)
    unit = 0.01 * hypot(clip["width"], clip["height"])
    start = 0
    segments = []
    peaks = {}
    for end in range(1, len(rows) + 1):
        if end < len(rows) and not _break(rows[end - 1], rows[end], clip["width"]):
            continue
        segment = rows[start:end]
        start = end
        if not segment[0]["eligible"]:
            continue
        offsets = np.cumsum([f["pan"] for f in segment], axis=0)
        _select(segment, offsets, unit)
        offsets = np.cumsum([f.get("field_pan", f["pan"]) for f in segment], axis=0)
        segments.append((segment, offsets))
        if preview is not None:
            peaks.update(_context_peaks(segment, offsets, unit, clip["fps"]))
            peaks.update(_bracketed_peaks(segment, offsets, unit, clip["fps"]))
    _check_peaks(rows, preview, peaks)
    if preview is not None:
        _reacquire(segments, rows, preview, unit)
    for segment, offsets in segments:
        for f in segment:
            if (e := f.get("ball_estimate")) and (
                e["anchor"] < segment[0]["frame"]
                or any(
                    p.get("ball_recovery") for p in rows[e["anchor"] + 1 : f["frame"]]
                )
            ):
                f.pop("ball_estimate")
        for missing, group in groupby(
            range(len(segment)), lambda k, segment=segment: not _measure(segment[k])
        ):
            if missing:
                indices = list(group)
                _fill(segment, offsets, indices[0], indices[-1] + 1, clip, unit)
                _backcast(segment, offsets, indices[0], indices[-1] + 1, clip, unit)
        for f in segment:
            if e := f.get("ball_estimate"):
                blocker = _blocker(f, e["center"])
                if blocker is not None:
                    e["blocker"] = blocker
    result["summary"].update(
        wide_recoveries=sum(
            f.get("ball_recovery", {}).get("view") == "wide" for f in rows
        ),
        reacquired=sum(
            bool(f.get("ball_recovery", {}).get("reacquired")) for f in rows
        ),
        estimated=sum("ball_estimate" in f for f in rows),
        recovered=sum("ball_recovery" in f for f in rows),
        reverse_recoveries=sum(
            f.get("ball_recovery", {}).get("view") == "reverse" for f in rows
        ),
        local_recoveries=sum(
            f.get("ball_recovery", {}).get("view") == "local" for f in rows
        ),
    )
