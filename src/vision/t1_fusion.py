"""Camera-stabilized ball paths using clean detector peaks and independent colour evidence."""

from collections import deque
from itertools import pairwise
from math import dist, hypot

import numpy as np

from src.vision.t1_temporal import _backcast, _break, _fill


def repair_islands(rows, fps, width):
    """Restore a briefly borrowed ID only inside an unambiguous return.

    Never merge entire tracks. A borrowed ID can belong to another player
    elsewhere in the match, including at a crossing.
    """
    pan = np.cumsum([f.get("field_pan", f["pan"]) for f in rows], axis=0)
    by_frame = [{p["id"]: p for p in f["players"]} for f in rows]
    last = {}
    repairs = 0
    for i, people in enumerate(by_frame):
        if i and _break(rows[i - 1], rows[i], width):
            last.clear()
        for pid, right in list(people.items()):
            start = last.get(pid, i)
            last[pid] = i
            if not 2 <= i - start <= round(0.65 * fps) or right["team"] not in (
                "Team A",
                "Team B",
            ):
                continue
            left = by_frame[start].get(pid)
            if not left or left["team"] != right["team"]:
                continue
            height = min(left["box"][3], right["box"][3])
            a = np.asarray(left["foot"]) - pan[start]
            b = np.asarray(right["foot"]) - pan[i]
            if dist(a, b) > height * (0.16 + 3.5 * (i - start) / fps):
                continue
            alternate = None
            for j in range(start + 1, i):
                expected = a + (b - a) * (j - start) / (i - start) + pan[j]
                close = [
                    p
                    for p in by_frame[j].values()
                    if dist(p["foot"], expected) < 0.55 * height
                ]
                if len(close) != 1:
                    break
                p = close[0]
                if (
                    p["team"] != right["team"]
                    or p["id"] in by_frame[start]
                    or p["id"] in people
                    or alternate not in (None, p["id"])
                    or dist(p["foot"], expected) > 0.24 * height
                    or not 0.8 * height < p["box"][3] < 1.3 * height
                ):
                    break
                alternate = p["id"]
            else:
                for j in range(start + 1, i):
                    p = by_frame[j].pop(alternate)
                    p["id"] = pid
                    by_frame[j][pid] = p
                    rows[j]["player_estimates"] = [
                        e for e in rows[j].get("player_estimates", []) if e["id"] != pid
                    ]
                    repairs += 1
                last.pop(alternate, None)
    return repairs


def color_support(hits, components, width):
    """Require recurring independent detector agreement before using this ball colour."""
    n = matches = 0
    for layer, peaks in zip(hits, components, strict=True):
        if not layer or layer[0]["score"] < 0.35:
            continue
        n += 1
        matches += any(
            chroma >= 93
            and contrast >= 33
            and dist((x + w / 2, y + h / 2), layer[0]["center"]) <= 7 * width / 1280
            for x, y, w, h, contrast, chroma, _ in peaks
        )
    return n >= 12 and matches >= 0.6 * n


def proposals(frame, detections, components, width):
    """Exclude stands, torsos and kit fragments before fitting a path."""
    scale = width / 1280
    feet = [p["foot"][1] for p in frame["players"] if p["box"][3] > 25 * scale]
    floor = min(feet, default=0) - 55 * scale
    h = frame.get("pitch", {}) or {}

    def allowed(x, y):
        if y < floor or y < 0.07 * width:
            return False
        if h:
            a, b, c, d, e, f, g, i, j = h["h"]
            z = g * x + i * y + j
            if z <= 0 or not (
                -5 * z < a * x + b * y + c < 110 * z
                and -5 * z < d * x + e * y + f < 73 * z
            ):
                return False
        return not any(
            u + 0.1 * w < x < u + 0.9 * w and v < y < v + 0.68 * k
            for u, v, w, k in (p["box"] for p in frame["players"])
        )

    peaks = []
    for x, y, w, k, contrast, chroma, area in components:
        if (
            chroma < 93
            or contrast < 33
            or area < 0.34 * w * k
            or min(w, k) < 3 * scale
            or k > 1.45 * w
            or w > 2.5 * k
            or max(w, k) > 20 * scale
        ):
            continue
        pt = [x + w / 2, y + k / 2]
        if not allowed(*pt):
            continue
        quality = (
            min(1, chroma / 140) * min(1, contrast / 57) * min(1, area / (0.59 * w * k))
        )
        peaks.append((pt, [x, y, w, k], quality))
    used = set()
    for hit in detections:
        pt = hit["center"]
        if not allowed(*pt):
            continue
        n = min(range(len(peaks)), key=lambda i: dist(pt, peaks[i][0]), default=None)
        match = n is not None and dist(pt, peaks[n][0]) <= 7 * scale
        if match:
            used.add(n)
        weight = min(0.7, hit["score"]) + (0.46 * peaks[n][2] if match else -0.08)
        yield {**hit, "chroma_match": match}, weight
    for i, (pt, box, q) in enumerate(peaks):
        if i not in used:
            yield (
                {"center": pt, "bbox": box, "score": q, "visual_component": True},
                0.28 * q - 0.13,
            )


def path(rows, layers, fps, width):
    """Viterbi with a restart cost, explicit skips and a velocity penalty."""
    pan = np.cumsum([r.get("field_pan", r["pan"]) for r in rows], axis=0)
    unit = width / 1280
    recent = deque()
    best = None
    for i, layer in enumerate(layers):
        while recent and i - recent[0][0] > 0.16 * fps:
            recent.popleft()
        current = []
        for hit, reward in layer:
            x, y = hit["center"]
            pt = ((x - pan[i, 0]) / unit, (y - pan[i, 1]) / unit)
            value = (best[2] if best else 0) - 1.55
            parent = best
            velocity = None
            for prev in recent:
                dt = (i - prev[0]) * 50 / fps
                delta = ((pt[0] - prev[1][0]) / dt, (pt[1] - prev[1][1]) / dt)
                speed = hypot(*delta)
                if speed > 24:
                    continue
                accel = dist(delta, prev[5]) if prev[5] else 0
                score = (
                    prev[2]
                    - 0.068 * (i - prev[0] - 1)
                    - 0.002 * speed
                    - min(0.6, 0.003 * accel**2)
                )
                if score > value:
                    value, parent, velocity = score, prev, delta
            current.append((i, pt, value + reward, parent, hit, velocity))
        for node in current:
            if node[2] > (best[2] if best else 0):
                best = node
        recent.extend(current)
    result = [None] * len(rows)
    while best:
        result[best[0]] = best[4]
        best = best[3]
    # Optical suggestions never initiate a track on their own. Require
    # nearby detector evidence on the same moving path.
    groups = []
    j = None
    for i, h in enumerate(result):
        if not h:
            continue
        if (
            j is None
            or i - j > 0.16 * fps
            or dist(h["center"] - pan[i], result[j]["center"] - pan[j])
            > unit * (5 + 17 * (i - j) * 50 / fps)
        ):
            groups.append([])
        groups[-1].append(i)
        j = i
    for group in groups:
        anchors = [k for k in group if not result[k].get("visual_component")]
        votes = sum(bool(result[k].get("chroma_match")) for k in anchors)
        for k in group:
            if (
                len(anchors) < 2
                or (not votes and len(anchors) < 5)
                or result[k].get("visual_component")
                and (not votes or min(abs(k - a) for a in anchors) > 1.35 * fps)
            ):
                result[k] = None
            elif result[k].get("visual_component"):
                result[k]["corroborated"] = True
    # Search only between original anchors. Recovered peaks cannot seed
    # another search, even when an occlusion breaks the Viterbi path.
    anchors = [k for k, h in enumerate(result) if h]
    for a, b in pairwise(anchors):
        if not 2 <= b - a <= 0.6 * fps:
            continue
        if not all(
            result[j].get("chroma_match") or result[j].get("corroborated")
            for j in (a, b)
        ):
            continue
        p = result[a]["center"] - pan[a]
        v = (result[b]["center"] - pan[b] - p) / (b - a)
        if hypot(*v) * fps > 720 * unit:
            continue
        found = []
        for i in range(a + 1, b):
            target = p + v * (i - a) + pan[i]
            near = [
                h
                for h, _ in layers[i]
                if h.get("visual_component")
                and h["score"] >= 0.56
                and dist(h["center"], target) < 7 * unit
            ]
            if len(near) == 1:
                found.append((i, near[0]))
        if len(found) >= 0.35 * (b - a - 1):
            for i, h in found:
                result[i] = dict(h, corroborated=True)
    return result


def extend_flight(rows, selected, layers, pan, fps, width):
    """Recover the visible part of a flight on either side of a long gap.

    Use a short velocity history in the moving camera's coordinate system.
    A run must start beside a detector fix, move independently of players,
    and have a single plausible optical peak at each accepted position.
    """
    unit = width / 1280
    updates = {}
    anchors = [i for i, h in enumerate(selected) if h]

    def stable(i):
        return selected[i]["center"] - pan[i]

    for a, b in zip([-1, *anchors], [*anchors, len(rows)], strict=True):
        if b - a < 0.18 * fps:
            continue
        for start, step in ((a, 1), (b, -1)):
            history = []
            for i in range(start, start - step * round(0.22 * fps), -step):
                if not 0 <= i < len(rows):
                    break
                h = selected[i]
                if h and (h.get("chroma_match") or h.get("corroborated")):
                    history.append(i)
            if (
                len(history) < 4
                or history[0] != start
                or not any(selected[i].get("chroma_match") for i in history)
            ):
                continue
            diameter = float(np.median([min(selected[i]["bbox"][2:]) for i in history]))
            if not 3 * unit <= diameter <= 18 * unit:
                continue
            span = abs(start - history[-1])
            position = stable(start)
            speed = (position - stable(history[-1])) / span
            if not 70 * unit < hypot(*speed) * fps < 960 * unit:
                continue
            if (
                max(dist(stable(i), position - speed * abs(start - i)) for i in history)
                > diameter
            ):
                continue
            last = start
            path = []
            for dt in range(1, min(b - a, round(0.65 * fps) + 1)):
                j = start + step * dt
                gap = abs(j - last)
                if gap > max(2, round(0.08 * fps)):
                    break
                predicted = position + speed * gap + pan[j]
                options = []
                for h, _ in layers[j]:
                    if not h.get("visual_component") or h["score"] < 0.48:
                        continue
                    if not 0.52 * diameter <= min(h["bbox"][2:]) <= 1.6 * diameter:
                        continue
                    if dist(predicted, h["center"]) < 0.68 * diameter + gap * unit:
                        options.append(h)
                if len(options) > 1:
                    break
                if not options:
                    continue
                h = options[0]
                pt = h["center"] - pan[j]
                v = (pt - position) / gap
                if dist(speed, v) > diameter * 0.58 or any(
                    dist(h["center"], p["foot"]) < 0.42 * p["box"][3]
                    for p in rows[j]["players"]
                ):
                    break
                speed = 0.65 * speed + 0.35 * v
                position = pt
                last = j
                path.append((j, h))
            if (
                len(path) < max(4, 0.6 * abs(last - start))
                or dist(position, stable(start)) < 2 * diameter
            ):
                continue
            for j, h in path:
                updates.setdefault(j, []).append(h)
    return {
        i: dict(
            options[0], corroborated=True, motion_search=True, flight_extension=True
        )
        for i, options in updates.items()
        if all(h == options[0] for h in options)
    }


def recover_motion(rows, selected, components, pan, fps, width):
    """Look for real, faint peaks along a trajectory supported in both directions.

    Learn ball size and colour from nearby paired observations. Require a
    unique moving component or coherent support on both sides of a gap.
    All search windows use the frozen first pass.
    """
    scale = width / 1280
    anchors = [i for i, h in enumerate(selected) if h]
    updates = {}
    for n, (a, b) in enumerate(pairwise(anchors)):
        if b - a < 2 or b - a > 1.35 * fps:
            continue
        left = anchors[max(0, n - 6) : n + 1]
        right = anchors[n + 1 : n + 8]
        if min(len(left), len(right)) < 2:
            continue
        bounds = [
            k
            for k in left + right
            if min(abs(k - a), abs(k - b)) < 0.36 * fps
            and (selected[k].get("chroma_match") or selected[k].get("corroborated"))
        ]
        if (
            len(bounds) < 4
            or not any(k <= a for k in bounds)
            or not any(k >= b for k in bounds)
        ):
            continue
        diam = float(np.median([min(selected[k]["bbox"][2:]) for k in bounds]))
        if not 3 * scale <= diam <= 20 * scale:
            continue
        origin = selected[a]["center"] - pan[a]
        dest = selected[b]["center"] - pan[b]
        velocity = (dest - origin) / (b - a)
        if hypot(*velocity) * fps > 1050 * scale:
            continue
        close = {}
        for j in range(a + 1, b):
            predicted = origin + velocity * (j - a) + pan[j]
            radius = min(1.8 * diam, 0.55 * diam + min(j - a, b - j) * 0.95 * scale)
            choices = []
            for x, y, w, h, contrast, chroma, area in components[j]:
                if (
                    contrast < 26
                    or chroma < 78
                    or area < 0.26 * w * h
                    or not 0.48 * diam <= min(w, h) <= 1.65 * diam
                    or max(w, h) > 2.4 * diam
                ):
                    continue
                center = [x + w / 2, y + h / 2]
                error = dist(center, predicted)
                if error > radius:
                    continue
                if any(
                    u < center[0] < u + pw and v < center[1] < v + 0.63 * ph
                    for u, v, pw, ph in (p["box"] for p in rows[j]["players"])
                ):
                    continue
                q = (
                    min(1, chroma / 125)
                    * min(1, contrast / 50)
                    * min(1, area / (0.50 * w * h))
                )
                choices.append((q - 0.42 * error / radius, center, [x, y, w, h], q))
            choices.sort(reverse=True)
            if (
                not choices
                or choices[0][0] < 0.17
                or (len(choices) > 1 and choices[0][0] - choices[1][0] < 0.14)
            ):
                continue
            _, center, box, q = choices[0]
            close[j] = {
                "center": center,
                "bbox": box,
                "score": q,
                "visual_component": True,
                "corroborated": True,
                "motion_search": True,
            }
        if len(close) < 0.28 * (b - a - 1):
            continue
        support = {a: selected[a], **close, b: selected[b]}
        for j, h in close.items():
            center = h["center"] - pan[j]
            adjacent = [
                k
                for k in range(j - round(0.1 * fps), j + round(0.1 * fps) + 1)
                if k != j
                and k in support
                and dist(center + velocity * (k - j), support[k]["center"] - pan[k])
                < 0.72 * diam
            ]
            if len(adjacent) >= 2 and (b - a < 0.32 * fps or len(adjacent) >= 4):
                updates[j] = h
    for j, h in updates.items():
        selected[j] = h


def pixel_peak(image, predicted, diameter, radius):
    """Measure a compact yellow core relative to a surrounding ring.

    Work on native pixels so a shirt touching the ball cannot merge the
    entire connected component. Refuse broad patches and ambiguous peaks.
    """
    import cv2

    x, y = map(round, predicted)
    margin = round(radius + 1.6 * diameter)
    if (
        x < margin
        or y < margin
        or x + margin >= image.shape[1]
        or y + margin >= image.shape[0]
    ):
        return None
    crop = image[y - margin : y + margin + 1, x - margin : x + margin + 1].astype(
        np.float32
    )
    b, g, r = cv2.split(crop)
    light = np.minimum(r, g)
    signal = np.clip(light - b - 62, 0, 100) * np.clip((light - 103) / 68, 0, 1)
    signal[np.abs(g - r) > 85] = 0
    inner = max(3, round(0.32 * diameter) * 2 + 1)
    outer = round(1.04 * diameter) * 2 + 1
    local = cv2.blur(signal, (inner, inner))
    ring = (cv2.blur(signal, (outer, outer)) * outer**2 - local * inner**2) / (
        outer**2 - inner**2
    )
    contrast = local - ring
    yy, xx = np.indices(signal.shape)
    delta = np.hypot(xx + x - margin - predicted[0], yy + y - margin - predicted[1])
    merit = contrast - 10 * delta / radius
    merit[delta > radius] = -np.inf
    sy, sx = np.unravel_index(merit.argmax(), merit.shape)
    if local[sy, sx] < 35 or contrast[sy, sx] < 28 or ring[sy, sx] > 19:
        return None
    distance = np.hypot(xx - sx, yy - sy)
    if np.any((distance > diameter) & (merit > merit[sy, sx] - 12)):
        return None
    weights = np.where(distance < 0.74 * diameter, np.maximum(signal - 16, 0), 0)
    mass = weights.sum()
    if mass < 8 * diameter**2:
        return None
    u = float((weights * xx).sum() / mass) + x - margin
    v = float((weights * yy).sum() / mass) + y - margin
    size = float(
        2
        * np.sqrt(
            ((xx - sx) ** 2 * weights + (yy - sy) ** 2 * weights).sum() * 2 / mass
        )
    )
    if not 0.5 * diameter < size < 1.6 * diameter or dist((u, v), predicted) > radius:
        return None
    return {
        "center": [u, v],
        "bbox": [u - size / 2, v - size / 2, size, size],
        "score": min(0.95, float(contrast[sy, sx]) / 72),
        "visual_component": True,
        "motion_search": True,
        "pixel_search": True,
        "corroborated": True,
    }


def search_pixels(rows, selected, pan, fps, width, read_frame):
    # Use the same frozen anchors as the other searches. No estimated
    # point can become a detection unless it contains a measured core.
    anchors = [
        i
        for i, h in enumerate(selected)
        if h and (h.get("chroma_match") or h.get("corroborated"))
    ]
    updates = {}
    for n, (a, b) in enumerate(pairwise(anchors)):
        if not 2 <= b - a <= 1.6 * fps:
            continue
        nearby = [
            k
            for k in anchors[max(0, n - 5) : n + 7]
            if min(abs(a - k), abs(b - k)) < 0.32 * fps
        ]
        if len(nearby) < 5 or not any(selected[k].get("chroma_match") for k in nearby):
            continue
        diameter = float(np.median([min(selected[k]["bbox"][2:]) for k in nearby]))
        if not 3 * width / 1280 <= diameter <= 19 * width / 1280:
            continue
        origin = selected[a]["center"] - pan[a]
        velocity = (selected[b]["center"] - pan[b] - origin) / (b - a)
        if hypot(*velocity) * fps > 1050 * width / 1280:
            continue
        found = {}
        for j in range(a + 1, b):
            if selected[j]:
                continue
            target = origin + velocity * (j - a) + pan[j]
            radius = min(
                2.2 * diameter, 0.7 * diameter + min(j - a, b - j) * 1.25 * width / 1280
            )
            h = pixel_peak(read_frame(rows[j]["frame"]), target, diameter, radius)
            if h:
                found[j] = h
        support = {a: selected[a], b: selected[b], **found}
        for j, h in found.items():
            relative = h["center"] - pan[j]
            adjacent = sum(
                k != j
                and abs(k - j) <= 0.12 * fps
                and dist(relative + velocity * (k - j), other["center"] - pan[k])
                < 0.72 * diameter
                for k, other in support.items()
            )
            if adjacent >= min(4, b - a):
                updates[j] = h
    return updates


def clean_ball(rows, clip, detections, components, read_frame=None):
    width = clip["width"]
    fps = clip["fps"]
    use_color = color_support(detections, components, width)
    layers = []
    for row, hits, peaks in zip(rows, detections, components, strict=True):
        for key in (
            "local",
            "reverse",
            "wide",
            "rescan",
            "ball_recovery",
            "ball_estimate",
            "contact_ball",
            "penalty_mark",
            "shot_view",
            "on_ball",
            "control",
        ):
            row.pop(key, None)
        row.update(
            ball=None,
            owner=None,
            nearest=None,
            streak=0,
            proximity_support=None,
            candidates=hits if row["eligible"] else [],
        )
        layers.append(
            list(proposals(row, hits, peaks if use_color else [], width))
            if row["eligible"]
            else []
        )
    first = 0
    for end in range(1, len(rows) + 1):
        if end < len(rows) and not _break(rows[end - 1], rows[end], width):
            continue
        start = first
        first = end
        if not rows[start]["eligible"]:
            continue
        segment = rows[start:end]
        selected = path(segment, layers[start:end], fps, width)
        offsets = np.cumsum([r.get("field_pan", r["pan"]) for r in segment], axis=0)
        if use_color:
            pixels = (
                search_pixels(segment, selected, offsets, fps, width, read_frame)
                if read_frame
                else {}
            )
            flight = extend_flight(
                segment, selected, layers[start:end], offsets, fps, width
            )
            recover_motion(
                segment, selected, components[start:end], offsets, fps, width
            )
            for i, h in (flight | pixels).items():
                if not selected[i]:
                    selected[i] = h
        for r, h in zip(segment, selected, strict=True):
            if not h:
                continue
            if h.get("visual_component"):
                r["ball_recovery"] = dict(h, scale=width, both=False)
            else:
                r["ball"] = h
        anchors = [i for i, h in enumerate(selected) if h]
        for a, b in zip([-1, *anchors], [*anchors, len(segment)], strict=True):
            if b - a <= 1:
                continue
            unit = 0.01 * hypot(width, clip["height"])
            _fill(segment, offsets, a + 1, b, clip, unit)
            _backcast(segment, offsets, a + 1, b, clip, unit)
    return use_color
