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


def clean_ball(rows, clip, detections, components):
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
