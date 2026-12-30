"""Repair brief switches in continuous shots before publishing T1 identities."""

import itertools
from collections import defaultdict
from math import dist

import numpy as np

from src.vision.t1_teams import TEAMS
from src.vision.t1_temporal import _break


def stable_paths(rows, clip, counts, protected, *, whole_clip=False):
    """Find unambiguous handoffs between *measured* detections in one shot.

    An alias can only be used locally if the entire borrowed track is in
    this page. For longer tracks only repair an isolated, bracketed run.
    """
    if len(rows) < 3:
        return {}
    fps = clip["fps"]
    pan = np.cumsum([f.get("field_pan", f["pan"]) for f in rows], axis=0)
    people = [{p["id"]: p for p in row["players"]} for row in rows]
    breaks = {
        i for i in range(1, len(rows)) if _break(rows[i - 1], rows[i], clip["width"])
    }
    times = defaultdict(set)
    handoffs = defaultdict(list)
    for i, now in enumerate(people):
        for k in now:
            times[k].add(i)
        if not i or i in breaks:
            continue
        prev = people[i - 1]
        for k in prev.keys() - now.keys():
            p = prev[k]
            if p["team"] not in TEAMS or p.get("keeper_team"):
                continue
            h = p["box"][3]
            origin = p["foot"] + (pan[i] - pan[i - 1])
            close = [
                q
                for q in now.values()
                if q["team"] == p["team"] and dist(q["foot"], origin) < 0.48 * h
            ]
            if len(close) != 1:
                continue
            q = close[0]
            j = q["id"]
            if (
                j in prev
                or q.get("keeper_team")
                or not 0.76 * h < q["box"][3] < 1.32 * h
            ):
                continue
            if any(
                t != k
                and r["team"] == p["team"]
                and dist(r["foot"], p["foot"]) < 0.44 * h
                for t, r in prev.items()
            ):
                continue
            # Distance from the last foot position dominates. Velocity and
            # scale help distinguish a new player arriving nearby.
            delta = q["foot"] - origin
            velocities = []
            for pid, a, b in ((k, i - 1, i - 4), (j, i, i + 3)):
                if (
                    0 <= b < len(rows)
                    and pid in people[b]
                    and not any(
                        t in breaks for t in range(min(a, b) + 1, max(a, b) + 1)
                    )
                ):
                    velocities.append(
                        (
                            (people[b][pid]["foot"] - pan[b])
                            - (people[a][pid]["foot"] - pan[a])
                        )
                        / (b - a)
                    )
            error = np.linalg.norm(delta) / h
            predicted = max(
                (np.linalg.norm(delta - v) / h for v in velocities), default=error
            )
            if (
                error <= 0.29
                and 0.55 * error + 0.35 * predicted + 0.10 * abs(1 - q["box"][3] / h)
                < 0.19
            ):
                handoffs[tuple(sorted((k, j)))].append((i, k, j))

    changes = {}
    donors = set()
    recipients = set()
    reserved = defaultdict(set)
    for pair, edges in sorted(handoffs.items(), key=lambda kv: -len(kv[1])):
        if donors.intersection(pair) or len(edges) < 2:
            continue
        a, b = sorted(pair, key=lambda k: (-counts[k], k))
        if whole_clip and len(edges) >= 4:
            a, b = sorted(pair, key=lambda k: min(times[k]))
        if b in protected or b in recipients:
            continue
        # Alternating IDs may belong to a single path. Require all switches
        # to be spatially supported, including those after a missed frame.
        if (
            len(times[b]) == counts[b]
            and times[a].isdisjoint(times[b])
            and min(times[a]) < min(times[b])
            and (len(times[b]) <= round(2 * fps) or (whole_clip and len(edges) >= 4))
        ):
            path = sorted((t, k) for k in pair for t in times[k])
            ok = True
            for (i, k), (j, l) in itertools.pairwise(path):
                if k == l:
                    continue
                p, q = people[i][k], people[j][l]
                if (
                    j - i > 3
                    or any(t in breaks for t in range(i + 1, j + 1))
                    or p["team"] != q["team"]
                    or q["team"] not in TEAMS
                    or (j == i + 1 and (j, k, l) not in edges)
                    or dist(p["foot"] - pan[i], q["foot"] - pan[j])
                    > p["box"][3] * (0.18 + 0.12 * (j - i))
                ):
                    ok = False
                    break
            if ok:
                team = people[edges[0][0]][edges[0][2]]["team"]
                if reserved[a].intersection(times[b]) or any(
                    people[t][b]["team"] not in (team, "Unknown")
                    or people[t][b].get("keeper_team")
                    for t in times[b]
                ):
                    continue
                reserved[a].update(times[b])
                for t in times[b]:
                    changes[t, b] = a
                donors.add(b)
                recipients.add(a)
                continue
        if whole_clip:
            continue
        # A short detour can use a teammate's real ID. Never relabel that
        # teammate outside the gap. Exclude control and event endpoints.
        for (start, left, mid), (stop, other, right) in itertools.pairwise(edges):
            if (
                left != a
                or right != a
                or mid != other
                or stop - start > round(0.4 * fps)
            ):
                continue
            if any(t in breaks for t in range(start, stop + 1)):
                continue
            if reserved[a].intersection(range(start, stop)):
                continue
            if any(
                t not in times[b]
                or t in times[a]
                or rows[t].get("owner") == b
                or people[t][b].get("reacquired_after")
                for t in range(start, stop)
            ):
                continue
            x = people[start - 1][a]["foot"] - pan[start - 1]
            y = people[stop][a]["foot"] - pan[stop]
            if any(
                dist(
                    people[t][b]["foot"] - pan[t],
                    x + (y - x) * (t - start + 1) / (stop - start + 1),
                )
                > 0.20 * people[t][b]["box"][3]
                for t in range(start, stop)
            ):
                continue
            for t in range(start, stop):
                changes[t, b] = a
                reserved[a].add(t)
            donors.add(b)
            recipients.add(a)
    if not whole_clip:
        _bridge_gaps(
            rows,
            people,
            pan,
            breaks,
            times,
            counts,
            protected,
            fps,
            changes,
            donors,
            recipients,
            reserved,
        )
    return changes


def _bridge_gaps(
    rows,
    people,
    pan,
    breaks,
    times,
    counts,
    protected,
    fps,
    changes,
    donors,
    recipients,
    reserved,
):
    """Recover measured fragments between two sightings of the same player.

    A dropout at either boundary can hide both consecutive-frame handoffs.
    Require support from both ends of the gap. Never fill in missing boxes.
    """
    candidates = defaultdict(list)
    for a, observed in times.items():
        if a in donors or counts[a] < 5:
            continue
        timeline = sorted(observed)
        for left, right in itertools.pairwise(timeline):
            span = right - left
            if not 2 <= span <= round(0.8 * fps):
                continue
            p, q = people[left][a], people[right][a]
            team = p["team"]
            h = p["box"][3]
            if (
                team not in TEAMS
                or team != q["team"]
                or p.get("keeper_team")
                or q.get("keeper_team")
                or not 0.75 * h < q["box"][3] < 1.33 * h
                or q.get("reacquired_after")
                or any(
                    t in breaks or t in reserved[a] for t in range(left + 1, right + 1)
                )
            ):
                continue
            x = p["foot"] - pan[left]
            y = q["foot"] - pan[right]
            v = (y - x) / span
            if np.linalg.norm(y - x) > h * (0.23 + 4 * span / fps):
                continue
            path = []
            inflated = 0
            for t in range(left + 1, right):
                xy = x + v * (t - left)
                near = [
                    z
                    for z in people[t].values()
                    if dist(z["foot"] - pan[t], xy) < 0.29 * h and z["team"] == team
                ]
                if len(near) > 1:
                    break
                if near:
                    z = near[0]
                    if (
                        z.get("keeper_team")
                        or z.get("reacquired_after")
                        or not 0.73 * h < z["box"][3] < 1.63 * h
                        or rows[t].get("owner") == z["id"]
                        or dist(z["foot"] - pan[t], xy) > 0.18 * h
                    ):
                        break
                    path.append((t, z["id"]))
                    inflated += z["box"][3] > 1.38 * h
            else:
                if (
                    not path
                    or len(path) < 0.50 * (span - 1)
                    or len({k for _, k in path}) != 1
                ):
                    continue
                b = path[0][1]
                if (
                    b in recipients
                    or b in donors
                    or b in protected
                    or inflated > len(path) // 4
                ):
                    continue
                if len(times[b].intersection(range(left + 1, right))) != len(path):
                    continue
                first, last = path[0][0], path[-1][0]
                if first - left > 3 or right - last > 3:
                    continue
                if len(path) != counts[b]:
                    # A real teammate has his own path. Reject if he could
                    # have reached this box just as easily from either end.
                    guard = round(0.18 * fps)
                    neighbours = [
                        t
                        for t in (
                            *range(left - guard, left + 1),
                            *range(right, right + guard + 1),
                        )
                        if t in times[b]
                    ]
                    if any(
                        dist(people[t][b]["foot"] - pan[t], x + v * (t - left))
                        < h * (0.28 + 0.08 * min(abs(t - left), abs(t - right)))
                        for t in neighbours
                    ):
                        continue
                    if counts[b] >= counts[a] and (
                        not neighbours or len(path) != span - 1
                    ):
                        continue
                elif counts[b] >= counts[a]:
                    continue
                points = [(left, a), *path, (right, a)]
                if any(
                    j - i > 3
                    or dist(
                        people[j][l]["foot"] - pan[j],
                        people[i][k]["foot"] - pan[i] + v * (j - i),
                    )
                    > 0.17 * h
                    for (i, k), (j, l) in itertools.pairwise(points)
                ):
                    continue
                candidates[b].append((a, path))
    for b, options in candidates.items():
        if len(options) != 1 or b in recipients:
            continue
        a, path = options[0]
        if a in donors or any(t in reserved[a] for t, _ in path):
            continue
        for t, _ in path:
            changes[t, b] = a
            reserved[a].add(t)
        donors.add(b)
        recipients.add(a)
