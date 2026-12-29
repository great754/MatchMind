"""Frame-local evidence used only for T1 possession and transfers."""

from collections import Counter, defaultdict
from math import dist, hypot

import numpy as np

from src.vision.t1_teams import TEAMS


def side(player):
    return player.get("keeper_team", player["team"])


def contact_hit(frame):
    return frame.get("contact_ball", frame["ball"] or frame.get("ball_recovery"))


def identify_keepers(frames, fps):
    """Infer the side of a distinct kit from sustained penalty-area positioning.

    Require the deepest outfield players to agree over time. Limit the inference
    to the defensive area, so a later ID swap cannot change a midfield kit.
    """
    evidence = defaultdict(list)
    for i, f in enumerate(frames):
        for p in f["players"]:
            p.pop("keeper_team", None)
        if not f.get("pitch") or not f["eligible"]:
            continue
        h = np.reshape(f["pitch"]["h"], (3, 3))
        positions = []
        for p in f["players"]:
            x, y, z = h @ [*p["foot"], 1]
            if z > 0 and -2 * z <= x <= 107 * z and 0 <= y <= 68 * z:
                positions.append((x / z, y / z, p))
        for x, y, p in positions:
            if p["team"] != "Other" or min(x, 105 - x) > 16.5 or abs(y - 34) > 16:
                continue
            end = 0 if x < 52.5 else 105
            defenders = sorted(
                (abs(u - end), q["team"]) for u, _, q in positions if q["team"] in TEAMS
            )
            vote = None
            if (
                len(defenders) >= 3
                and defenders[0][0] >= abs(x - end) - 2
                and defenders[1][0] < 35
            ):
                vote = Counter(team for _, team in defenders[:3]).most_common(1)[0][0]
            evidence[p["id"], end].append((i, p, vote))
    for views in evidence.values():
        votes = Counter(v for _, _, v in views if v)
        if not votes:
            continue
        team, n = votes.most_common(1)[0]
        if n < max(1.6 * fps, 0.4 * len(views), 0.72 * sum(votes.values())):
            continue
        for i, p, _ in views:
            p["keeper_team"] = team


def _reject_spots(frames, points, fps, unit):
    """Veto abrupt locks on the painted penalty mark in pitch coordinates.

    A stationary ball at a restart is legitimate. Require both a discontinuity
    and a persistent, pitch-fixed cluster. Preserve continuous kicks away.
    """
    cluster = []

    def finish():
        if len(cluster) < max(6, round(0.32 * fps)):
            return
        first, last = cluster[0][0], cluster[-1][0]
        center = np.median([p for _, p in cluster], axis=0)
        if max(dist(p, center) for _, p in cluster) > 0.7:
            return
        before = next(
            (
                points[k]
                for k in (first - 1, first - 2)
                if k in points
                and not any(
                    f.get("cut") or not f["eligible"] for f in frames[k : first + 1]
                )
            ),
            None,
        )
        after = next((points[k] for k in (last + 1, last + 2) if k in points), None)
        repeated = any(
            f.get("penalty_mark")
            for f in frames[max(0, first - round(0.4 * fps)) : first]
        ) and not any(
            f.get("cut") or not f["eligible"]
            for f in frames[max(0, first - round(0.4 * fps)) : first]
        )
        if not repeated and (
            before is None or dist(before, points[first]) < 3.2 * unit
        ):
            return
        if after is not None and dist(after, points[last]) < 2.5 * unit:
            return
        for i in range(first, last + 1):
            frames[i].update(contact_ball=None, penalty_mark=True)
            points.pop(i, None)

    for i, f in enumerate(frames):
        if f.get("cut") or not f["eligible"]:
            finish()
            cluster = []
            continue
        if i not in points:
            continue
        spot = None
        if f.get("pitch"):
            x, y, z = np.reshape(f["pitch"]["h"], (3, 3)) @ [
                *contact_hit(f)["center"],
                1,
            ]
            if z > 0 and hypot(min(abs(x / z - 11), abs(x / z - 94)), y / z - 34) < 1.1:
                spot = (x / z, y / z)
        if cluster and (
            spot is None
            or i - cluster[-1][0] > 0.32 * fps
            or dist(spot, cluster[0][1]) > 1
        ):
            finish()
            cluster = []
        if spot is not None:
            cluster.append((i, spot))
    finish()


def prepare_contacts(frames, clip):
    """Remove short excursions to unrelated objects and search native peaks.

    Preserve the raw detector timeline. A projected point may guide a search,
    but only a real detector candidate can provide new contact evidence.
    """
    fps = clip["fps"]
    unit = 0.01 * hypot(clip["width"], clip["height"])
    pan = np.cumsum([f.get("field_pan", f["pan"]) for f in frames], axis=0)
    identify_keepers(frames, fps)
    for row in frames:
        row.pop("contact_ball", None)
        row.pop("penalty_mark", None)
    points = {
        i: contact_hit(f)["center"] - pan[i]
        for i, f in enumerate(frames)
        if f["eligible"] and contact_hit(f)
    }
    _reject_spots(frames, points, fps, unit)
    indices = list(points)
    # Find a large jump followed shortly by a jump back to the original path.
    for k, i in enumerate(indices[:-1]):
        if i not in points:
            continue
        j = indices[k + 1]
        if j - i > 3 or dist(points[i], points[j]) < unit * (3.6 + 1.2 * (j - i - 1)):
            continue
        for m in range(k + 2, len(indices)):
            t = indices[m]
            if t - i > round(0.84 * fps) or any(
                f.get("cut") or not f["eligible"] for f in frames[i + 1 : t + 1]
            ):
                break
            reach = unit * (1.5 + 1.45 * (t - i))
            if (
                dist(points[i], points[t]) > reach
                or dist(points[t], points[indices[m - 1]]) < 3 * unit
            ):
                continue
            if dist(points[j], points[i]) < 1.3 * dist(points[i], points[t]):
                continue
            # A reverse-view recovery followed by a sustained run of
            # primary detections can be the true ball reappearing behind
            # a player. Do not replace that run with the earlier distractor.
            if frames[j].get("ball_recovery", {}).get("corroborated") and sum(
                bool(frames[idx]["ball"]) for idx in indices[k + 2 : m]
            ) >= max(4, round(0.2 * fps)):
                break
            for bad in indices[k + 1 : m]:
                frames[bad]["contact_ball"] = None
                del points[bad]
            break
    for i, f in enumerate(frames):
        if i in points or not f["eligible"] or f.get("penalty_mark"):
            continue
        left = next(
            (
                k
                for k in range(i - 1, max(-1, i - round(0.8 * fps) - 1), -1)
                if k in points
            ),
            None,
        )
        right = next(
            (
                k
                for k in range(i + 1, min(len(frames), i + round(0.8 * fps) + 1))
                if k in points
            ),
            None,
        )
        if left is None:
            continue
        if right is not None and right - left <= round(0.84 * fps):
            span = right - left
            # A run can establish a new ball position without proving how the
            # ball reached it. Don't use its weak outer peaks as anchors for
            # contact evidence across a long occlusion.
            if span > round(0.4 * fps) and any(
                frames[k].get("ball_recovery", {}).get("reacquired")
                and contact_hit(frames[k])["score"] < 0.15
                for k in (left, right)
            ):
                continue
            if dist(points[left], points[right]) > 2.6 * unit * span:
                continue
            target = points[left] + (points[right] - points[left]) * (i - left) / span
            bound = min(1.6, 0.58 + 0.09 * span)
            start, end = left, right
        elif i - left <= 2 and all(k in points for k in range(left - 3, left + 1)):
            v = (points[left] - points[left - 3]) / 3
            if not 0.35 * unit < np.linalg.norm(v) < 2.3 * unit:
                continue
            target = points[left] + (i - left) * v
            bound = 0.58
            start, end = left - 3, i
        else:
            continue
        if any(
            row.get("cut") or not row["eligible"] for row in frames[start + 1 : end + 1]
        ):
            continue
        candidates = []
        for pool in ("candidates", "rescan", "local", "reverse"):
            for hit in f.get(pool, []):
                delta = dist(hit["center"], target + pan[i]) / unit
                if (
                    delta < bound
                    and hit["score"] >= 0.09
                    and (delta < 0.55 or hit["score"] >= 0.18)
                ):
                    candidates.append((hit["score"] - 0.32 * delta, hit))
        if candidates:
            f["contact_ball"] = max(candidates, key=lambda c: c[0])[1]
