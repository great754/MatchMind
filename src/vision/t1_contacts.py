"""Contact evidence and observed transfers for video-only T1 clips."""

import itertools
from dataclasses import dataclass
from math import dist, hypot

import numpy as np
import pandas as pd

from src.vision.t1_evidence import contact_hit, side


@dataclass(frozen=True)
class Contact:
    key: int
    offset: tuple
    height: float
    distance: float
    stable_kit: bool


def _near(frame, hit, columns):
    if not hit or not frame["eligible"]:
        return None
    x, y = hit["center"]
    choices = []
    for p in frame["players"]:
        h = p["box"][3]
        if h < 12:
            continue
        dx, dy = x - p["foot"][0], y - p["foot"][1]
        # Scale by the player's visible height so the same rule works on
        # near and far touchlines. Prefer feet over torsos and spectators.
        d = hypot(dx, 1.15 * dy)
        choices.append((d, p["id"], side(p), h, dx, dy))
    if not choices:
        return None
    choices.sort()
    d, pid, team, h, dx, dy = choices[0]
    key = columns.get((pid, team))
    if key is None or d > 0.69 * h or dy < -0.45 * h or dy > 0.39 * h:
        return None
    if len(choices) > 1 and choices[1][0] - d < 0.09 * h:
        return None
    player = next(p for p in frame["players"] if p["id"] == pid)
    # A null margin explicitly denotes a track split between contradictory
    # kits. Such a track can still have a touch, but is weak turnover evidence.
    margin = player.get("kit_margin", 1)
    return Contact(
        key, (dx / h, dy / h), h, d / h, margin is not None and margin >= 0.3
    )


def _supported(near, i, fps, breaks):
    """Three measured contacts in four frames, with limited foot-relative slip."""
    c = near[i]
    if c is None or c.distance > 0.54:
        return False
    # Do not extend a run into the moving ball on either side of a kick.
    if c.distance > 0.31 and any(
        0 <= j < len(near)
        and near[j]
        and near[j].key == c.key
        and near[j].distance < c.distance - 0.16
        for j in (i - 1, i + 1)
    ):
        return False
    for start in range(max(0, i - 3), i + 1):
        if any(breaks[start : min(start + 4, len(near))]):
            continue
        window = [
            (j, near[j]) for j in range(start, min(start + 4, len(near))) if near[j]
        ]
        if len(window) < 3 or any(p.key != c.key for _, p in window):
            continue
        if min(p.distance for _, p in window) > 0.42:
            continue
        if all(
            dist(a.offset, b.offset) * fps <= 6.5 * (y - x)
            for (x, a), (y, b) in itertools.pairwise(window)
        ):
            return True
    return False


def _redirect(points, i, h):
    # An isolated touch needs a measured slowdown or a change of direction
    # right at the foot. Passing near a bystander is insufficient.
    if i < 2 or i + 2 >= len(points) or not np.isfinite(points[i - 2 : i + 3]).all():
        return False
    incoming = points[i] - points[i - 2]
    outgoing = points[i + 2] - points[i]
    a, b = np.linalg.norm(incoming), np.linalg.norm(outgoing)
    return (
        0.28 * h < a < 1.5 * h
        and b < 1.5 * h
        and (b < 0.43 * a or incoming @ outgoing < 0.48 * a * b)
    )


def _consistent_flight(valid, path, height, fps):
    """Allow one brief obstruction inside a well-observed, directional flight."""
    gaps = np.diff(valid)
    if (
        len(valid) < 8
        or len(valid) < 0.65 * (valid[-1] + 1)
        or gaps.max() > round(0.32 * fps) + 1
        or sum(gaps > round(0.18 * fps) + 1) != 1
    ):
        return False
    split = int(gaps.argmax()) + 1
    if min(split, len(valid) - split) < 3:
        return False
    delta = path[-1] - path[0]
    distance = np.linalg.norm(delta)
    if (
        distance < 1.4 * height
        or distance < 0.88 * np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    ):
        return False
    # Predict the missing interval independently from each side.
    for seq in (
        np.arange(split - 1, max(-1, split - 6), -1),
        np.arange(split, min(len(valid), split + 5)),
    ):
        change = path[seq[0]] - path[seq[-1]]
        velocity = change / (valid[seq[0]] - valid[seq[-1]])
        if (
            velocity @ delta <= 0
            or np.linalg.norm(velocity * gaps.max() - (path[split] - path[split - 1]))
            > 0.68 * height
        ):
            return False
    return True


def _travel(points, start, end, height, fps, metric):
    segment = points[start : end + 1]
    valid = np.flatnonzero(np.isfinite(segment).all(axis=1))
    if (
        len(valid) < 3
        or len(valid) < 0.55 * len(segment)
        or valid[0] != 0
        or valid[-1] != end - start
    ):
        return False
    path = segment[valid]
    if np.diff(valid).max() > round(0.18 * fps) + 1 and not _consistent_flight(
        valid, path, height, fps
    ):
        return False
    distance = np.linalg.norm(path[-1] - path[0])
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if distance < 0.28 * height or distance < 0.56 * steps.sum():
        return False
    if (steps / np.diff(valid)).max() > height * 1.05 * 25 / fps:
        return False
    # Require ball travel independent of the players at both ends.
    if distance > 0.92 * height and distance * fps / (end - start) > 1.9 * height:
        return True
    # Travel into pitch depth can be very short in image space. Require
    # a well sampled ground trajectory before using metric distance.
    ground = metric[start : end + 1][valid]
    if not np.isfinite(ground).all():
        return False
    length = np.linalg.norm(ground[-1] - ground[0])
    stride = np.linalg.norm(np.diff(ground, axis=0), axis=1)
    return (
        length >= 3
        and length > 0.65 * stride.sum()
        and 3 < length * fps / (end - start) < 35
        and (stride / np.diff(valid)).max() * fps < 45
    )


def _motion(points, i, sign, height, fps, breaks):
    """Robust incoming or outgoing displacement over 0.2 seconds."""
    changes = []
    close = []
    for age in range(1, round(0.32 * fps) + 1):
        j = i + sign * age
        if not 0 <= j < len(points) or breaks[j]:
            break
        if np.isfinite(points[j]).all():
            (changes if age >= round(0.12 * fps) else close).append(
                (points[j] - points[i]) / (j - i)
            )
    if len(changes) < 2:
        changes = close
    if len(changes) < 2:
        return np.zeros(2)
    return np.median(changes, axis=0) * (0.2 * fps / height)


def _supported_peak(frame):
    hit = contact_hit(frame)
    return bool(
        hit
        and (
            frame["ball"]
            or (
                hit.get("visual_component")
                and hit.get("corroborated")
                and hit["score"] >= 0.52
            )
        )
    )


def _contact_windows(near, points, frames, fps, breaks):
    """Find the closest approach per player, keeping one-touch combinations.

    An uninterrupted ball path across a defender's feet is evidence against
    control, even when several boxes in a row are close to those feet.
    """
    runs = {}
    for i, c in enumerate(near):
        if c is None or breaks[i]:
            continue
        groups = runs.setdefault(c.key, [])
        if (
            not groups
            or i - groups[-1][-1] > round(0.21 * fps)
            or any(breaks[groups[-1][-1] : i])
        ):
            groups.append([])
        groups[-1].append(i)
    touches = set()
    passing = set()
    for groups in runs.values():
        for group in groups:
            i = min(group, key=lambda idx: near[idx].distance)
            c = near[i]
            incoming, outgoing = (
                _motion(points, i, s, c.height, fps, breaks) for s in (-1, 1)
            )
            a, b = np.linalg.norm(incoming), np.linalg.norm(outgoing)
            cosine = (incoming @ outgoing) / max(0.00001, a * b)
            if (
                group[-1] - group[0] < 0.32 * fps
                and min(a, b) > 0.45
                and max(a, b) > 0.72
                and cosine > 0.95
                and 0.50 < b / a < 2
            ):
                passing.update(group)
                continue
            if not any(
                _supported_peak(frames[k])
                for k in range(max(0, i - 3), min(len(frames), i + 4))
                if not any(breaks[min(i, k) : max(i, k) + 1])
            ):
                continue
            # A ball arriving and leaving at speed can take only one or
            # two frames to redirect. Require a new heading or a stop.
            turn = min(a, b) > 0.24 and max(a, b) > 0.68 and cosine < 0.89
            score = contact_hit(frames[i]).get("score", 1)
            direction_change = (
                len(group) >= 2 and c.distance < 0.56 and turn and score >= 0.20
            )
            foot_redirect = (
                c.distance < 0.25
                and not any(breaks[max(0, i - 2) : i + 3])
                and _redirect(points, i, c.height)
            )
            single_contact = (
                len(group) == 1
                and c.distance < 0.59
                and a > 0.90
                and (
                    (b > 0.8 and cosine < 0.82)
                    or (
                        b == 0
                        and frames[i].get("contact_ball")
                        and frames[i]["contact_ball"]["score"] >= 0.30
                    )
                )
            )
            if direction_change or foot_redirect or single_contact:
                touches.add(i)
    return touches, passing


def _directional_flight(points, start, end, height, fps):
    """Handle high-rate camera jitter using time-binned progress along the pass.

    Demand intermediate measurements, not just an endpoint on each foot.
    """
    if not 0.22 * fps <= end - start <= 2.35 * fps or height <= 0:
        return False
    segment = points[start : end + 1]
    valid = np.flatnonzero(np.isfinite(segment).all(axis=1))
    if (
        len(valid) < max(7, 0.5 * len(segment))
        or valid[0] != 0
        or valid[-1] != end - start
        or np.diff(valid).max() > round(0.36 * fps) + 1
    ):
        return False
    path = segment[valid] / height
    delta = path[-1] - path[0]
    length = np.linalg.norm(delta)
    if length < 1.18 or not 2.2 < length * fps / (end - start) < 19:
        return False
    if (
        np.linalg.norm(np.diff(path, axis=0), axis=1) * fps / np.diff(valid)
    ).max() > 32:
        return False
    progress = (path - path[0]) @ delta / length**2
    lateral = np.linalg.norm(path - path[0] - progress[:, None] * delta, axis=1)
    if (
        lateral.max() > min(0.85, 0.22 * length)
        or progress.min() < -0.09
        or progress.max() > 1.09
    ):
        return False
    if not all(
        ((progress > lo) & (progress < lo + 0.25)).any() for lo in (0.12, 0.375, 0.63)
    ):
        return False
    bins = valid // max(1, round(0.08 * fps))
    trend = np.array([np.median(progress[bins == b]) for b in np.unique(bins)])
    return bool(len(trend) >= 4 and np.maximum(0, -np.diff(trend)).sum() < 0.065)


def _extended_flight(points, start, end, height, fps):
    """Accept a partially hidden pass only with independently aligned travel."""
    segment = points[start : end + 1]
    valid = np.flatnonzero(np.isfinite(segment).all(axis=1))
    if (
        len(valid) < 8
        or len(valid) < 0.45 * len(segment)
        or valid[0] != 0
        or valid[-1] != end - start
        or np.diff(valid).max() > round(1.1 * fps) + 1
    ):
        return False
    path = segment[valid]
    delta = path[-1] - path[0]
    length = np.linalg.norm(delta)
    steps = np.diff(path, axis=0)
    strides = np.linalg.norm(steps, axis=1)
    if (strides / np.diff(valid)).max() > height * 1.85 * 25 / fps:
        return False
    if (
        length > height * 1.55
        and length > 0.84 * strides.sum()
        and length * fps / (end - start) > 1.85 * height
    ):
        # Require aligned observations along the flight, away from both feet.
        progress = (path - path[0]) @ delta / (length**2)
        return np.count_nonzero((progress > 0.15) & (progress < 0.85)) >= 3
    # A lofted pass into depth can bounce on its way to the receiver.
    # Require continuous measurements, a narrow corridor and an arc.
    return (
        len(valid) > 0.8 * len(segment)
        and end - start > fps
        and abs(delta[1]) > 1.45 * height
        and np.ptp(path[:, 0]) < 1.25 * height
        and np.ptp(path[:, 1]) > 1.65 * height
        and strides.max() < 1.2 * height
    )


def _interception(
    records, near, points, start, end, sender, receiver, height, fps, breaks
):
    """Require a released pass, an uncontested flight and a settled takeover."""

    def held(frame, key, step):
        n = 0
        for dt in range(round(0.48 * fps)):
            j = frame + step * dt
            if j < 0 or j >= len(records) or breaks[j]:
                break
            row = records[j]
            if row["state"] == "controlled":
                if row["possessing_player_id"] != key:
                    break
                if (
                    near[j]
                    and near[j].key == key
                    and near[j].distance < 0.42
                    and near[j].stable_kit
                ):
                    n += 1
        return n

    if held(start, sender, -1) < max(3, round(0.16 * fps)) or held(
        end, receiver, 1
    ) < max(4, round(0.2 * fps)):
        return False
    delta = points[end] - points[start]
    length = np.linalg.norm(delta)
    if length < 1.85 * height or length * fps < 3.6 * height * (end - start):
        return False
    # Loose changes of nearest player in a duel have no separate flight.
    middle = points[start + 1 : end]
    progress = (middle - points[start]) @ delta / length**2
    return (
        sum(
            0.2 < t < 0.8 and (not near[i] or near[i].distance > 0.44)
            for i, t in enumerate(progress, start + 1)
        )
        >= 2
    )


def _distinct_transfer(
    frames, columns, hits, start, end, sender, receiver, height, fps
):
    """A short change of tracker number needs two physically distinct players."""
    if end - start > 1.1 * fps:
        return True
    separated = 0
    close = [False, False]
    limit = min(len(frames), end + round(0.16 * fps) + 1)
    for j in range(start, limit):
        if frames[j].get("cut") or not frames[j]["eligible"]:
            break
        feet = {
            columns.get((p["id"], side(p))): p["foot"] for p in frames[j]["players"]
        }
        if (
            j <= end
            and sender in feet
            and receiver in feet
            and dist(feet[sender], feet[receiver]) > 0.82 * height
        ):
            separated += 1
        for k, pid in enumerate((sender, receiver)):
            if (
                hits[j]
                and pid in feet
                and abs(j - (end if k else start)) <= 0.16 * fps
                and dist(hits[j]["center"], feet[pid]) < 0.65 * height
            ):
                close[k] = True
    if end - start > 0.65 * fps:
        # A genuine through ball may leave the sender off-screen. A
        # fragmented dribble instead loses both the ball and the ID.
        return separated >= 2 or (
            all(close)
            and sum(bool(h) for h in hits[start : end + 1]) > 0.8 * (end - start)
        )
    return separated >= 2 and all(close)


def _release_supported(near, breaks, start, sender, fps):
    # Reject sustained proximity without a close approach. Short
    # one-touch releases already required a velocity change.
    distances = []
    for k in range(start, max(-1, start - round(0.25 * fps) - 1), -1):
        if breaks[k]:
            break
        if near[k] and near[k].key == sender:
            distances.append(near[k].distance)
    return len(distances) < 3 or min(distances) < 0.46


def _disrupted_flight(near, points, start, end, sides, sender, fps):
    """Withhold a completion if a challenge materially alters ball velocity."""
    window = max(2, round(0.20 * fps))
    for j in range(start + window, end - window + 1):
        c = near[j]
        if not c or c.distance > 0.53 or sides[c.key] == sides[sender]:
            continue
        if sum(bool(p and p.key == c.key) for p in near[j - 2 : j + 3]) < 2:
            continue

        def speed(direction, j=j, c=c):
            indices = j + np.arange(max(1, window // 2), window + 1) * direction
            valid = indices[np.isfinite(points[indices]).all(axis=1)]
            if len(valid) < 4:
                return None
            return (
                np.median((points[valid] - points[j]) / (valid - j)[:, None], axis=0)
                * fps
                / c.height
            )

        incoming, outgoing = speed(-1), speed(1)
        if incoming is None or outgoing is None:
            continue
        before, after = hypot(*incoming), hypot(*outgoing)
        if after > max(2.1, 2.25 * before) or (
            min(before, after) > 1.5 and incoming @ outgoing < 0.55 * before * after
        ):
            return True
    return False


def _ground_transfer(frames, hits, columns, records, start, end, sender, receiver, fps):
    """Confirm foreshortened transfers from measured ground motion and two holds."""
    if not 0.26 * fps <= end - start <= 2.6 * fps:
        return False

    def project(i, pt):
        h = frames[i].get("pitch")
        if not h:
            return None
        x, y, z = np.reshape(h["h"], (3, 3)) @ [*pt, 1]
        if z > 0 and -z < x < 106 * z and -z < y < 69 * z:
            return np.array([x / z, y / z])
        return None

    def supported(i, key, direction):
        support = 0
        for dt in range(round(0.32 * fps) + 1):
            j = i + direction * dt
            if (
                not 0 <= j < len(frames)
                or not frames[j]["eligible"]
                or frames[j].get("cut")
            ):
                break
            if records[j]["state"] != "controlled":
                continue
            if records[j]["possessing_player_id"] != key:
                break
            if hits[j] and _supported_peak(frames[j]):
                support += 1
        return support >= max(3, round(0.08 * fps))

    if not supported(start, sender, -1) or not supported(end, receiver, 1):
        return False
    times = []
    positions = []
    feet = []
    common = 0
    for j in range(start, end + 1):
        if not frames[j]["eligible"] or frames[j].get("cut"):
            return False
        if not hits[j]:
            continue
        pt = project(j, hits[j]["center"])
        if pt is None:
            continue
        pair = {
            columns.get((p["id"], side(p))): p["foot"] for p in frames[j]["players"]
        }
        if sender in pair and receiver in pair:
            a, b = project(j, pair[sender]), project(j, pair[receiver])
            if a is not None and b is not None and dist(a, b) > 4:
                common += 1
        if j in (start, end):
            key = sender if j == start else receiver
            foot = project(j, pair[key]) if key in pair else None
            if foot is None or dist(pt, foot) > 2.6:
                return False
            other = receiver if j == start else sender
            if other in pair:
                away = project(j, pair[other])
                if away is None or dist(pt, away) < 4:
                    return False
            feet.append(foot)
        times.append(j)
        positions.append(pt)
    if (
        len(feet) != 2
        or common < 3
        or len(times) < max(7, 0.32 * (end - start + 1))
        or max(np.diff(times)) > 0.55 * fps
        or dist(*feet) < 4.8
    ):
        return False
    displacement = positions[-1] - positions[0]
    length = np.linalg.norm(displacement)
    if length < 3.5 or not 4.2 < length * fps / (end - start) < 30:
        return False
    relative = np.asarray(positions) - positions[0]
    progress = relative @ displacement / length**2
    elapsed = (np.asarray(times) - start) / (end - start)
    lateral = np.linalg.norm(relative - progress[:, None] * displacement, axis=1)
    # Reject jumps in the camera fit, rebounds and two stationary clusters.
    return bool(
        np.max(lateral) < min(2, 0.23 * length)
        and np.quantile(abs(progress - elapsed), 0.90) < 0.19
        and np.max(abs(np.diff(progress)) * length / np.diff(times)) < 0.48 + 34 / fps
        and min(np.diff(progress)) > -0.12
        and np.sum((progress > 0.14) & (progress < 0.86)) >= 3
        and np.sum((progress > 0.08) & (progress < 0.5)) >= 1
        and np.sum((progress > 0.5) & (progress < 0.92)) >= 1
    )


def refine(frames, possession, columns, sides, fps, metric):
    records = possession.to_dict("records")
    hits = [contact_hit(f) for f in frames]
    offsets = np.cumsum([f.get("field_pan", f["pan"]) for f in frames], axis=0)
    points = np.array([h["center"] if h else [np.nan, np.nan] for h in hits]) - offsets
    near = [
        _near(f, hit, columns) if row["state"] != "out_of_play" else None
        for f, hit, row in zip(frames, hits, records, strict=True)
    ]
    breaks = [
        not f["eligible"] or row["state"] == "out_of_play" or bool(f.get("cut"))
        for f, row in zip(frames, records, strict=True)
    ]
    touches, passing = _contact_windows(near, points, frames, fps, breaks)
    events = []
    heights = [
        {
            columns[p["id"], side(p)]: p["box"][3]
            for p in f["players"]
            if (p["id"], side(p)) in columns
        }
        for f in frames
    ]

    def separates(key, index, height):
        # A dribbler carrying the ball past another player is not a pass.
        for p in frames[index]["players"]:
            if columns.get((p["id"], side(p))) == key:
                return dist(p["foot"], hits[index]["center"]) > 0.58 * height
        return True

    last = None
    for i, (f, row, c) in enumerate(zip(frames, records, near, strict=True)):
        if breaks[i]:
            last = None
            continue
        owner = (
            int(row["possessing_player_id"]) if row["state"] == "controlled" else None
        )
        # A whole string of secondary rescans on a boot can move with
        # the foot. Require independent primary detector support nearby.
        visual = _supported(near, i, fps, breaks) and any(
            _supported_peak(frames[k]) and not any(breaks[min(i, k) : max(i, k) + 1])
            for k in range(max(0, i - 3), min(len(frames), i + 4))
        )
        # A sustained dribble may disappear behind the runner. Re-anchor
        # only on a new observed departure next to that uninterrupted track.
        release = False
        if last and c and c.key == last[1] and 3 <= i - last[0] <= 1.2 * fps:
            start = last[0]
            release = (
                not any(hits[start + 1 : i])
                and f["ball"] is not None
                and all(c.key in heights[j] for j in range(start, i + 1))
                and sum(
                    r["state"] == "controlled" and r["possessing_player_id"] == c.key
                    for r in records[max(0, start - round(0.5 * fps)) : start + 1]
                )
                >= 0.2 * fps
                and np.linalg.norm(_motion(points, i, 1, c.height, fps, breaks)) > 0.9
            )
        if visual or i in touches or release:
            owner = c.key
        if (
            i in passing
            or not hits[i]
            or (owner is not None and owner not in heights[i])
        ):
            owner = None
            row.update(
                state="free" if hits[i] else "unknown",
                possessing_team=None,
                possessing_player_id=None,
                candidate_player_id=None,
            )
        # Retain the pitch-based decision when foot evidence is inconclusive.
        if (
            owner is None
            and c
            and i not in passing
            and row["state"] in ("unknown", "free")
        ):
            row.update(state="candidate", candidate_player_id=c.key)
        if owner is not None:
            row.update(
                state="controlled",
                possessing_player_id=owner,
                possessing_team=sides[owner],
            )
            row["source"] = "feet" if visual or i in touches or release else "pitch"
            last = (i, owner)
            row["one_touch"] = i in touches and not visual

    # Establish control before scoring any change of side. A single
    # deflection is not enough to award an interception or start a counter.
    last = None
    for i, (row, c) in enumerate(zip(records, near, strict=True)):
        if breaks[i] or (last and i - last[0] > 2.6 * fps):
            last = None
        if breaks[i] or row["state"] != "controlled":
            continue
        receiver = int(row["possessing_player_id"])
        touch = row.get("one_touch", False)
        h = heights[i][receiver]
        if last and sides[last[1]] != sides[receiver]:
            count = 0
            for j in range(i, min(len(records), i + round(0.36 * fps))):
                if breaks[j]:
                    break
                if records[j]["state"] == "controlled":
                    if records[j]["possessing_player_id"] != receiver:
                        break
                    count += 1
            if count < 3:
                row.update(
                    state="candidate",
                    candidate_player_id=receiver,
                    possessing_player_id=None,
                    possessing_team=None,
                )
                continue
        if last and receiver != last[1]:
            start, sender, height = last
            # Locate closest approach within the reception, not just the
            # first frame at the edge of the player's reach.
            end = i
            if c and receiver == c.key and not touch:
                for j in range(i + 1, min(len(frames), i + 6)):
                    if (
                        breaks[j]
                        or records[j]["state"] != "controlled"
                        or records[j]["possessing_player_id"] != receiver
                        or not near[j]
                        or near[j].key != receiver
                    ):
                        break
                    if near[j].distance < near[end].distance:
                        end = j
            # The screen-space control radius extends well past the foot
            # for passes along the viewing direction. Look back to the
            # closest measured release within the same uninterrupted hold.
            ground = False
            if sides[sender] == sides[receiver] and end - start >= 0.18 * fps:
                release = start
                for j in range(start - 1, max(-1, start - round(0.15 * fps) - 1), -1):
                    if (
                        (events and j < events[-1]["end_frame"])
                        or breaks[j]
                        or breaks[j + 1]
                        or records[j]["state"] != "controlled"
                        or records[j]["possessing_player_id"] != sender
                        or not near[j]
                        or near[j].key != sender
                    ):
                        break
                    if not near[release] or near[j].distance < near[release].distance:
                        release = j
                ground = _ground_transfer(
                    frames, hits, columns, records, release, end, sender, receiver, fps
                )
                if ground:
                    start = release
            if (
                end - start >= 3
                and (
                    ground
                    or any(a["ball"] for a in frames[start : end + 1])
                    or (
                        sides[sender] == sides[receiver]
                        and sum(_supported_peak(a) for a in frames[start : end + 1])
                        >= max(6, 0.55 * (end - start + 1))
                    )
                )
                and (
                    ground
                    or _travel(points, start, end, (height + h) / 2, fps, metric)
                    or (
                        sides[sender] == sides[receiver]
                        and (
                            _extended_flight(points, start, end, (height + h) / 2, fps)
                            or _directional_flight(
                                points, start, end, (height + h) / 2, fps
                            )
                        )
                    )
                )
                and (
                    ground
                    or (
                        separates(sender, end, height) and separates(receiver, start, h)
                    )
                )
                and (
                    ground
                    or end - start > 1.1 * fps
                    or _release_supported(near, breaks, start, sender, fps)
                )
                and not _disrupted_flight(near, points, start, end, sides, sender, fps)
                and _distinct_transfer(
                    frames,
                    columns,
                    hits,
                    start,
                    end,
                    sender,
                    receiver,
                    (height + h) / 2,
                    fps,
                )
                and (
                    sides[sender] == sides[receiver]
                    or _interception(
                        records,
                        near,
                        points,
                        start,
                        end,
                        sender,
                        receiver,
                        (height + h) / 2,
                        fps,
                        breaks,
                    )
                )
            ):
                measured = np.isfinite(points[start : end + 1]).all(axis=1)
                events.append(
                    {
                        "start_frame": start,
                        "end_frame": end,
                        "sender_id": sender,
                        "receiver_id": receiver,
                        "sender_team": sides[sender],
                        "outcome": "completed"
                        if sides[sender] == sides[receiver]
                        else "intercepted",
                        "reception": "touch" if touch else "control",
                        "observed_frames": int(measured.sum()),
                        **({"ground_evidence": True} if ground else {}),
                        "max_gap": int(np.diff(np.flatnonzero(measured)).max() - 1),
                    }
                )
        last = (i, receiver, h)
    endpoints = {event[key] for event in events for key in ("start_frame", "end_frame")}
    for i, row in enumerate(records):
        if row.get("one_touch") and row["state"] == "controlled" and i not in endpoints:
            row.update(
                state="candidate",
                candidate_player_id=row["possessing_player_id"],
                possessing_player_id=None,
                possessing_team=None,
            )
    # A passing lane can cross several players. Do not highlight each one
    # in turn while the measured ball is travelling between two contacts.
    for event in events:
        for row in records[event["start_frame"] + 1 : event["end_frame"]]:
            if row["state"] in ("candidate", "unknown", "free"):
                row.update(state="in_flight", candidate_player_id=None)
    return pd.DataFrame(records), pd.DataFrame(
        events,
        columns=[
            "start_frame",
            "end_frame",
            "sender_id",
            "receiver_id",
            "sender_team",
            "outcome",
            "reception",
            "observed_frames",
            "ground_evidence",
            "max_gap",
        ],
    )
