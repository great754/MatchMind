"""Visual goal-mouth and ball-flight evidence for the offline T1 viewer."""

from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from src.vision.t1_evidence import contact_hit, side
from src.vision.t1_teams import TEAMS


def goal_posts(gray, strict=False):
    # Paired uprights joined by a bright crossbar. Work at a fixed scale.
    h, _w = gray.shape
    white = (gray >= 174).astype(np.uint8)
    stripe = cv2.subtract(gray, cv2.blur(gray, (15, 1)))
    if strict:
        mask = cv2.morphologyEx(
            white * (stripe > 15), cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8)
        )
        mask = cv2.dilate(mask, np.ones((1, 3), np.uint8))
    else:
        vertical = ((gray > 150) & (stripe > 10)).astype(np.uint8)
        mask = cv2.dilate(vertical, np.ones((1, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((6, 1), np.uint8))
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((max(27, int(0.052 * h)), 1), np.uint8)
    )
    posts = []
    for x, y, b, l, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if b > 18 or y + l > h * 0.91 or l > h * 0.42 or y + l < 0.19 * h:
            continue
        posts.append((float(x + b / 2), float(y), float(l)))
    goals = []
    bright = cv2.dilate(white, np.ones((7, 1), np.uint8))
    for (x, y, a), (u, v, b) in combinations(sorted(posts), 2):
        width = u - x
        if (
            not 0.75 * max(a, b) < width < 3.75 * max(a, b)
            or abs(y - v) > 0.6 * width
            or min(a, b) < 0.5 * max(a, b)
        ):
            continue
        xs = np.arange(int(x) + 3, int(u) - 2)
        ys = np.rint(y + (xs - x) * (v - y) / width).astype(int)
        bar = max(bright[np.clip(ys + d, 0, h - 1), xs].mean() for d in (-5, -2, 1))
        if bar >= 0.63:
            goals.append([x, y, a, u, v, b, round(float(bar), 3)])
    return goals


def peaks(gray, image, before, after):
    # Small local brightness peaks survive motion blur even when the
    # classifier loses the ball. Keep these distinct from neural detections.
    contrast = cv2.subtract(gray, cv2.blur(gray, (13, 13)))
    delta = cv2.subtract(gray, cv2.max(before, after))
    smooth = cv2.GaussianBlur(cv2.min(delta, contrast), (3, 3), 0.9)
    b, g, r = cv2.split(image)
    turf = ((cv2.subtract(g, r) > 2) & (cv2.subtract(g, b) > 16)).astype(np.uint8) * 255
    surround = cv2.blur(turf, (23, 23))
    mask = (
        (smooth >= 7)
        & (smooth == cv2.dilate(smooth, np.ones((7, 7), np.uint8)))
        & (surround > 28)
    )
    y, x = np.where(mask)
    good = (x >= 6) & (y >= 6) & (x < gray.shape[1] - 6) & (y < gray.shape[0] - 6)
    x, y = x[good], y[good]
    score = smooth[y, x].astype(float)
    for dx, dy in ((5, 0), (0, 5), (4, 4), (4, -4)):
        score -= 0.23 * np.minimum(smooth[y + dy, x + dx], smooth[y - dy, x - dx])
    keep = np.flatnonzero(score >= 6)
    keep = keep[np.argsort(-score[keep] - 0.07 * surround[y[keep], x[keep]])[:100]]
    return (
        np.column_stack([x[keep], y[keep], score[keep], surround[y[keep], x[keep]]])
        .astype(int)
        .tolist()
    )


def extract(path, clip, frames, *, offset=0):
    capture = cv2.VideoCapture(str(path))
    rows = []
    try:
        if offset and not capture.set(cv2.CAP_PROP_POS_FRAMES, offset):
            raise ValueError("Cannot seek to source window")
        pan = (
            np.cumsum([a.get("field_pan", a["pan"]) for a in frames], axis=0)
            * 704
            / clip["width"]
        )
        history = {}
        for i in range(clip["frames"]):
            ok, image = capture.read()
            if not ok:
                raise ValueError("Incomplete T1 video")
            small = cv2.resize(
                image,
                (704, round(704 * clip["height"] / clip["width"])),
                interpolation=cv2.INTER_AREA,
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            red = cv2.addWeighted(small[:, :, 2], 0.7, gray, 0.3, 0)
            history[i] = (small, red)
            rows.append([goal_posts(gray) + goal_posts(gray, True), []])
            if i >= 4:
                k = i - 2
                img, cur = history[k]
                views = []
                for j in (i - 4, i):
                    dx, dy = np.rint(pan[k] - pan[j]).astype(int)
                    views.append(np.roll(history[j][1], (dy, dx), axis=(0, 1)))
                rows[k][1] = peaks(cur, img, *views)
                del history[i - 4]
    finally:
        capture.release()
    return rows


def locate_goals(rows, frames, clip):
    """Track paired posts across views, carrying the fit across brief gaps."""
    scale = 704 / clip["width"]
    pan = np.cumsum([a.get("field_pan", a["pan"]) for a in frames], axis=0) * scale
    fits = []
    epoch = 0
    epochs = []
    for i, (pairs, _) in enumerate(rows):
        if frames[i].get("cut") or not frames[i]["eligible"]:
            epoch += 1
        epochs.append(epoch)
        valid = []
        for x, y, a, u, v, b, bar in pairs:
            size = (a + b) * 0.5
            if (
                min(a, b) < 26
                or not 1.04 * size < u - x < 3.12 * size
                or abs(y - v) > 0.43 * (u - x)
                or y < 0.06 * clip["height"] * scale
                or max(a, b) > 1.52 * min(a, b)
            ):
                continue
            if not frames[i]["eligible"]:
                continue
            # In the broadcast side view the crossbar slopes toward the near post.
            direction = 1 if v > y else -1
            if abs(v - y) < 0.035 * (u - x) or direction * ((u + x) / 2 - 352) < -165:
                continue
            score = size * bar * (min(a, b) / max(a, b)) ** 0.5
            valid.append(
                (score, np.array([x, y, a, u, v, b]) - np.tile([*pan[i], 0], 2))
            )
        fits.append(sorted(valid, key=lambda p: -p[0])[:3])
    goals = {}
    for i in range(len(rows)):
        if not frames[i]["eligible"]:
            continue
        radius = round(0.35 * clip["fps"])
        values = [
            (j, score, g)
            for j in range(max(0, i - radius), min(i + radius + 1, len(rows)))
            if epochs[i] == epochs[j]
            for score, g in fits[j]
        ]
        if len(values) < 4:
            continue
        coords = np.array([g for j, score, g in values])
        best = 0
        for _, _, g in sorted(values, key=lambda p: -p[1])[:6]:
            valid = np.max(abs(coords - g), axis=1) < 0.45 * g[2]
            agree = {j for ok, (j, _, _) in zip(valid, values, strict=True) if ok}
            score = len(agree) * g[2]
            if len(agree) >= 4 and score > best:
                goals[i] = np.median(coords[valid], axis=0) + np.tile([*pan[i], 0], 2)
                best = score
    return goals, pan


def moving_peaks(rows, frames, scale, pan):
    clouds = []
    for i, (_, points) in enumerate(rows):
        a = np.array(points, dtype=float).reshape(-1, 4)
        a[:, :2] -= pan[i]
        clouds.append(a)
    trees = [cKDTree(a[:, :2]) for a in clouds]
    result = []
    for i, a in enumerate(clouds):
        moving = np.ones(len(a), bool)
        for j in (i - 2, i + 2):
            if 0 <= j < len(rows):
                moving &= trees[j].query(a[:, :2])[0] > 2.6
        values = a[moving]
        hit = contact_hit(frames[i])
        if hit:
            xy = np.array(hit["center"]) * scale - pan[i]
            values = np.vstack([values, [*xy, 100 + 100 * hit["score"], 0]])
        result.append(values)
    return result


def flights(rows, frames, clip):
    goals, pan = locate_goals(rows, frames, clip)
    scale = 704 / clip["width"]
    fps = clip["fps"]
    peaks = moving_peaks(rows, frames, scale, pan)
    trees = [cKDTree(a[:, :2]) for a in peaks]
    options = []
    for i, g in goals.items():
        x, y, a, u, v, b = g
        h = (a + b) / 2
        direction = np.sign(v - y)
        if (
            i < 4
            or min(y, v) < 0.085 * scale * clip["height"]
            or h < 0.075 * scale * clip["height"]
        ):
            continue
        if any(f.get("cut") or not f["eligible"] for f in frames[i - 4 : i + 1]):
            continue
        # Fit in the camera-stabilized image plane. A ball in the air
        # cannot be projected through the ground homography as a foot.
        for end in peaks[i]:
            ex, ey = end[:2] + pan[i]
            along = (ex - x) / (u - x)
            down = (ey - y - along * (v - y)) / h
            if not -0.85 < along < 1.85 or not -0.18 < down < 1.75:
                continue
            if not -0.2 < along < 1.2 and (along - 0.5) * direction > 0:
                continue
            speeds = (end[:2] - peaks[i - 4][:, :2]) / 4
            ids = np.flatnonzero(
                (np.linalg.norm(speeds, axis=1) > h * 2 / fps)
                & (np.linalg.norm(speeds, axis=1) < h * 17 / fps)
                & (abs(speeds[:, 1]) < h * 10 / fps)
            )
            if not len(ids):
                continue
            # A pair of points is not a trajectory. Seed only velocities
            # supported by another peak near the midpoint.
            ids = ids[
                trees[i - 2].query(end[:2] - 2 * speeds[ids])[0] < max(4, 0.11 * h)
            ]
            for k in ids:
                velocity = speeds[k]
                path = [(i, end)]
                for j in range(i - 1, max(-1, i - round(1.25 * fps)), -1):
                    last, point = path[-1]
                    if (
                        frames[j + 1].get("cut")
                        or not frames[j]["eligible"]
                        or last - j > 3
                    ):
                        break
                    if not len(peaks[j]):
                        continue
                    error = peaks[j][:, :2] - point[:2] + velocity * (last - j)
                    dist = np.sum(error**2, axis=1)
                    m = np.argmin(dist)
                    if (
                        dist[m]
                        > (max(2.9, 0.070 * h) * (1 + 0.25 * (last - j - 1))) ** 2
                    ):
                        continue
                    point_j = peaks[j][m]
                    new = (point[:2] - point_j[:2]) / (last - j)
                    if np.dot(new, velocity) <= 0:
                        break
                    velocity = 0.48 * new + 0.52 * velocity
                    path.append((j, point_j))
                if len(path) < 5:
                    continue
                start, begin = path[-1]
                delta = (end[:2] - begin[:2]) / h
                travel = np.linalg.norm(delta)
                speed = travel * fps / (i - start)
                if (
                    travel < 0.45
                    or speed < 2.1
                    or delta[1] > 0.45
                    or len(path) < 0.6 * (i - start + 1)
                ):
                    continue
                origin = begin[:2] + pan[i]
                center = np.array([(x + u) / 2, (y + v + h) / 2])
                if (
                    np.linalg.norm(origin - center)
                    - np.linalg.norm(end[:2] + pan[i] - center)
                    < 0.38 * h
                ):
                    continue
                if delta[0] * direction < 0 and delta[1] > -0.28:
                    continue
                scores = np.array([p[2] for j, p in path])
                if np.mean(scores) < 23:
                    continue
                if (travel < 0.78 or speed < 3.4) and (
                    np.mean(scores) < 60 or delta[1] > -0.28 or i - start > 0.38 * fps
                ):
                    continue
                clear = sum(p[3] > 175 for j, p in path)
                if clear < 3 and sum(scores > 100) < 4:
                    continue
                if not -0.16 < along < 1.16 or down > 1.18:
                    # Require an approach into the mouth within a short
                    # extrapolation, even when the net swallows the visual peak.
                    steps = np.arange(0.03, 0.41, 0.03) * fps / (i - start)
                    future = along + steps * delta[0] * h / (u - x)
                    # Use the final tangent for a lob, not its initial rise.
                    j, prior = path[min(len(path) - 1, 3)]
                    slope = (end[1] - prior[1]) / (i - j)
                    below = (
                        down
                        + steps * (i - start) * slope / h
                        - (future - along) * (v - y) / h
                    )
                    # An airborne effort can dip below the crossbar after
                    # disappearing against the crowd. Bound the drop by gravity.
                    drop = 4.905 * (steps * (i - start) / fps) ** 2 / 2.44
                    if not np.any(
                        (future > 0)
                        & (future < 1)
                        & (below + drop > -0.15)
                        & (below < 1.1)
                    ):
                        continue
                score = (
                    len(path)
                    + 2.5 * travel
                    + 0.03 * np.mean(scores)
                    + min(4, sum(scores > 100))
                    + clear
                )
                options.append((score, start, i, along, down, travel, path[::-1], g))
    options.extend(_sparse_flights(goals, pan, rows, frames, scale, fps))
    return sorted(options, key=lambda x: -x[0])


def _sparse_flights(goals, pan, rows, frames, scale, fps):
    """Recover blurred finishes with a measured kick and separated optical peaks."""
    for i, g in goals.items():
        x, y, a, u, v, b = g
        h = (a + b) / 2
        if h < 32:
            continue
        for start in range(max(0, i - round(fps * 0.8)), i - 7):
            f = frames[start]
            hit = contact_hit(f)
            if not hit or f.get("owner") is None or hit["score"] < 0.2:
                continue
            if any(
                t.get("cut") or not t["eligible"] for t in frames[start + 1 : i + 1]
            ):
                continue
            if any(contact_hit(t) for t in frames[start + 1 : start + 4]):
                continue
            origin = np.array(hit["center"]) * scale - pan[start]
            for ex, ey, q, t in rows[i][1]:
                along = (ex - x) / (u - x)
                down = (ey - y - along * (v - y)) / h
                if not 0 <= along <= 1 or not 0 <= down <= 1 or q < 15:
                    continue
                delta = np.array([ex, ey]) - pan[i] - origin
                travel = np.linalg.norm(delta) / h
                if (
                    travel < 1.6
                    or not 5 < travel * fps / (i - start) < 16
                    or delta[0] * (v - y) <= 0
                ):
                    continue
                path = [(start, np.array([*origin, 100 + 100 * hit["score"], 0]))]
                for j in range(start + 2, i - 1):
                    # A measured contact may precede release by one frame.
                    expected = (
                        origin + delta * (j - start - 1) / (i - start - 1) + pan[j]
                    )
                    matches = [
                        p
                        for p in rows[j][1]
                        if p[2] >= 12
                        and p[3] > 140
                        and (p[0] - expected[0]) ** 2 + (p[1] - expected[1]) ** 2
                        < (0.14 * h) ** 2
                    ]
                    if matches:
                        point = np.array(max(matches, key=lambda p: p[2]), float)
                        point[:2] -= pan[j]
                        path.append((j, point))
                if len(path) < 4 or path[-1][0] - path[1][0] < (i - start) * 0.33:
                    continue
                path.append((i, np.array([ex - pan[i, 0], ey - pan[i, 1], q, t])))
                if sum(
                    bool(contact_hit(row)) for row in frames[start + 1 : i + 1]
                ) > 0.25 * (i - start):
                    continue
                yield 2 * len(path) + 3 * travel, start, i, along, down, travel, path, g


def _origin(frames, start, point, scale):
    players = sorted(
        (
            np.linalg.norm(p["foot"] - point / scale) / max(1, p["box"][3]),
            p["id"],
            side(p),
        )
        for p in frames[start]["players"]
    )
    if not players:
        return None, None, float("inf")
    distance, pid, team = players[0]
    if (
        distance > 0.52
        or team not in TEAMS
        or (len(players) > 1 and players[1][0] - distance < 0.11)
    ):
        return None, None, distance
    return pid, team, distance


def _pitch(frame, xy):
    if frame.get("pitch"):
        x, y, z = np.reshape(frame["pitch"]["h"], (3, 3)) @ [*xy, 1]
        if z > 0:
            return x / z, y / z
    return None


def refine_shots(stats, frames, clip, rows):
    """Fuse metric attempts and image-space flights. Never award an official goal."""
    scale = 704 / clip["width"]
    fps = clip["fps"]
    pan = np.cumsum([f.get("field_pan", f["pan"]) for f in frames], axis=0) * scale
    transfers = [e for e in stats["events"] if e["kind"] != "shot"]
    ranked = []
    for score, start, end, along, down, travel, path, g in flights(rows, frames, clip):
        x, y, a, u, v, b = g
        # A crossbar-shaped advertisement far from either goal isn't a target.
        location = _pitch(
            frames[end], np.array([(x + u) / 2, (y + a + v + b) / 2]) / scale
        )
        if location is not None and (
            min(abs(location[0]), abs(105 - location[0])) > 10
            or abs(location[1] - 34) > 14
        ):
            continue
        if any(min(e["end"], end) - max(e["start"], start) > 2 for e in transfers):
            continue
        origin = path[0][1][:2] + pan[start]
        # A corner can cross the goal rectangle in image space while still
        # travelling towards the penalty spot. Do not score the delivery.
        release = _pitch(frames[start], origin / scale)
        if (
            release
            and min(abs(release[0]), abs(105 - release[0])) < 3
            and min(abs(release[1]), abs(68 - release[1])) < 6
        ):
            continue
        pid, team, distance = _origin(frames, start, origin, scale)
        if distance > 0.84 or travel * fps / (end - start) > 14:
            continue
        # A runner or boot can form a very clean trajectory. Check that
        # the peak separates from its source and travels in one direction.
        xy = np.array([p[:2] for _, p in path])
        if (
            np.linalg.norm(xy[-1] - xy[0])
            < 0.89 * np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        ):
            continue
        on_path = [
            j
            for j, p in path
            if contact_hit(frames[j])
            and np.linalg.norm(
                np.array(contact_hit(frames[j])["center"]) * scale - pan[j] - p[:2]
            )
            < 0.14 * a
        ]
        if sum(frames[j].get("owner") is not None for j in on_path[2:]) > 0.50 * len(
            path
        ):
            continue
        conflicting = sum(bool(contact_hit(frames[j])) for j, _ in path) - len(on_path)
        # In a calibrated colour scan, avoid awarding shots for a boot or
        # kit highlight crossing the goal while the ball is elsewhere.
        # A separate long airborne trajectory into the goal can outlast
        # the detector, especially against the crowd or the keeper.
        sustained = (
            len(path) >= max(10, 0.6 * (end - start + 1))
            and 0 <= along <= 1
            and 0 <= down <= 1.03
        )
        if (
            clip.get("color_support")
            and not sustained
            and (len(on_path) < 2 or conflicting > len(on_path))
        ):
            continue
        if (
            sum(frames[j].get("owner") is not None for j, _ in path) > 0.75 * len(path)
            and travel > 1
            and on_path
        ):
            continue
        if not on_path and len(path) < 7 and travel * fps / (end - start) > 8:
            continue
        if (end - start) > 0.88 * fps and pid is None and not 0 < along < 1:
            continue
        if pid is not None and any(
            p["id"] == pid
            and np.linalg.norm(p["foot"] - (xy[-1] + pan[end]) / scale)
            < 0.58 * p["box"][3]
            for p in frames[end]["players"]
        ):
            continue
        # Reaching the visible mouth supports a candidate. Extrapolation
        # towards it supports a shot only. Neither resolves goal-line depth.
        goal = bool(0 <= along <= 1 and 0 <= down <= 1.03)
        support = len(on_path)
        score += min(6, support) + 6 * goal - 6 * distance
        if score < 12 or (not support and not goal and score < 21):
            continue
        # Prefer the last measured touch just before the visible flight.
        anchored = False
        for j in range(
            min(start + 2, end - 3), max(-1, start - round(0.2 * fps) - 1), -1
        ):
            if any(t.get("cut") or not t["eligible"] for t in frames[j : start + 1]):
                break
            carrier = frames[j].get("on_ball")
            if (
                not carrier
                or carrier["basis"] != "control"
                or not contact_hit(frames[j])
            ):
                continue
            gap = np.linalg.norm(
                np.array(contact_hit(frames[j])["center"]) * scale - pan[j] - xy[0]
            )
            if gap < (0.4 + 0.45 * abs(start - j)) * a:
                start = j
                pid, team = carrier["player_id"], carrier["team"]
                score += 3
                anchored = True
                break
        if (
            not on_path
            and not anchored
            and len(path) < 7
            and (distance > 0.5 or conflicting >= 0.5 * len(path))
        ):
            continue
        if not on_path and len(path) < 7 and conflicting == len(path):
            continue
        if not on_path and not anchored:
            # A second moving object at the other side of the box cannot
            # be the shot if a different player still controls the ball.
            if any(
                frames[j].get("owner") is not None
                and frames[j]["owner"] != pid
                and contact_hit(frames[j])
                and np.linalg.norm(
                    np.array(contact_hit(frames[j])["center"]) * scale - pan[j] - xy[0]
                )
                > 2 * a
                for j in range(max(0, start - 2), start + 1)
                if not any(f.get("cut") for f in frames[j : start + 1])
            ):
                continue
            if len(path) < 7 and conflicting and len(path) < end - start:
                continue
        if any(e["start"] < start < e["end"] for e in transfers):
            continue
        # A nearby defender is often the nearest foot on a blocked shot.
        # A conflict with the defending keeper leaves authorship unresolved.
        if team and any(
            p.get("keeper_team") == team
            and np.linalg.norm(
                np.asarray(p["foot"]) * scale
                - (np.array([(x + u) / 2, (y + a + v + b) / 2]) - pan[end] + pan[start])
            )
            < 3 * max(a, b)
            for p in frames[start]["players"]
        ):
            pid, team = None, None
        posts = np.array([[x, y + a], [x, y], [u, v], [u, v + b]]) - pan[end]
        trace = {j: ((p[:2] + pan[j]) / scale).round(2).tolist() for j, p in path}
        event = {
            "kind": "shot",
            "start": start,
            "end": end,
            "player_id": pid,
            "receiver_id": None,
            "team": team,
            "goal_candidate": goal,
            "basis": "visual",
            "flight_samples": len(path),
        }
        ranked.append((score, event, posts, trace))
    shots = []
    for _, event, posts, trace in sorted(ranked, key=lambda e: -e[0]):
        start, end = event["start"], event["end"]
        if any(
            min(end, s["end"]) - max(start, s["start"]) > -1.25 * fps
            and not any(
                f.get("cut")
                for f in frames[min(start, s["start"]) : max(end, s["end"]) + 1]
            )
            for s in shots
        ):
            continue
        shots.append(event)
        for i in range(start, end + 1):
            frames[i]["shot_view"] = {
                "posts": ((posts + pan[i]) / scale).round(2).tolist(),
                "peak": trace.get(i),
                "goal_candidate": event["goal_candidate"],
            }
    for e in stats["events"]:
        if e["kind"] != "shot":
            continue
        if any(
            min(e["end"], s["end"]) - max(e["start"], s["start"]) > -fps for s in shots
        ):
            continue
        # Ground-plane fallback when the posts are obscured. Demand a
        # measured approach to the goal line, not just a velocity vector.
        for row in frames[e["start"] : e["end"] + 1]:
            hit = contact_hit(row)
            loc = hit and _pitch(row, hit["center"])
            if loc and min(abs(loc[0]), abs(105 - loc[0])) < 3 and abs(loc[1] - 34) < 6:
                shots.append(dict(e, basis="pitch", goal_candidate=False))
                break
    stats["events"] = sorted(transfers + shots, key=lambda e: e["start"])
    stats["visual_review"] = True
