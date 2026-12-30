"""Look for visual evidence around a recent carrier before inferring a hidden ball.

This pass runs after possession. Its results never seed contacts, subsequent
search windows or the observation counters.
"""

from collections import Counter
from math import dist, hypot
from statistics import median

from src.vision.t1_fusion import pixel_peak
from src.vision.t1_teams import TEAMS
from src.vision.t1_temporal import _break, _compact_ball


class CarrierVideo:
    """Decode source pixels only for requested frames, in clock order."""

    def __init__(self, path, clip):
        import cv2

        self.video = cv2.VideoCapture(str(path))
        self.next = 0
        if any(
            round(self.video.get(prop)) != clip[k]
            for prop, k in [(3, "width"), (4, "height"), (7, "frames")]
        ):
            self.video.release()
            raise ValueError("Mismatched carrier search video")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.video.release()

    def __call__(self, i):
        if i < self.next:
            raise ValueError("Out of order carrier search")
        while self.next < i:
            if not self.video.grab():
                raise ValueError("Truncated carrier video")
            self.next += 1
        ok, image = self.video.read()
        if not ok:
            raise ValueError("Unavailable carrier pixels")
        self.next += 1
        return image


def _hit(row):
    if row.get("penalty_mark") or "contact_ball" in row:
        return None
    return row["ball"] or row.get("ball_recovery")


def _near(row, center):
    players = sorted(
        (dist(p["foot"], center) / p["box"][3], p["id"], p)
        for p in row["players"]
        if p["box"][3] > 0
    )
    if not players or players[0][0] > 0.46:
        return
    d, k, p = players[0]
    if (p["team"] not in TEAMS and not p.get("keeper_team")) or (
        len(players) > 1 and players[1][0] - d < 0.055
    ):
        return
    x, y = ((a - b) / p["box"][3] for a, b in zip(center, p["foot"], strict=True))
    if -0.34 <= y <= 0.14:
        return k, (x, y), p


def _history(rows, end, clip):
    fps = clip["fps"]
    history = []
    for i in range(end, max(-1, end - round(0.36 * fps)), -1):
        row = rows[i]
        if i < end and _break(row, rows[i + 1], clip["width"]):
            break
        if not (hit := _hit(row)):
            if i == end or "contact_ball" in row or row.get("penalty_mark"):
                break
            continue
        near = _near(row, hit["center"])
        if not near:
            break
        k, xy, p = near
        history.append((k, i, xy, p, hit))
    if not history:
        return
    k = history[0][0]
    track = [x for x in history if x[0] == k]
    if (
        len(track) < max(3, round(0.11 * fps))
        or len(track) < 0.75 * len(history)
        or history[1][0] != k
    ):
        return
    _, _, xy, p, _ = track[0]
    # Reject an outgoing kick, a newly contested ball or a fast flyby.
    if (
        dist(xy, track[1][2]) * fps / (end - track[1][1]) > 4.5
        or dist(xy, track[-1][2]) > 0.34
        or dist(xy, track[-1][2]) * fps / (end - track[-1][1]) > 1.95
    ):
        return
    size = median(sum(h["bbox"][2:]) / 2 for *_, h in track)
    offset = [0.65 * xy[j] + 0.35 * median(t[2][j] for t in track[:5]) for j in (0, 1)]
    return p, offset, size, len(track)


def _search(row, person, xy, size, age, read_frame, yellow):
    """Require local image evidence even for a weak original detector peak."""
    height = person["box"][3]
    radius = max(4, min(0.32 * height, 0.16 * height + age * 0.35 * height))
    options = []
    for pool in ("candidates", "local", "wide", "rescan", "reverse"):
        for hit in row.get(pool, ()):
            d = dist(hit["center"], xy)
            w, h = hit["bbox"][2:]
            if (
                d <= radius
                and hit["score"] >= 0.065
                and 0.48 * size <= min(w, h) <= max(w, h) <= 1.75 * size
                and dist(hit["center"], person["foot"]) <= 0.5 * height
            ):
                options.append((d / radius - 0.45 * hit["score"], pool, hit))
    if not options and not yellow:
        return
    image = read_frame(row["frame"])
    if yellow:
        peak = pixel_peak(image, xy, max(4, size), radius)
        if peak and peak["score"] >= 0.56:
            return dict(peak, pool="pixels")
    for _, pool, hit in sorted(options, key=lambda x: x[0]):
        if _compact_ball(image, hit):
            return dict(hit, pool=pool)


def blend_estimate(rows, i, start, clip):
    """Dampen foot jitter with the last sighting moved by camera translation."""
    row = rows[i]
    estimate = row["ball_estimate"]
    x, y = _hit(rows[start - 1])["center"]
    for f in rows[start : i + 1]:
        dx, dy = f.get("field_pan", f["pan"])
        x += dx
        y += dy
    u, v = estimate["center"]
    # A sprint must not drag the inferred position away from the player.
    weight = min(0.35, 0.55 * estimate["radius_px"] / max(1, hypot(x - u, y - v)))
    point = [u + weight * (x - u), v + weight * (y - v)]
    if 0 <= point[0] < clip["width"] and 0 <= point[1] < clip["height"]:
        estimate["center"] = point


def carrier_display(row):
    """Highlight a likely carrier only when the possession engine is undecided."""
    if row.get("control", {}).get("state") != "unknown" or row.get("owner") is not None:
        return
    peak = row.get("carrier_peak")
    point = peak or row.get("ball_estimate")
    if not point or not (peak or point.get("carrier_search")):
        return
    player = next((p for p in row["players"] if p["id"] == point["player_id"]), None)
    if player and (team := player.get("keeper_team", player["team"])) in TEAMS:
        row["on_ball"] = {
            "player_id": player["id"],
            "team": team,
            "basis": "candidate" if peak else "occlusion",
        }


def recover_carrier(rows, clip, read_frame, *, yellow=False):
    """Resolve gaps from frozen measurements. Keep visual and inferred points separate."""
    stats = Counter()
    fps = clip["fps"]
    for f in rows:
        f.pop("carrier_peak", None)
        if f.get("ball_estimate", {}).get("carrier_search"):
            f.pop("ball_estimate")
    for start in range(1, len(rows)):
        if (
            not _hit(rows[start - 1])
            or _hit(rows[start])
            or not rows[start]["eligible"]
        ):
            continue
        history = _history(rows, start - 1, clip)
        if not history:
            continue
        prev, offset, size, n = history
        k = prev["id"]
        anchor = rows[start - 1]
        limit = 0.54 if anchor.get("owner") == k else 0.36
        pending = []
        for i in range(start, min(len(rows), start + round(limit * fps))):
            row = rows[i]
            if (
                _break(rows[i - 1], row, clip["width"])
                or "contact_ball" in row
                or row.get("penalty_mark")
                or _hit(row)
                or row.get("owner") not in (None, k)
            ):
                break
            player = next(
                (
                    p
                    for p in row["players"]
                    if p["id"] == k and p["team"] == prev["team"]
                ),
                None,
            )
            if player is None:
                break
            h = player["box"][3]
            projected = [
                a + b
                for a, b in zip(
                    prev["foot"], row.get("field_pan", row["pan"]), strict=True
                )
            ]
            if (
                not 0.72 <= h / prev["box"][3] <= 1.38
                or dist(projected, player["foot"]) > 0.29 * h
            ):
                break
            age = (i - start + 1) / fps
            center = [
                p + v * h * (1 - 0.65 * age)
                for p, v in zip(player["foot"], offset, strict=True)
            ]
            if not (0 <= center[0] < clip["width"] and 0 <= center[1] < clip["height"]):
                break
            if any(
                p["id"] != k
                and dist(p["foot"], center) < dist(player["foot"], center) + 0.035 * h
                for p in row["players"]
            ):
                break
            # Do not replace a two-ended trajectory with a conflicting carry.
            existing = row.get("ball_estimate")
            if (
                existing
                and existing["basis"] in ("carrier", "interpolated", "backcast")
                and dist(existing["center"], center) > 0.3 * h
            ):
                break
            hit = _search(row, player, center, size, age, read_frame, yellow)
            pending.append((i, center, h, hit))
            prev = player
        if not pending:
            continue
        stop = pending[-1][0] + 1
        if (
            stop < len(rows)
            and not _break(rows[stop - 1], rows[stop], clip["width"])
            and (next_hit := _hit(rows[stop]))
        ):
            # A pass landing elsewhere contradicts the carry hypothesis.
            q = next((p for p in rows[stop]["players"] if p["id"] == k), None)
            if not q or dist(q["foot"], next_hit["center"]) > 0.57 * q["box"][3]:
                continue
        for j, (i, center, h, hit) in enumerate(pending):
            row = rows[i]
            stats["searched"] += 1
            if hit and (
                hit["score"] >= 0.55
                or any(
                    other and dist(hit["center"], other["center"]) < 0.32 * h
                    for t, _, _, other in pending[max(0, j - 2) : j + 3]
                    if t != i
                )
            ):
                row["carrier_peak"] = dict(hit, player_id=k, anchor=anchor["frame"])
                row.pop("ball_estimate", None)
                carrier_display(row)
                stats["visual"] += 1
                continue
            if "ball_estimate" in row:
                continue
            age = (i - start + 1) / fps
            x, y, w, bh = next(p["box"] for p in row["players"] if p["id"] == k)
            screened = (
                x - 0.08 * h <= center[0] <= x + w + 0.08 * h
                and y + 0.62 * h <= center[1] <= y + bh + 0.07 * h
            )
            if not screened and age > 0.20:
                continue
            row["ball_estimate"] = {
                "center": center,
                "player_id": k,
                "anchor": anchor["frame"],
                "support": n,
                "radius_px": max(5, h * (0.11 + 0.35 * age)),
                "basis": "screened" if screened else "proximity",
                "carrier_search": True,
            }
            if screened:
                row["ball_estimate"]["blocker"] = k
            blend_estimate(rows, i, start, clip)
            carrier_display(row)
            stats["inferred"] += 1
    return stats
