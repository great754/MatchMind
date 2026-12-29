"""Short player-relative ball predictions for T1. Never update detector or possession state."""

from itertools import pairwise
from math import dist, exp, hypot
from statistics import median


def _player(row, track):
    return next(
        (
            p
            for p in row["players"]
            if p["id"] == track and p.get("shirt", p["team"]) != "Referee"
        ),
        None,
    )


def _offset(person, center):
    height = person["box"][3]
    return tuple((x - y) / height for x, y in zip(center, person["foot"], strict=True))


def _control(frames, end, fps):
    """Estimate a local motion model from consecutive observations at one player's feet."""
    last = frames[end]
    track = last["nearest"]
    if track is None or not last["ball"] or not last["eligible"]:
        return None
    offsets = []
    for i in range(end, max(-1, end - round(0.24 * fps)), -1):
        row = frames[i]
        if not row["eligible"] or not row["ball"] or row["nearest"] != track:
            break
        person = _player(row, track)
        if not person or person["box"][3] <= 0:
            break
        center = row["ball"]["center"]
        offset = _offset(person, center)
        if hypot(*offset) > 0.45 or not -0.32 <= offset[1] <= 0.16:
            break
        if any(
            p["id"] != track
            and dist(p["foot"], center)
            <= dist(person["foot"], center) + 0.04 * person["box"][3]
            for p in row["players"]
        ):
            break
        offsets.append(offset)
    if len(offsets) < max(3, round(fps * 0.16)):
        return None

    # Median increments resist one-frame foot jitter. Avoid attaching a ball
    # travelling past the player, or extrapolating through a kick.
    velocity = tuple(median(a[k] - b[k] for a, b in pairwise(offsets)) for k in (0, 1))
    if (
        hypot(*velocity) * fps > 1.8
        or dist(offsets[0], offsets[1]) * fps > 4
        or dist(offsets[0], offsets[-1]) > 0.32
    ):
        return None
    return track, offsets[0], velocity, len(offsets)


def predict_gap(frames, start, clip):
    """Yield estimates only until loss of support or the next detector observation."""
    if start <= 0 or start >= len(frames):
        return
    fps = clip["fps"]
    control = _control(frames, start - 1, fps)
    if control is None:
        return
    track, offset, velocity, support = control
    anchor = frames[start - 1]
    owner = anchor.get("proximity_support", anchor["owner"]) == track
    # Use the full possession decision for a longer horizon. Shorter evidence
    # supports only a provisional ball location, never a change to possession.
    limit = int(fps * (0.6 if owner else 0.32))
    previous = _player(anchor, track)
    for i in range(start, min(start + limit, len(frames))):
        row = frames[i]
        if (
            row["ball"]
            or not row["eligible"]
            or row["frame"] != anchor["frame"] + i - start + 1
        ):
            break
        player = _player(row, track)
        if not player:
            break
        height = player["box"][3]
        expected = [x + dx for x, dx in zip(previous["foot"], row["pan"], strict=True)]
        if (
            not 0.70 <= height / previous["box"][3] <= 1.4
            or dist(expected, player["foot"]) > height * 0.32
            or hypot(*row["pan"]) > clip["width"] * 0.16
        ):
            break
        age = i - start + 1
        # The foot track already includes pan, zoom and the player's own motion.
        # Dampen relative velocity and revert toward the foot as uncertainty grows.
        t = age / fps
        drift = fps * 0.06 * (1 - exp(-t / 0.06))
        center = [
            p + height * (d + v * drift) * exp(-t / 0.55)
            for p, d, v in zip(player["foot"], offset, velocity, strict=True)
        ]
        if not (0 <= center[0] < clip["width"] and 0 <= center[1] < clip["height"]):
            break
        if any(
            p["id"] != track and dist(p["foot"], center) <= dist(player["foot"], center)
            for p in row["players"]
        ):
            break
        yield {
            "center": center,
            "player_id": track,
            "anchor": anchor["frame"],
            "support": support,
            "basis": "possession" if owner else "proximity",
            "radius_px": max(5.0, height * (0.10 + 0.40 * t)),
        }
        previous = player


def _contradicted(frames, start, estimates):
    """Use reacquisition only to veto a carry, never as an inferred observation."""
    after = start + len(estimates)
    if after >= len(frames) or not frames[after]["ball"]:
        return False
    row = frames[after]
    last = estimates[-1]
    carrier = _player(row, last["player_id"])
    if not carrier:
        return True
    # A release or a jump to an unrelated object breaks this hypothesis.
    return dist(carrier["foot"], row["ball"]["center"]) > min(
        65.0, 0.55 * carrier["box"][3]
    )


def infer(result, clip):
    frames = result["frames"]
    for row in frames:
        row.pop("ball_estimate", None)
    count = 0
    for start, row in enumerate(frames):
        if start and row["eligible"] and not row["ball"] and frames[start - 1]["ball"]:
            estimates = list(predict_gap(frames, start, clip))
            if not estimates or _contradicted(frames, start, estimates):
                continue
            for i, estimate in enumerate(estimates, start):
                frames[i]["ball_estimate"] = estimate
                count += 1
    result["summary"]["estimated"] = count
