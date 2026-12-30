"""Offline T1 player reacquisition. Never extrapolate boxes across edits."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from math import hypot, log
from pathlib import Path

import cv2
import numpy as np

from src.vision.t1_teams import TEAMS

CHECKPOINT = Path("outputs/ml/soccer_reid_m10/run_moderate/epoch_06.pth")
SHA = "584568ee5b04237fdf4893b20d8e1eb7f3de2ff2086e10d6f0993981a0ab47cb"


class KitEncoder:
    """Use the frozen M10 masked body encoder only during offline export."""

    def __init__(self):
        from ml.reid.evaluate import choose_device, load_model, seed_all
        from src.vision.world.player_appearance import digest

        if digest(CHECKPOINT) != SHA:
            raise ValueError("Unexpected Soccer-ReID weights")
        seed_all(20261102)
        self.device = choose_device()
        self.model, self.strategy = load_model(CHECKPOINT, device=self.device)
        if self.strategy != "full_masked":
            raise ValueError("Wrong crop policy")

    def __call__(self, images):
        import torch

        from ml.reid.shadow import tensors

        with torch.inference_mode():
            return (
                self.model(tensors(images, self.strategy).to(self.device))[1]
                .cpu()
                .numpy()
            )


@dataclass
class Track:
    pid: int
    votes: Counter = field(default_factory=Counter)
    first: list = field(default_factory=list)
    last: deque = field(default_factory=deque)
    looks: dict = field(default_factory=dict)
    blocked: bool = False

    @property
    def team(self):
        known = set(self.votes) - {"Unknown"}
        if len(known) == 1 and known.issubset(TEAMS):
            return next(iter(known))
        return None


def collect(frames, clip):
    """Bound memory to a second of observations at each end of each path."""
    fps = clip["fps"]
    tracks = {}
    pan = np.zeros(2)
    prev = None
    epoch = 0
    last_visible = None
    for f in frames:
        i = f["frame"]
        shift = np.asarray(f.get("field_pan", f["pan"]), float)
        if prev is not None and (
            f.get("cut")
            or i != prev + 1
            or np.linalg.norm(shift) > 0.12 * clip["width"]
            or (
                f["eligible"]
                and last_visible is not None
                and i - last_visible > max(2, 0.12 * fps)
            )
        ):
            epoch += 1
            pan = np.zeros(2)
        prev = i
        if not f["eligible"]:
            continue
        last_visible = i
        pitch = f.get("pitch")
        matrix = np.reshape(pitch["h"], (3, 3)) if pitch else None
        pan = pan + shift
        people = f["players"]
        for p in people:
            key = p["id"]
            if key not in tracks:
                tracks[key] = Track(key, last=deque(maxlen=round(fps)))
            track = tracks[key]
            track.votes[p["team"]] += 1
            track.blocked |= bool(p.get("keeper_team"))
            foot = p["foot"]
            x, y, w, h = p["box"]
            ground = None
            if matrix is not None:
                u, v, z = matrix @ [*foot, 1]
                if z > 1e-7 and -2 * z <= u <= 107 * z and -2 * z <= v <= 70 * z:
                    ground = [float(u / z), float(v / z)]
            clear = (
                h >= 23
                and w >= 8
                and x > 1
                and x + w < clip["width"] - 1
                and y + h < clip["height"] - 1
                and not any(
                    q is not p
                    and abs(q["foot"][0] - foot[0]) < 0.45 * (w + q["box"][2])
                    and abs(q["foot"][1] - foot[1]) < 0.65 * h
                    for q in people
                )
            )
            sample = (i, epoch, (foot - pan).tolist(), ground, p["box"], bool(clear))
            if len(track.first) < round(fps):
                track.first.append(sample)
            track.last.append(sample)
    return tracks


def requests(tracks, fps):
    wanted = defaultdict(list)
    for key, t in tracks.items():
        if not t.team or t.blocked or len(t.first) < 4:
            continue
        for end, rows in enumerate([t.first, list(reversed(t.last))]):
            chosen = []
            for i, epoch, _, _, box, clear in rows:
                if epoch != rows[0][1] or abs(i - rows[0][0]) > fps:
                    break
                if not clear or any(abs(i - j) < 0.18 * fps for j in chosen):
                    continue
                chosen.append(i)
                wanted[i].append((key, end, box))
                if len(chosen) == 3:
                    break
    return wanted


def appearance(tracks, clip, video, encoder):
    wanted = requests(tracks, clip["fps"])
    if not wanted:
        return
    capture = cv2.VideoCapture(str(video))
    samples = defaultdict(list)
    images = []
    keys = []

    def flush():
        if not images:
            return
        for k, v in zip(keys, encoder(images), strict=True):
            samples[k].append(v)
        images.clear()
        keys.clear()

    try:
        if (int(capture.get(3)), int(capture.get(4))) != (
            clip["width"],
            clip["height"],
        ) or int(capture.get(7)) != clip["frames"]:
            raise ValueError("Player video geometry or clock mismatch")
        for i in range(max(wanted) + 1):
            if not capture.grab():
                raise ValueError("Truncated player video")
            if i not in wanted:
                continue
            ok, image = capture.retrieve()
            if not ok:
                raise ValueError("Player source decode failed")
            for key, end, (x, y, w, h) in wanted[i]:
                crop = image[max(0, int(y)) : int(y + h), max(0, int(x)) : int(x + w)]
                if crop.size:
                    keys.append((key, end))
                    images.append(crop.copy())
            if len(images) >= 48:
                flush()
        flush()
    finally:
        capture.release()
    for (key, end), vectors in samples.items():
        pooled = np.mean(vectors, axis=0)
        tracks[key].looks[end] = (
            pooled / max(1e-6, np.linalg.norm(pooled)),
            len(vectors),
        )


@dataclass
class Endpoint:
    pid: int
    team: str
    time: int
    epoch: int
    image: tuple
    pitch: tuple | None
    height: float
    look: tuple | None
    count: int
    edge: bool
    side: int = 0
    outward: float = 0.0


def endpoint(track, end, clip):
    rows = list(reversed(track.last)) if end else track.first
    first, epoch = rows[0][:2]
    fps = clip["fps"]
    samples = []
    for r in rows:
        if (
            r[1] != epoch
            or abs(r[0] - first) > 0.42 * fps
            or (samples and abs(r[0] - samples[-1][0]) > 0.17 * fps)
        ):
            break
        samples.append(r)
    if len(samples) < 3:
        return None
    height = float(np.median([r[4][3] for r in samples]))
    if height < 12:
        return None

    def fit(field, bound):
        valid = [r for r in samples if r[field] is not None]
        if len(valid) < 3 or abs(first - valid[0][0]) > 0.08 * fps:
            return None
        times = (np.array([r[0] for r in valid]) - first) / fps
        xy = np.asarray([r[field] for r in valid])
        i, j = np.triu_indices(len(valid), max(1, len(valid) // 3))
        v = np.median((xy[j] - xy[i]) / (times[j] - times[i])[:, None], axis=0)
        intercept = xy - times[:, None] * v
        p = np.median(intercept, axis=0)
        if np.quantile(np.linalg.norm(intercept - p, axis=1), 0.8) > bound:
            return None
        return p, v

    image = fit(2, 0.20 * height)
    if image is None:
        return None
    ground = fit(3, 0.72)
    if ground is not None and np.linalg.norm(ground[1]) > 11:
        ground = None
    x, _, w, _ = rows[0][4]
    edge = min(x, clip["width"] - x - w) < 0.4 * height
    side = (
        -1 if x < 0.65 * height else 1 if x + w > clip["width"] - 0.65 * height else 0
    )
    # Samples run away from the boundary into the visible track on both ends.
    earlier = samples[-1][4]
    outward = side * (x + w / 2 - earlier[0] - earlier[2] / 2) / height
    return Endpoint(
        track.pid,
        track.team,
        first,
        epoch,
        image,
        ground,
        height,
        track.looks.get(end),
        len(samples),
        edge,
        side,
        outward,
    )


def residual(a, b, seconds, scale):
    # Reconstruct displacement from each end, with bounded extrapolation
    # so a noisy last stride cannot propel a player across the pitch.
    delta = (b[0] - a[0]) / scale
    step = min(seconds, 1.65)
    errors = [np.linalg.norm(delta - v * step / scale) for v in (a[1], b[1])]
    return float(np.linalg.norm(delta)), float(0.35 * min(errors) + 0.65 * max(errors))


def position_cost(start, end, dt, scale, reach, uncertainty, similarity):
    """Compare the last measured position, two-sided path and masked body."""
    delta = (end[0] - start[0]) / scale
    distance = np.linalg.norm(delta)
    projected = (start[1] + end[1]) * (0.5 * min(dt, 3) / scale)
    miss = np.linalg.norm(delta - projected)
    appearance = (1 - similarity) / 0.16 if similarity is not None else 0.7
    return float(
        0.50 * distance / reach
        + 0.32 * miss / uncertainty
        + 0.18 * appearance
        + 0.012 * dt
    )


def edge_score(a, b, elapsed, similarity):
    """An off-screen return must enter at the same boundary in the same shot."""
    if (
        not a.side
        or a.side != b.side
        or a.epoch != b.epoch
        or similarity is None
        or min(a.count, b.count) < 4
        or min(a.outward, b.outward) < -0.18
        or similarity < min(0.955, 0.84 + 0.023 * elapsed)
        or (elapsed > 1 and min(a.look[1], b.look[1]) < 2)
    ):
        return None
    height = (a.height + b.height) / 2
    scale = abs(log(a.height / b.height))
    dx, dy = (b.image[0] - a.image[0]) / height
    if (
        scale > 0.32
        or abs(dy) > 0.48 + 0.50 * elapsed
        or abs(dx) > 0.48 + 4.4 * elapsed
    ):
        return None
    # Horizontal displacement can be large as the camera turns. Give the
    # vertical lane and the player's previous field location more weight.
    predicted = (a.image[1] + b.image[1]) * (0.5 * min(elapsed, 1.5) / height)
    travel = hypot(dx / (0.55 + 4 * elapsed), dy / (0.46 + 0.55 * elapsed))
    residual = hypot(
        (dx - predicted[0]) / (0.55 + 2.6 * elapsed),
        (dy - predicted[1]) / (0.42 + 0.57 * elapsed),
    )
    if residual > 1.35 or travel > 1.15:
        return None
    if a.pitch and b.pitch:
        separation = np.linalg.norm(b.pitch[0] - a.pitch[0])
        if separation > min(34, 1.8 + 10 * elapsed):
            return None
        travel = 0.70 * travel + 0.30 * separation / (1.8 + 7 * elapsed)
    if (
        elapsed > 1
        and max(a.outward, b.outward) < 0.10
        and (similarity < 0.96 or travel > 0.2)
    ):
        return None
    return float(
        0.50 * travel
        + 0.27 * residual
        + 0.16 * (1 - similarity) / 0.15
        + 0.07 * scale / 0.32
        + 0.018 * elapsed
    ), "pan"


def score(a, b, fps, *, joint=True, position=True):
    """Reject weak identities before comparing alternative assignments."""
    elapsed = (b.time - a.time) / fps
    if elapsed <= 0 or elapsed > 9 or a.team != b.team or a.pid == b.pid:
        return None
    cut = a.epoch != b.epoch
    sim = None
    if a.look is not None and b.look is not None:
        sim = float(np.clip(a.look[0] @ b.look[0], 0, 1))
    if sim is not None and sim < 0.76:
        return None
    if (
        position
        and not cut
        and a.side
        and (b.side or a.outward > 0.12 or elapsed > 0.45)
    ):
        return edge_score(a, b, elapsed, sim)
    if position and cut and elapsed <= 3.5:
        if (
            not a.pitch
            or not b.pitch
            or sim is None
            or min(a.count, b.count) < 5
            or min(a.look[1], b.look[1]) < 2
            or sim < 0.80 + 0.022 * elapsed
        ):
            return None
        # Screen coordinates are unrelated across edits. Work in metres.
        delta = b.pitch[0] - a.pitch[0]
        expected = (a.pitch[1] + b.pitch[1]) * (0.5 * min(elapsed, 3))
        if (
            np.linalg.norm(delta) > min(35, 1.4 + 10 * elapsed)
            or np.linalg.norm(delta - expected) > 2 + 4.5 * elapsed
        ):
            return None
        return position_cost(
            a.pitch, b.pitch, elapsed, 1, 1.8 + 7 * elapsed, 1.35 + 3 * elapsed, sim
        ), "cut"
    pitch = None
    if a.pitch is not None and b.pitch is not None:
        travel, error = residual(a.pitch, b.pitch, elapsed, 1)
        if cut and joint:
            # Integrate both velocities over the hidden interval. A player
            # turning or slowing down can plausibly miss both linear forecasts.
            step = min(elapsed, 2.5)
            expected = (a.pitch[1] + b.pitch[1]) * (0.5 * step)
            error = 0.45 * error + 0.55 * np.linalg.norm(
                b.pitch[0] - a.pitch[0] - expected
            )
        if travel <= min(33, 1.4 + 10 * elapsed):
            pitch = error / (1.25 + 2 * elapsed)
    scale = abs(log(a.height / b.height))
    if cut:
        # Never compare screen coordinates or interpolate through an edit.
        if (
            pitch is None
            or pitch > 1
            or sim is None
            or min(a.count, b.count) < 5
            or min(a.look[1], b.look[1]) < 2
            or sim < 0.84 + min(0.10, elapsed * 0.018)
        ):
            return None
        return 0.5 * pitch + 0.32 * (1 - sim) / 0.13 + 0.032 * elapsed, "cut"
    height = (a.height + b.height) / 2
    travel, error = residual(a.image, b.image, elapsed, height)
    screen = error / (0.33 + 1.4 * elapsed)
    if scale > 0.45 or travel > min(24, 0.48 + 6 * elapsed):
        return None
    if elapsed > 0.55 and (sim is None or sim < 0.83):
        return None
    if elapsed > 2 and (pitch is None or pitch > 1 or sim < 0.895):
        return None
    if elapsed > 4:
        if not (a.edge or b.edge) or sim < 0.93:
            return None
        if not (a.edge and b.edge) and (pitch > 0.55 or screen > 0.45):
            return None
    if screen > 1.15 and (pitch is None or pitch > 0.55 or screen > 2):
        return None
    if sim is None and (screen > 0.48 or scale > 0.25 or elapsed > 0.36):
        return None
    if pitch is not None and pitch > 1.5 and elapsed > 0.45:
        return None
    if position and elapsed <= 3.5:
        # Same shot: camera-compensated foot displacement in body heights.
        cost = position_cost(
            a.image,
            b.image,
            elapsed,
            height,
            0.46 + 4.3 * elapsed,
            0.33 + 1.7 * elapsed,
            sim,
        )
        if pitch is not None and pitch < 1:
            cost = 0.7 * cost + 0.3 * position_cost(
                a.pitch, b.pitch, elapsed, 1, 1.8 + 7 * elapsed, 1.35 + 3 * elapsed, sim
            )
        return cost + 0.36 * scale, "pan" if a.edge or b.edge else "gap"
    motion = screen if pitch is None else 0.62 * screen + 0.38 * min(pitch, 1.5)
    appearance_cost = (1 - sim) if sim is not None else 0.32
    return 0.53 * motion + (
        1.6 if elapsed > 1 else 0.7
    ) * appearance_cost + 0.52 * scale + 0.025 * elapsed, (
        "pan" if a.edge or b.edge else "gap"
    )


def _resolve_competition(edges, fps):
    """Resolve competing returns jointly, allowing every player to stay unmatched.

    A teammate with a better, already claimed match should no longer block
    the next best pairing. Reject close alternatives to the whole assignment.
    """
    from scipy.optimize import linear_sum_assignment

    # Each endpoint can participate once as a departure and once as a return.
    components = defaultdict(list)
    for edge in edges:
        a, b, cost, reason = edge
        limit = 0.56 if reason == "cut" or b.time - a.time > 3 * fps else 0.68
        if cost < limit:
            components[("out", a.pid)].append(edge)
            components[("in", b.pid)].append(edge)
    while components:
        pending = [next(iter(components))]
        component = {}
        while pending:
            for edge in components.pop(pending.pop(), ()):
                a, b = edge[:2]
                component[a.pid, b.pid] = edge
                pending.extend([("out", a.pid), ("in", b.pid)])
        left = sorted({i for i, _ in component})
        right = sorted({j for _, j in component})
        # A private dummy column for each departure makes rejection free.
        values = np.zeros((len(left), len(right) + len(left)))
        for (i, j), (a, b, cost, reason) in component.items():
            limit = 0.56 if reason == "cut" or b.time - a.time > 3 * fps else 0.68
            values[left.index(i), right.index(j)] = limit - cost
        rows, cols = linear_sum_assignment(values, maximize=True)
        best = values[rows, cols].sum()
        for i, j in zip(rows, cols, strict=True):
            gain = values[i, j]
            if gain <= 0:
                continue
            a, b, cost, reason = component[left[i], right[j]]
            margin = 0.14 if reason == "cut" or b.time - a.time > fps else 0.10
            if gain < margin:
                continue
            values[i, j] = 0
            alternative = values[linear_sum_assignment(values, maximize=True)].sum()
            values[i, j] = gain
            if best - alternative >= margin:
                yield a, b, cost, reason


def match(tracks, clip, events, *, joint=True, position=True, edges_only=False):
    """Resolve clear reciprocal matches first, then competing assignments."""
    fps = clip["fps"]
    starts = []
    ends = []
    for t in tracks.values():
        if not t.team or t.blocked:
            continue
        for end, group in enumerate([starts, ends]):
            e = endpoint(t, end, clip)
            if e:
                group.append(e)
    starts.sort(key=lambda e: e.time)
    ends.sort(key=lambda e: e.time)
    left = 0
    forward = defaultdict(list)
    backward = defaultdict(list)
    edges = []
    for a in ends:
        while left < len(starts) and starts[left].time <= a.time:
            left += 1
        for j in range(left, len(starts)):
            b = starts[j]
            if b.time - a.time > 9 * fps:
                break
            if edges_only and (not a.side or a.side != b.side or a.epoch != b.epoch):
                continue
            candidate = score(a, b, fps, joint=joint, position=position)
            if candidate is None:
                continue
            cost, reason = candidate
            forward[a.pid].append((cost, b.pid))
            backward[b.pid].append((cost, a.pid))
            edges.append((a, b, cost, reason))
    aliases = {}
    links = []
    conflicts = [
        (e["player_id"], e["receiver_id"])
        for e in events
        if e.get("receiver_id") is not None
    ]
    strong = []
    for a, b, cost, reason in edges:
        margin = 0.15 if reason == "cut" or b.time - a.time > fps else 0.10
        limit = 0.56 if reason == "cut" or b.time - a.time > 3 * fps else 0.68
        if (
            cost > limit
            or any(c < cost + margin for c, key in forward[a.pid] if key != b.pid)
            or any(c < cost + margin for c, key in backward[b.pid] if key != a.pid)
        ):
            continue
        strong.append((a, b, cost, reason))
    if joint:
        claimed = {a.pid for a, b, _, _ in strong}
        reserved = {b.pid for a, b, _, _ in strong}
        remaining = [
            e for e in edges if e[0].pid not in claimed and e[1].pid not in reserved
        ]
        strong.extend(_resolve_competition(remaining, fps))
    for a, b, cost, reason in sorted(strong, key=lambda edge: edge[1].time):
        previous = aliases.get(a.pid, a.pid)
        if any(
            {aliases.get(x, x), aliases.get(y, y)} == {previous, b.pid}
            for x, y in conflicts
        ):
            continue
        aliases[b.pid] = previous
        links.append({"id": previous, "from": a.time, "to": b.time, "reason": reason})
        if reason == "pan" and a.side and a.side == b.side:
            links[-1]["edge"] = "right" if a.side > 0 else "left"
    return aliases, links


class Retention:
    """Apply one immutable mapping to the entire recording, including Ask."""

    def __init__(self, tracks, clip, summary, video, encoder):
        if summary.get("edge_retention"):
            raise ValueError("Already linked")
        self.upgrade = bool(summary.get("position_retention"))
        if encoder is not None:
            appearance(tracks, clip, video, encoder)
        events = summary["clip_stats"]["events"]
        self.ids, links = match(tracks, clip, events, edges_only=self.upgrade)
        summary["edge_retention"] = True
        summary["edge_links"] = sum(r["reason"] == "pan" for r in links)
        self.clip = clip
        self.counts = Counter()
        for k, t in tracks.items():
            self.counts[self.ids.get(k, k)] += sum(t.votes.values())
        self.corrections = summary.get("position_repairs", 0)
        self.removed = set()
        self.returns = {(e["to"], e["id"]): e for e in links}
        self.players = {}
        self.carriers = {}
        self.estimates = 0
        self.summary = summary
        for old in summary.get("returns", []):
            self.remap(old)
            links.append(old)
        summary["returns"] = sorted(links, key=lambda link: link["to"])
        summary["joint_retention"] = True
        summary["position_retention"] = True
        summary["reid_sha256"] = SHA
        for e in events:
            self.remap(e)
            if e.get("receiver_id") is not None and e["receiver_id"] == e["player_id"]:
                raise ValueError("Identity link collapsed a pass")
        for spell in summary["spells"]:
            spell[2] = self.ids.get(spell[2], spell[2])
        self.protected = {e[k] for e in events for k in ("player_id", "receiver_id")}
        self.protected.update(spell[2] for spell in summary["spells"])
        self.protected.update(e["id"] for e in links)

    def remap(self, row, mapping=None):
        if mapping is None:
            mapping = self.ids
        self.remap_fields(row, mapping)

    @staticmethod
    def remap_fields(row, mapping):
        if row:
            for key in (
                "id",
                "owner",
                "nearest",
                "proximity_support",
                "player_id",
                "receiver_id",
                "blocker",
            ):
                if key in row:
                    row[key] = mapping.get(row[key], row[key])

    def update(self, rows):
        from src.vision.t1_persistence import stable_paths

        for f in rows:
            self.remap(f)
            for key in ("control", "on_ball", "ball_estimate"):
                self.remap(f.get(key))
            for p in (*f["players"], *f.get("player_estimates", ())):
                self.remap(p)
        changes = (
            {}
            if self.upgrade
            else stable_paths(rows, self.clip, self.counts, self.protected)
        )
        self.corrections += len(changes)
        removed = Counter(k for _, k in changes)
        self.removed.update(k for k, n in removed.items() if n == self.counts[k])
        reassigned = {(rows[t]["frame"], k) for t, k in changes}
        for t, f in enumerate(rows):
            i = f["frame"]
            for p in f["players"]:
                k = p["id"]
                if (t, k) in changes:
                    p["id"] = changes[t, k]
                    p["residual_px_s"] = None
                    mapping = {k: p["id"]}
                    self.remap(f, mapping)
                    for key in ("control", "on_ball", "ball_estimate"):
                        self.remap(f.get(key), mapping)
            if f.get("on_ball"):
                self.carriers[i] = f["on_ball"]
            occupied = set()
            for p in f["players"]:
                pid = p["id"]
                seen = self.players.setdefault(str(pid), [i, i, 0])
                if pid in occupied or (seen[2] and seen[1] >= i):
                    raise ValueError("Overlapping player IDs")
                occupied.add(pid)
                if (event := self.returns.get((i, pid))) is not None:
                    if seen[1] != event["from"]:
                        raise ValueError("Invalid return")
                    if i - seen[1] > 1:
                        p["reacquired_after"] = i - seen[1] - 1
                    p["residual_px_s"] = None
                elif "reacquired_after" in p:
                    if not seen[2] or i <= seen[1] + 1:
                        del p["reacquired_after"]
                    else:
                        p["reacquired_after"] = i - seen[1] - 1
                seen[1] = i
                seen[2] += 1
            kept = []
            for p in f.get("player_estimates", []):
                if p["id"] in self.removed or any(
                    (p.get(anchor), p["id"]) in reassigned
                    for anchor in ("start", "end")
                ):
                    continue
                # A measured box always supersedes a pre-existing dashed
                # position after an island repair or a return.
                if p["id"] in occupied:
                    continue
                occupied.add(p["id"])
                kept.append(p)
            if "player_estimates" in f:
                f["player_estimates"] = kept
                self.estimates += len(kept)

    def finish(self):
        s = self.summary
        if (
            len(self.players) + len(self.ids) + len(self.removed) != s["tracks"]
            or sum(p[2] for p in self.players.values()) != s["boxes"]
        ):
            raise ValueError("Player inventory changed")
        s.update(
            tracks=len(self.players),
            short_tracks=sum(p[2] <= 3 for p in self.players.values()),
            player_estimates=self.estimates,
            position_repairs=self.corrections,
        )


def retain_short(result, clip, video, encoder):
    from src.vision.t1 import Possession
    from src.vision.t1_identity import number_participants
    from src.vision.t1_persistence import stable_paths

    rows = result["frames"]
    s = result["summary"]
    # Resolve dense interleaved fragments before comparing distant endpoints.
    # Otherwise a weak old appearance may claim a player still in view.
    protected = {
        e[k] for e in s["clip_stats"]["events"] for k in ("player_id", "receiver_id")
    }
    protected.update(e["id"] for e in s.get("returns", ()))
    counts = Counter(p["id"] for f in rows for p in f["players"])
    fixes = (
        {}
        if s.get("position_retention")
        else stable_paths(rows, clip, counts, protected, whole_clip=True)
    )
    aliases = {k: v for (_, k), v in fixes.items()}
    if aliases:
        for f in rows:
            for row in (
                f,
                *f["players"],
                *f.get("player_estimates", ()),
                f.get("control"),
                f.get("on_ball"),
                f.get("ball_estimate"),
            ):
                Retention.remap_fields(row, aliases)
        for spell in s["spells"]:
            spell[2] = aliases.get(spell[2], spell[2])
        s["tracks"] -= len(aliases)
    retention = Retention(collect(rows, clip), clip, s, video, encoder)
    retention.update(rows)
    retention.finish()
    s["position_repairs"] += len(fixes)
    if retention.ids or (retention.corrections and not retention.upgrade) or aliases:
        s["identity_links"] += (
            len(retention.ids) + len(retention.removed) + len(aliases)
        )
        s["predicted_returns"] = sum(
            "reacquired_after" in p for f in rows for p in f["players"]
        )
        number_participants(result, clip["fps"], clip)
        proximity = Possession()
        for f in rows:
            support = proximity.step(
                [dict(p, team=p.get("shirt", p["team"])) for p in f["players"]],
                f["ball"]["center"] if f["ball"] else None,
            )
            f.update(
                nearest=proximity.nearest,
                streak=proximity.streak,
                proximity_support=support,
            )
        s["longest_streak"] = max(f["streak"] for f in rows)
    return (
        len(retention.ids)
        + (0 if retention.upgrade else retention.corrections)
        + len(fixes)
    )
