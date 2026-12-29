"""Measure T1 consistency on cached short clips, without treating it as accuracy."""

import json
from collections import Counter
from math import dist

import cv2
import numpy as np

from scripts.prepare_t1_library import LIBRARY
from src.vision.t1_camera import _mark_error
from src.vision.t1_identity import bridge_players
from src.vision.t1_teams import TEAMS


def check_camera(frames, steps, marks, clip, counts):
    for i, f in enumerate(frames):
        p = f["pitch"]
        if not p:
            continue
        counts["mapped"] += 1
        counts["refits"] += int(bool(p.get("refined")))
        counts["stabilized"] += int(bool(p.get("stabilized")))
        h = np.reshape(p["h"], (3, 3))
        if str(i) in marks:
            residual = _mark_error(h, marks[str(i)], clip["width"], clip["height"])
            if residual is not None:
                counts["line_samples"] += 1
                counts["line_error_over_2.5m"] += int(residual > 2.5)
        if (
            not i
            or not steps[i]
            or f.get("cut")
            or not frames[i - 1]["pitch"]
            or len(f["players"]) < 3
        ):
            continue
        prev = np.reshape(frames[i - 1]["pitch"]["h"], (3, 3)) @ np.linalg.inv(steps[i])
        feet = np.array([[p["foot"] for p in f["players"]]], float)
        delta = cv2.perspectiveTransform(feet, h) - cv2.perspectiveTransform(feet, prev)
        counts["adjacent_fits"] += 1
        counts["map_jumps_over_3m"] += int(np.median(np.linalg.norm(delta, axis=2)) > 3)


def check_players(frames, clip, counts, errors):
    # Hide all team boxes for 0.4 s at once. Compare only the same IDs
    # actually seen throughout, and report abstentions separately.
    n = round(0.4 * clip["fps"])
    for start in range(8, len(frames) - n - 8, n):
        window = frames[start - 8 : start + n + 8]
        if any(not r["eligible"] or r.get("cut") for r in window):
            continue
        truth = [
            {p["id"]: p for p in r["players"] if p["team"] in TEAMS} for r in window
        ]
        ids = set.intersection(*(set(t) for t in truth))
        counts["held_player_gaps"] += len(ids)
        if not ids:
            continue
        hidden = [
            dict(r, frame=i, players=[] if 8 <= i < 8 + n else r["players"])
            for i, r in enumerate(window)
        ]
        pan = np.cumsum([r.get("field_pan", r["pan"]) for r in hidden], axis=0)
        bridge_players(hidden, pan, clip)
        for i in range(8, 8 + n):
            for p in hidden[i].get("player_estimates", []):
                key = p["id"]
                if key not in ids:
                    continue
                counts["reconstructed_gaps"] += int(i == 8)
                base = truth[7][key]["foot"]
                target = truth[i][key]
                errors.append(
                    [
                        dist(x, target["foot"]) / target["box"][3]
                        for x in (base, base + pan[i] - pan[7], p["foot"])
                    ]
                )


def main():
    counts = Counter()
    errors = []
    for clip in json.loads((LIBRARY / "index.json").read_text()):
        if clip["group"] == "Full match":
            continue
        folder = LIBRARY / clip["id"]
        r = json.loads((folder / "tracks.json").read_text())
        cam = json.loads((folder / "pitch-camera-v5.json").read_text())
        path = folder / "pitch-lines.json"
        marks = json.loads(path.read_text()) if path.exists() else None
        frames = r["frames"]
        if (
            r["source_sha256"] != clip["sha256"]
            or cam["sha256"] != clip["sha256"]
            or (marks and marks["sha256"] != clip["sha256"])
            or len(frames) != clip["frames"]
            or len(cam["steps"]) != len(frames)
        ):
            raise ValueError("T1 diagnostic inputs disagree")
        check_camera(
            frames, cam["steps"], marks["frames"] if marks else {}, clip, counts
        )
        check_players(frames, clip, counts, errors)
        counts.update(e["kind"] for e in r["summary"]["clip_stats"]["events"])
        counts.update(
            {
                k: r["summary"].get(k, 0)
                for k in (
                    "local_recoveries",
                    "reverse_recoveries",
                    "player_estimates",
                    "predicted_returns",
                )
            }
        )
    print(dict(counts))
    if errors:
        print(
            "Median foot error in player heights (static, pan, bridge)",
            np.median(errors, axis=0).round(4).tolist(),
        )


if __name__ == "__main__":
    main()
