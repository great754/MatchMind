"""Compare motion against holding a previous T1 fit still on simulated dropouts.

These are dependent checks against the pre-existing camera pipeline. They do
not measure error against independently surveyed field coordinates.
"""

import json
from collections import Counter
from statistics import median

import numpy as np

from scripts.prepare_t1_pitch import ROOT
from src.vision.t1_camera import recover


def project(pitch, points):
    h = np.asarray(pitch["h"]).reshape(3, 3)
    xy = points @ h.T
    return xy[:, :2] / xy[:, 2, None]


def check(frames, steps, clip, seconds):
    n = round(clip["fps"] * seconds)
    trials = 0
    errors = []
    for start in range(0, len(frames) - n, n):
        window = frames[start : start + n + 1]
        if any(not f["pitch"] or f["pitch"]["source"] == "estimated" for f in window):
            continue
        target = window[-1]
        if not target["players"]:
            continue
        pts = np.array([[*p["foot"], 1.0] for p in target["players"]])
        reference = project(target["pitch"], pts)
        inside = ((reference >= 0) & (reference <= [105, 68])).all(axis=1)
        if not inside.any():
            continue
        trials += 1
        hidden = [window[0]] + [dict(f, pitch=None) for f in window[1:]]
        recover(
            hidden,
            steps[start : start + n + 1],
            clip["width"],
            clip["height"],
            clip["fps"],
        )
        if hidden[-1]["pitch"]:
            errors.append(
                [
                    np.median(
                        np.linalg.norm(
                            (project(f["pitch"], pts) - reference)[inside], axis=1
                        )
                    )
                    for f in (hidden[0], hidden[-1])
                ]
            )
    return trials, errors


def main():
    total = Counter()
    trials = Counter()
    errors = {0.5: [], 1.0: []}
    for clip in json.loads((ROOT / "index.json").read_text()):
        if clip["group"] == "Full match":
            continue  # The long recording has a separate ball-only timeline.
        folder = ROOT / clip["id"]
        tracks = json.loads((folder / "tracks.json").read_text())
        camera = json.loads((folder / "pitch-camera-v5.json").read_text())
        frames = tracks["frames"]
        if not (
            camera["sha256"] == tracks["source_sha256"] == clip["sha256"]
            and len(frames) == len(camera["steps"]) == clip["frames"]
        ):
            raise ValueError("Camera source or timeline mismatch")
        count = Counter()
        for i, f in enumerate(frames):
            count["eligible"] += int(f["eligible"])
            p = f["pitch"]
            if not p:
                continue
            h = np.array(p["h"]).reshape(3, 3)
            if not f["eligible"] or not np.isfinite(h).all() or np.linalg.det(h) <= 0:
                raise ValueError("Invalid mapped frame")
            count["mapped"] += 1
            if p["source"] == "estimated":
                a = p["anchor"]
                if (
                    not frames[a]["pitch"]
                    or frames[a]["pitch"]["source"] == "estimated"
                    or abs(a - i)
                    > round((6 if p.get("assumption") else 4) * clip["fps"])
                ):
                    raise ValueError("Invalid reference frame")
                count["estimated"] += 1
        total.update(count)
        print(
            clip["id"],
            count["mapped"],
            count["eligible"],
            count["estimated"],
            f"{count['mapped'] / count['eligible']:.2%}",
        )
        for seconds, rows in errors.items():
            n, values = check(frames, camera["steps"], clip, seconds)
            trials[seconds] += n
            rows.extend(values)
    print(total)
    for seconds, rows in errors.items():
        print(
            seconds,
            "seconds",
            len(rows),
            "of",
            trials[seconds],
            "paired windows, median disagreement (m) static / motion",
            [round(float(median(v)), 3) for v in zip(*rows)],
        )


if __name__ == "__main__":
    main()
