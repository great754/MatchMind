"""Verify local T1 exports independently of the serving process."""

from collections import Counter
import json
from math import dist

import cv2

from scripts.prepare_t1_library import LIBRARY, BALL_HASH, MODEL_SHA256, atomic, clips
from scripts.publish_t1_library import check_movie


def verify(name, clip):
    root = LIBRARY / name
    result = json.loads((root / "tracks.json").read_text())
    ready = json.loads((root / "ready.json").read_text())
    frames, summary = result["frames"], result["summary"]
    if not (
        result["source_sha256"] == ready["source_sha256"] == clip["sha256"]
        and result["ball_sha256"] == BALL_HASH
        and result["person_sha256"] == MODEL_SHA256
        and summary == ready["summary"]
        and len(frames) == summary["frames"] == clip["frames"]
    ):
        raise ValueError("Incorrect provenance or frame count")
    for asset in ("video.mp4", "tracking.mp4"):
        check_movie(root / asset, clip)
        video = cv2.VideoCapture(str(root / asset))
        try:
            n = 0
            while video.grab():
                n += 1
            if n != len(frames):
                raise ValueError(f"{name} {asset} decoded {n} frames")
        finally:
            video.release()
    last = None
    streak = 0
    counts = Counter()
    for i, f in enumerate(frames):
        if (
            f["frame"] != i
            or len({p["id"] for p in f["players"]}) != len(f["players"])
            or (not f["eligible"] and (f["players"] or f["ball"] or f["candidates"]))
        ):
            raise ValueError(f"{name} invalid frame {i}")
        ball = f["ball"]
        if ball and (
            ball not in f["candidates"] or ball["score"] < result["threshold"]
        ):
            raise ValueError(f"{name} unsupported observation {i}")
        estimate = f.get("ball_estimate")
        if estimate is not None:
            anchor = estimate["anchor"]
            x, y = estimate["center"]
            if (
                ball
                or not f["eligible"]
                or not 0 <= anchor < i
                or not frames[anchor]["ball"]
                or not 0 <= x < clip["width"]
                or not 0 <= y < clip["height"]
                or f["owner"] is not None
                or not any(
                    p["id"] == estimate["player_id"] and p["team"] != "Referee"
                    for p in f["players"]
                )
                or any(
                    r["ball"] or not r["eligible"] for r in frames[anchor + 1 : i + 1]
                )
            ):
                raise ValueError(f"{name} invalid ball estimate at {i}")
            counts["estimated"] += 1
        counts.update(
            frames=1,
            gameplay=int(f["eligible"]),
            observed=int(bool(ball)),
            boxes=len(f["players"]),
            possession_frames=int(f["owner"] is not None),
        )
        choices = sorted(
            (dist(ball["center"], p["foot"]), p["id"])
            for p in f["players"]
            if ball and p["team"] != "Referee"
        )
        ident = None
        if (
            choices
            and choices[0][0] <= 45
            and (len(choices) == 1 or choices[0][0] < choices[1][0])
        ):
            ident = choices[0][1]
        streak = 0 if ident is None else (streak + 1 if ident == last else 1)
        last = ident
        if f["owner"] != (ident if streak >= 40 else None) or f["streak"] != streak:
            raise ValueError(f"{name} inconsistent proximity at {i}")
    if counts["estimated"] != summary.get("estimated", 0) or any(
        summary[k] != v for k, v in counts.items()
    ):
        raise ValueError(f"{name} summary mismatch")
    counts.update(
        kalman_observed=summary["kalman_observed"],
        tracks=summary["tracks"],
        spells=len(summary["spells"]),
    )
    return counts


def main():
    results = {}
    totals = Counter()
    for name, group, clip in clips():
        result = verify(name, clip)
        print(name, dict(result), flush=True)
        results[name] = {"group": group, **result}
        totals.update(result)
    atomic(LIBRARY / "verified.json", dict(totals=totals, clips=results))
    print("All clips verified", dict(totals))


if __name__ == "__main__":
    main()
