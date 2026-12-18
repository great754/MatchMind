"""Associate, score output coverage and export a local T1 review video."""

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from scripts.prepare_t1 import (
    BALL_HASH,
    CLIP,
    MODEL_SHA256,
    ROOT,
    json_value,
    source_file,
)
from src.vision.t1 import Players, Possession, associate
from src.vision.t1_occlusion import infer
from src.vision.temporal26.tracking import BallTrack


def baseline(rows):
    tracker = BallTrack()
    count = 0
    for i, row in enumerate(rows):
        if not row["eligible"]:
            tracker = BallTrack()
            continue
        options = [
            dict(c, confidence=c["score"])
            for c in row["candidates"]
            if c["score"] >= 0.15
        ]
        count += tracker.step(i, options).state == "OBSERVED"
    return count


def analyze(data, preset, clip=CLIP):
    rows = data["frames"]
    if (
        data["source"] != clip
        or data["ball_sha256"] != BALL_HASH
        or data["person_sha256"] != MODEL_SHA256
        or [r["frame"] for r in rows] != list(range(clip["frames"]))
    ):
        raise ValueError("Incompatible T1 inputs")
    eligible = sum(r["eligible"] for r in rows)
    players = Players(preset)
    possession = Possession()
    selected = associate(rows)
    frames, summary = [], Counter()
    for i, (r, hit) in enumerate(zip(rows, selected, strict=True)):
        people = players.step(r, i / clip["fps"], (clip["width"], clip["height"]))
        owner = possession.step(people, hit["center"] if hit else None)
        summary.update(p["team"] for p in people)
        frames.append(
            dict(
                frame=i,
                eligible=r["eligible"],
                grass=r["grass"],
                pan=r["pan"],
                players=people,
                ball=hit,
                nearest=possession.nearest,
                streak=possession.streak,
                owner=owner,
            )
        )
    observed = sum(bool(c) for c in selected)
    stats = dict(
        preset=preset,
        frames=len(rows),
        fps=clip["fps"],
        gameplay=eligible,
        grass_min=min(r["grass"] for r in rows),
        filtered_frames=[f["frame"] for f in frames if not f["eligible"]],
        kalman_observed=baseline(rows),
        observed=observed,
        coverage=observed / eligible if eligible else None,
        thresholds={
            str(t): dict(
                raw=sum(any(c["score"] >= t for c in r["candidates"]) for r in rows),
                linked=sum(map(bool, associate(rows, t))),
            )
            for t in (0.10, 0.15, 0.25)
        },
        labels=summary,
        tracks=len({p["id"] for f in frames for p in f["players"]}),
        possession_frames=sum(f["owner"] is not None for f in frames),
        longest_streak=max(f["streak"] for f in frames),
    )
    result = json_value(
        dict(
            summary=stats,
            frames=frames,
            source_sha256=clip["sha256"],
            ball_sha256=BALL_HASH,
            person_sha256=MODEL_SHA256,
            threshold=0.15,
        )
    )
    infer(result, clip)
    return result


COLORS = {
    "Red": (75, 65, 255),
    "Yellow": (55, 240, 255),
    "Referee": (241, 201, 150),
    "Cyan": (255, 242, 70),
    "Real Madrid": (255, 255, 255),
    "Barcelona": (251, 128, 90),
    "Unknown": (178, 178, 178),
    "Blue": (255, 156, 77),
    "Purple": (244, 117, 201),
    "White": (255, 255, 255),
    "Dark": (220, 171, 146),
    "Grey": (197, 201, 203),
    "Orange": (56, 151, 255),
}


def paint(image, frame, trail):
    for player in frame["players"]:
        x, y, w, h = map(round, player["box"])
        color = COLORS[player["team"]]
        owner = player["id"] == frame["owner"]
        cv2.rectangle(
            image, (x, y), (x + w, y + h), color, 4 if owner else 2, cv2.LINE_AA
        )
        tag = ("REF " if player["team"] == "Referee" else "") + str(player["id"])
        cv2.rectangle(image, (x, max(0, y - 22)), (x + 12 * len(tag) + 6, y), color, -1)
        cv2.putText(
            image,
            tag,
            (x + 2, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (12, 12, 12),
            2,
            cv2.LINE_AA,
        )
        if owner:
            cv2.drawMarker(
                image,
                (x + w // 2, y - 37),
                (50, 255, 155),
                cv2.MARKER_TRIANGLE_DOWN,
                21,
                4,
            )
    ball = frame["ball"]
    if not ball:
        trail.clear()
    else:
        # Draw only consecutive selected observations, compensating for camera pan.
        trail[:] = [pt + frame["pan"] for pt in trail[-23:]]
        point = np.array(ball["center"])
        if trail and math.dist(trail[-1], point) > 64:
            trail.clear()
        trail.append(point)
        cv2.polylines(
            image,
            [np.rint(trail).astype(np.int32)],
            False,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        radius = round(max(ball["bbox"][2:]) / 2) + 6
        for color, weight in [((30, 35, 25), 5), ((40, 255, 148), 3)]:
            cv2.circle(
                image,
                tuple(np.rint(point).astype(int)),
                radius,
                color,
                weight,
                cv2.LINE_AA,
            )
    state = "EXCLUDED" if not frame["eligible"] else ("OBSERVED" if ball else "LOST")
    estimate = frame.get("ball_estimate")
    if estimate and not ball:
        state = "INFERRED"
        point = tuple(map(round, estimate["center"]))
        radius = round(estimate["radius_px"])
        for angle in range(0, 360, 45):
            cv2.ellipse(
                image,
                point,
                (radius, radius),
                0,
                angle,
                angle + 27,
                (255, 214, 70),
                2,
                cv2.LINE_AA,
            )
        cv2.circle(image, point, 3, (255, 214, 70), -1, cv2.LINE_AA)
    owner = (
        f"Possession #{frame['owner']}"
        if frame["owner"]
        else f"Proximity {frame['streak']}/40"
    )
    if estimate and not ball:
        owner = f"Near #{estimate['player_id']}"
    title = f"T1    Frame {frame['frame']:03d}    {state}    {owner}"
    scale = min(1.0, image.shape[1] / 1080)
    cv2.rectangle(
        image, (10, 10), (int(682 * scale), int(50 * scale) + 10), (20, 26, 32), -1
    )
    cv2.putText(
        image,
        title,
        (18, int(34 * scale) + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.74 * scale,
        (255, 255, 255),
        max(1, round(2 * scale)),
        cv2.LINE_AA,
    )


def export(path, result, output, clip=CLIP):
    capture = cv2.VideoCapture(str(path))
    rate = str(Fraction(clip["fps"]).limit_denominator(10000))
    target = output / "tracking.partial.mp4"
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{clip['width']}x{clip['height']}",
        "-r",
        rate,
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    trail = []
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for frame in result["frames"]:
                ok, image = capture.read()
                if not ok:
                    raise ValueError("Video truncated")
                paint(image, frame, trail)
                process.stdin.write(image.tobytes())
            process.stdin.close()
            if process.wait():
                raise RuntimeError("T1 encoding failed")
    finally:
        capture.release()
    target.replace(output / "tracking.mp4")


def run(preset):
    data = json.loads((ROOT / "detections.json").read_text())
    result = analyze(data, preset)
    output = ROOT if preset == "test_match" else ROOT / preset
    output.mkdir(exist_ok=True)
    print(json.dumps(result["summary"], indent=2), flush=True)
    (output / "tracks.json").write_text(json.dumps(result, allow_nan=False))
    with TemporaryDirectory() as temp:
        export(source_file(temp), result, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset", choices=["test_match", "clasico"], default="test_match"
    )
    run(parser.parse_args().preset)
