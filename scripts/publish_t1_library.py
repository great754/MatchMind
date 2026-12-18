"""Build read-only, frame-aligned browser results from the local T1 batch."""

import argparse
from collections import Counter
from itertools import groupby
import json
from math import dist, hypot
import time
import traceback
from pathlib import Path

import cv2

from scripts.prepare_t1_library import LIBRARY, ROOT, atomic, clips
from scripts.run_t1 import analyze, export
from src.vision.t1_occlusion import infer
from scripts.train_cv_m32_expanded import load_rows, split_rows


def references():
    training, validation, _ = split_rows(load_rows())
    refs = {
        name: [row for row in rows if row["recording_id"] == name]
        for rows in (training, validation)
        for name in {r["recording_id"] for r in rows}
    }
    provenance = {r["recording_id"]: "M32 validation" for r in validation}
    # Read the frozen human review only after inference. Never supply these
    # observations to association or any M32 training input.
    root = Path("outputs/m23/giroud_v1/review_evaluation_v1/snapshot")
    if (root / "labels.json").exists():
        from src.vision.football22.review import (
            DevelopmentReviewStore,
            DevelopmentLabel,
        )

        store = DevelopmentReviewStore(
            root / "tasks.json", root, approved_sources={"giroud"}
        )
        source = store.dataset["sources"]["giroud"]
        refs["giroud"] = []
        for r in store.labels():
            valid = store.validate(
                "giroud",
                DevelopmentLabel.model_validate(
                    {k: v for k, v in r.items() if k in DevelopmentLabel.model_fields}
                ),
            )
            if valid["state"] == "uncertain":
                continue
            refs["giroud"].append({**source, **valid})
        provenance["giroud"] = "M23 protected development"
    return refs, provenance


def diagnostics(result, refs, split, clip):
    frames = result["frames"]
    summary = result["summary"]
    summary["boxes"] = sum(len(f["players"]) for f in frames)
    summary["short_tracks"] = sum(
        v <= 3 for v in Counter(p["id"] for f in frames for p in f["players"]).values()
    )
    summary["gaps"] = []
    summary["spells"] = []
    for missing, group in groupby(
        frames, key=lambda f: f["eligible"] and not f["ball"]
    ):
        if missing:
            segment = list(group)
            summary["gaps"].append([segment[0]["frame"], segment[-1]["frame"]])
    for owner, group in groupby(frames, key=lambda f: f["owner"]):
        if owner is not None:
            segment = list(group)
            summary["spells"].append([segment[0]["frame"], segment[-1]["frame"], owner])
    for f in frames:
        f.pop("reference", None)
    summary.pop("references", None)
    if refs:
        hits = visible = checked = observed = 0
        for row in refs:
            i = row["frame"]
            if (
                not 0 <= i < len(frames)
                or any(clip[k] != row[k] for k in ("width", "height"))
                or row.get("video_sha256", clip["sha256"]) != clip["sha256"]
                or "reference" in frames[i]
                or row["state"] not in ("visible", "not_visible")
                or bool(row["bbox"]) != (row["state"] == "visible")
            ):
                raise ValueError("Invalid T1 reference provenance or frame")
            frame = frames[i]
            if not frame["eligible"]:
                continue
            checked += 1
            ball = frame["ball"]
            observed += int(bool(ball))
            matched = False
            if row["bbox"]:
                visible += 1
                x, y, w, h = row["bbox"]
                matched = bool(
                    ball
                    and dist((x + w / 2, y + h / 2), ball["center"])
                    <= 0.01 * hypot(clip["width"], clip["height"])
                )
                hits += int(matched)
            frame["reference"] = dict(box=row["bbox"], matched=matched)
        summary["references"] = dict(
            split=split,
            eligible=checked,
            visible=visible,
            correct=hits,
            observed=observed,
        )


def check_movie(path, clip):
    video = cv2.VideoCapture(str(path))
    try:
        if (
            abs(video.get(cv2.CAP_PROP_FPS) - clip["fps"]) > 0.001
            or video.get(cv2.CAP_PROP_FRAME_WIDTH) != clip["width"]
            or video.get(cv2.CAP_PROP_FRAME_HEIGHT) != clip["height"]
            or video.get(cv2.CAP_PROP_FRAME_COUNT) != clip["frames"]
        ):
            raise ValueError(f"Incorrect video clock or dimensions {path}")
    finally:
        video.release()


def publish(name, clip, refs, split):
    root = LIBRARY / name
    raw = (ROOT if name == "test_match" else root) / "detections.json"
    preview = root / "video.mp4"
    if not raw.exists() or not preview.exists():
        return False
    check_movie(preview, clip)
    data = json.loads(raw.read_text())
    result = analyze(data, "test_match" if name == "test_match" else "colors", clip)
    diagnostics(result, refs, split, clip)
    for f, row in zip(result["frames"], data["frames"], strict=True):
        f["candidates"] = row["candidates"]
    thumb = next((r["frame"] for r in result["frames"] if r["ball"]), 0)
    video = cv2.VideoCapture(str(preview))
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, thumb)
        ok, image = video.read()
        if not ok or not cv2.imwrite(
            str(root / "poster.jpg"),
            cv2.resize(image, (240, round(240 * clip["height"] / clip["width"]))),
        ):
            raise ValueError("Failed to make clip thumbnail")
    finally:
        video.release()
    export(preview, result, root, clip)
    check_movie(root / "tracking.mp4", clip)
    atomic(root / "tracks.json", result)
    atomic(
        root / "ready.json",
        dict(source_sha256=clip["sha256"], summary=result["summary"]),
    )
    print(
        "Published",
        name,
        result["summary"]["observed"],
        "/",
        result["summary"]["gameplay"],
        flush=True,
    )
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-occlusions",
        action="store_true",
        help="Recompute ball estimates and render existing clips without replacing pitch mappings or references",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Wait for detection workers to finish each clip",
    )
    parser.add_argument(
        "--refresh-checks",
        action="store_true",
        help="Recompute sparse checks without touching videos or predictions",
    )
    parser.add_argument(
        "--without-references",
        action="store_true",
        help="Prepare playback without local annotation files",
    )
    args = parser.parse_args()
    if args.refresh_checks and args.without_references:
        parser.error("Refreshing human checks requires local labels")
    if args.refresh_occlusions and (args.refresh_checks or args.watch):
        parser.error("Refresh occlusions separately from review labels or detection")
    refs, provenance = (
        ({}, {}) if args.without_references or args.refresh_occlusions else references()
    )
    failed = []
    pending = clips()
    while pending:
        remaining = []
        for name, group, clip in pending:
            root = LIBRARY / name
            split = provenance.get(name, "M32 training")
            if (root / "ready.json").is_file():
                if args.refresh_checks or args.refresh_occlusions:
                    result = json.loads((root / "tracks.json").read_text())
                    if result["source_sha256"] != clip["sha256"]:
                        raise ValueError("T1 source changed")
                    if args.refresh_occlusions:
                        preview = root / "video.mp4"
                        check_movie(preview, clip)
                        if len(result["frames"]) != clip["frames"] or any(
                            f["frame"] != i for i, f in enumerate(result["frames"])
                        ):
                            raise ValueError("Invalid T1 frame sequence")
                        infer(result, clip)
                        export(preview, result, root, clip)
                        check_movie(root / "tracking.mp4", clip)
                        print(
                            name,
                            result["summary"]["estimated"],
                            "estimated frames",
                            flush=True,
                        )
                    else:
                        diagnostics(result, refs.get(name, []), split, clip)
                    atomic(root / "tracks.json", result)
                    atomic(
                        root / "ready.json",
                        dict(source_sha256=clip["sha256"], summary=result["summary"]),
                    )
                continue
            if args.refresh_checks or args.refresh_occlusions:
                continue
            try:
                if not publish(name, clip, refs.get(name, []), split):
                    progress = root / "progress.json"
                    if (
                        progress.exists()
                        and json.loads(progress.read_text())["state"] == "error"
                    ):
                        failed.append(name)
                    else:
                        remaining.append((name, group, clip))
            except (OSError, ValueError, KeyError, RuntimeError, cv2.error):
                traceback.print_exc()
                failed.append(name)
                atomic(root / "progress.json", {"state": "error"})
        if not args.watch or not remaining:
            break
        pending = remaining
        time.sleep(5)
    if failed:
        raise RuntimeError(f"Failed clips: {failed}")
    if remaining and not args.refresh_checks:
        print("Waiting for inputs:", [item[0] for item in remaining])


if __name__ == "__main__":
    main()
