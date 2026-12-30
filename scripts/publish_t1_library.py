"""Build read-only, frame-aligned browser results from the local T1 batch."""

import argparse
import json
import time
import traceback
from collections import Counter
from itertools import groupby
from math import dist, hypot
from pathlib import Path

import cv2

from scripts.prepare_t1 import BALL_HASH, digest
from scripts.prepare_t1_library import LIBRARY, ROOT, atomic, clips
from scripts.run_t1 import analyze, export
from scripts.train_cv_m32_expanded import load_rows, split_rows
from src.vision.t1_camera import refine_camera
from src.vision.t1_identity import restore_sources, stabilize
from src.vision.t1_possession import apply_possession
from src.vision.t1_teams import apply_teams, collect
from src.vision.t1_temporal import recover_ball, search_crops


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
            DevelopmentLabel,
            DevelopmentReviewStore,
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
            frame["reference"] = {"box": row["bbox"], "matched": matched}
        summary["references"] = {
            "split": split,
            "eligible": checked,
            "visible": visible,
            "correct": hits,
            "observed": observed,
        }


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


def reverse_meta(clip, frames, preview):
    return {
        "source": clip["sha256"],
        "weights": BALL_HASH,
        "preview": digest(preview),
        "mode": "mirror_reverse_960_v1",
        "missing": [x["frame"] for x in frames if x["eligible"] and not x["ball"]],
        "boundaries": [
            i for i, x in enumerate(frames) if x.get("cut") or not x["eligible"]
        ],
    }


def wide_frames(frames, fps):
    """Long gaps in the primary track, with three frames from one shot."""
    missing = []
    segment = []
    for i, row in enumerate(frames):
        if row.get("cut") or not row["eligible"] or row["ball"]:
            if len(segment) >= round(0.45 * fps):
                missing.extend(segment)
            segment = []
        if row["eligible"] and not row["ball"]:
            segment.append(i)
    if len(segment) >= round(0.45 * fps):
        missing.extend(segment)
    return [
        i
        for i in missing
        if i >= 2
        and not frames[i].get("cut")
        and not frames[i - 1].get("cut")
        and frames[i - 1]["eligible"]
        and frames[i - 2]["eligible"]
    ]


def load_context(result, clip, root):
    frames = result["frames"]
    meta = reverse_meta(clip, frames, root / "video.mp4")
    boundaries = set(meta["boundaries"])
    for mode in ("reverse", "local", "wide"):
        for f in frames:
            f.pop(mode, None)
        path = root / f"ball-{mode}.json"
        if not path.exists():
            continue
        cache = json.loads(path.read_text())
        expected = meta
        if mode == "wide":
            expected = dict(meta, mode="wide_1920_v1")
            valid = {str(i) for i in wide_frames(frames, clip["fps"])}
        elif mode == "local":
            crops = search_crops(frames, clip)
            expected = dict(meta, mode="local_960_v1", crops=crops)
            valid = set(crops)
        else:
            valid = {
                str(i)
                for i in meta["missing"]
                if i + 2 < len(frames)
                and i + 1 not in boundaries
                and i + 2 not in boundaries
            }
        if (
            cache["meta"] != expected
            or set(cache["candidates"]) != valid
            or result["ball_sha256"] != BALL_HASH
            or result["source_sha256"] != clip["sha256"]
        ):
            raise ValueError(f"Incompatible {mode} candidate cache")
        for key, hits in cache["candidates"].items():
            frames[int(key)][mode] = hits


def refresh_ball(result, clip, root):
    path = root / "ball-rescan.json"
    frames = result["frames"]
    if path.exists():
        cache = json.loads(path.read_text())
        missed = [f["frame"] for f in frames if f["eligible"] and not f["ball"]]
        if (
            cache["meta"]
            != {
                "source": clip["sha256"],
                "weights": BALL_HASH,
                "preview": digest(root / "video.mp4"),
                "size": [1280, 720],
                "missing": missed,
            }
            or result["ball_sha256"] != BALL_HASH
            or set(cache["candidates"]) != {str(i) for i in missed}
        ):
            raise ValueError("Incompatible second-scale candidate cache")
        for f in frames:
            f.pop("rescan", None)
        for i in missed:
            frames[i]["rescan"] = cache["candidates"][str(i)]
    recover_ball(result, clip, root / "video.mp4")


def refresh_tracking(result, clip, preview, *, teams, rescan):
    restore_sources(result)
    if teams:
        apply_teams(result, collect(preview, result["frames"], clip))
    lines = preview.with_name("pitch-lines.json")
    camera = preview.with_name("pitch-camera-v5.json")
    frames = result["frames"]
    if camera.exists() and any(f.get("pitch") for f in frames):
        cache = json.loads(camera.read_text())
        if cache["sha256"] != clip["sha256"] or len(cache["steps"]) != len(frames):
            raise ValueError("Mismatched camera motion")
        marks = json.loads(lines.read_text()) if lines.exists() else None
        if marks and marks["sha256"] != clip["sha256"]:
            raise ValueError("Mismatched pitch markings")
        refine_camera(
            frames,
            cache["steps"],
            clip["width"],
            clip["height"],
            clip["fps"],
            set(result.get("pitch_cuts", [])),
            marks["frames"] if marks else None,
        )
    stabilize(result, clip, preview)
    # Evaluate carrier and sideline evidence against the final IDs and map.
    load_context(result, clip, preview.parent)
    if rescan:
        refresh_ball(result, clip, preview.parent)
    else:
        recover_ball(result, clip, preview)
    apply_possession(result, clip, preview=preview)


def carrier_search(result, clip, preview):
    from src.vision.t1_carrier import CarrierVideo, recover_carrier

    rows = result["frames"]
    with CarrierVideo(preview, clip) as reader:
        stats = recover_carrier(rows, clip, reader)
    result["summary"].update(
        carrier_search=dict(stats), estimated=sum("ball_estimate" in f for f in rows)
    )


def reconnect(result, clip, preview):
    from src.vision.t1_retention import CHECKPOINT, KitEncoder, retain_short

    if not result["summary"].get("edge_retention"):
        if not CHECKPOINT.exists():
            print("Soccer-ReID checkpoint absent, using within-shot tracks")
        elif retain_short(result, clip, preview, KitEncoder()):
            apply_possession(result, clip, preview=preview)
    carrier_search(result, clip, preview)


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
    refresh_tracking(result, clip, preview, teams=True, rescan=True)
    reconnect(result, clip, preview)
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
        {"source_sha256": clip["sha256"], "summary": result["summary"]},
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
        "--refresh-ball",
        action="store_true",
        help="Reassociate verified detector caches without changing the players or camera fits",
    )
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
    parser.add_argument(
        "--refresh-teams",
        action="store_true",
        help="Relearn kits from each preview and apply SoccerTrack possession to the mapped tracks",
    )
    parser.add_argument(
        "--refresh-stats",
        action="store_true",
        help="Stabilize player IDs and recompute possession and passes from cached tracks",
    )
    parser.add_argument(
        "--refresh-possession",
        action="store_true",
        help="Recompute player links, carrier, transfers, visual shots and overlays from cached detections and video",
    )
    args = parser.parse_args()
    if args.refresh_ball and (
        args.refresh_checks
        or args.refresh_possession
        or args.refresh_teams
        or args.refresh_stats
        or args.refresh_occlusions
        or args.watch
    ):
        parser.error("Refresh the ball separately")
    if args.refresh_possession and (
        args.refresh_checks
        or args.watch
        or args.refresh_teams
        or args.refresh_stats
        or args.refresh_occlusions
    ):
        parser.error("Run possession-only refresh separately")
    if args.refresh_stats and (args.refresh_checks or args.watch):
        parser.error("Refresh stats separately from review labels or detection")
    if args.refresh_teams and (args.refresh_checks or args.watch):
        parser.error("Refresh teams separately from review labels or detection")
    refresh = (
        args.refresh_ball
        or args.refresh_possession
        or args.refresh_teams
        or args.refresh_occlusions
        or args.refresh_stats
    )
    if args.refresh_checks and args.without_references:
        parser.error("Refreshing human checks requires local labels")
    if args.refresh_occlusions and (args.refresh_checks or args.watch):
        parser.error("Refresh occlusions separately from review labels or detection")
    refs, provenance = ({}, {}) if args.without_references or refresh else references()
    failed = []
    pending = clips()
    while pending:
        remaining = []
        for name, group, clip in pending:
            root = LIBRARY / name
            split = provenance.get(name, "M32 training")
            if (root / "ready.json").is_file():
                if args.refresh_checks or refresh:
                    result = json.loads((root / "tracks.json").read_text())
                    if result["source_sha256"] != clip["sha256"]:
                        raise ValueError("T1 source changed")
                    if refresh:
                        preview = root / "video.mp4"
                        check_movie(preview, clip)
                        if len(result["frames"]) != clip["frames"] or any(
                            f["frame"] != i for i, f in enumerate(result["frames"])
                        ):
                            raise ValueError("Invalid T1 frame sequence")
                        if args.refresh_ball:
                            load_context(result, clip, root)
                            refresh_ball(result, clip, root)
                            apply_possession(result, clip, preview=preview)
                        elif args.refresh_possession:
                            stabilize(result, clip, preview)
                            apply_possession(result, clip, preview=preview)
                        else:
                            refresh_tracking(
                                result,
                                clip,
                                preview,
                                teams=args.refresh_teams
                                or "kits" not in result["summary"],
                                rescan=args.refresh_occlusions,
                            )
                        reconnect(result, clip, preview)
                        export(preview, result, root, clip)
                        check_movie(root / "tracking.mp4", clip)
                        print(
                            name,
                            result["summary"]["labels"],
                            result["summary"]["possession_frames"],
                            "controlled frames",
                            flush=True,
                        )
                    else:
                        diagnostics(result, refs.get(name, []), split, clip)
                    atomic(root / "tracks.json", result)
                    atomic(
                        root / "ready.json",
                        {"source_sha256": clip["sha256"], "summary": result["summary"]},
                    )
                continue
            if args.refresh_checks or refresh:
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
