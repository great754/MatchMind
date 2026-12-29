"""Generate per-frame pitch homographies for Computer Vision, offline."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.vision.world.pose import PoseFitter
from src.vision.world.semantic_pitch import SemanticPitch

ROOT = Path("outputs/t1/library")
WEIGHTS = Path.home() / "Library/Caches/TactiqAI/models/tvcalib-train59.pt"
CHECKSUM = "ec551dc181692e1758c953e9bffde718664cebd19f39b674918f7a4588ca9066"


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
    temp.replace(path)


def sample(clips, device):
    detector = None
    for clip in clips:
        folder = ROOT / clip["id"]
        cache = folder / "pitch-lines.json"
        if cache.exists() and json.loads(cache.read_text())["sha256"] == clip["sha256"]:
            continue
        if detector is None:
            detector = SemanticPitch(WEIGHTS, CHECKSUM, device)
        frames = {}
        video = cv2.VideoCapture(str(folder / "video.mp4"))
        try:
            for i in range(clip["frames"]):
                if not video.grab():
                    raise ValueError("Incomplete source")
                if i % 12 and i != clip["frames"] - 1:
                    continue
                ok, image = video.retrieve()
                if not ok or image.shape[:2] != (clip["height"], clip["width"]):
                    raise ValueError("Source geometry changed")
                groups = PoseFitter.groups(*detector.masks(image))
                frames[i] = {
                    name: p[np.linspace(0, len(p) - 1, min(160, len(p)), dtype=int)]
                    .round(6)
                    .tolist()
                    for name, p in groups.items()
                }
        finally:
            video.release()
        write(cache, {"sha256": clip["sha256"], "frames": frames})
        print(
            clip["id"],
            len(frames),
            sum(map(PoseFitter.sufficient, frames.values())),
            flush=True,
        )


def original(clip, cuts):
    from hashlib import file_digest

    name = clip["id"]
    folder = (
        Path("outputs/m23/giroud_v1/camera_m8")
        if name == "giroud"
        else Path("outputs/world_model") / (name + "_m8_release")
    )
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["video_sha256"] != clip["sha256"] or any(
        manifest[k] != clip[k] for k in ("width", "height", "frames", "fps")
    ):
        raise ValueError("M8 camera and T1 clip do not match")
    with (folder / "frames.jsonl").open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != manifest["frames_sha256"]:
            raise ValueError("M8 camera hash mismatch")
        file.seek(0)
        epoch = None
        for i, line in enumerate(file):
            row = json.loads(line)
            if row["frame"] != i:
                raise ValueError("M8 frame sequence changed")
            cam = row["camera"]
            if cam["continuity"] == "cut" or (
                epoch is not None and cam["epoch"] != epoch
            ):
                cuts.add(i)
            epoch = cam["epoch"]
            if not cam["calibration_valid"]:
                yield None
            else:
                yield (
                    np.asarray(cam["calibration"]["image_to_pitch"]).reshape(3, 3),
                    "M8 " + cam["calibration_source_kind"],
                )


def estimate(clip, frames):
    from src.vision.t1_pitch import fit, link, measure

    folder = ROOT / clip["id"]
    data = json.loads((folder / "pitch-lines.json").read_text())
    if data["sha256"] != clip["sha256"]:
        raise ValueError("Wrong pitch marking cache")
    anchors = {}
    for key, groups in data["frames"].items():
        h = fit(groups)
        if h is not None:
            anchors[int(key)] = h
    flow = folder / "pitch-flow.json"
    if not flow.exists():
        video = cv2.VideoCapture(str(folder / "video.mp4"))
        try:
            steps = measure(video, frames)
        finally:
            video.release()
        write(
            flow,
            {
                "sha256": clip["sha256"],
                "steps": [None if s is None else s.tolist() for s in steps],
            },
        )
    cache = json.loads(flow.read_text())
    if cache["sha256"] != clip["sha256"] or len(cache["steps"]) != len(frames):
        raise ValueError("Wrong pitch motion cache")
    return link(
        anchors, cache["steps"], clip["width"], clip["height"], clip["fps"]
    ), data["frames"]


def publish(clip, recompute_motion=False):
    from src.vision.t1_camera import measure_steps, recover
    from src.vision.t1_pitch import mapping

    path = ROOT / clip["id"] / "tracks.json"
    result = json.loads(path.read_text())
    frames = result["frames"]
    if (
        result["source_sha256"] != clip["sha256"]
        or len(frames) != clip["frames"]
        or result["summary"]["fps"] != clip["fps"]
        or any(f["frame"] != i for i, f in enumerate(frames))
    ):
        raise ValueError("Wrong T1 recording or timeline")
    cuts = set()
    if clip["group"] == "Originals":
        solutions, markings = original(clip, cuts), None
    else:
        solutions, markings = estimate(clip, frames)
    result["pitch_cuts"] = sorted(cuts)
    for frame, solution in zip(frames, solutions, strict=True):
        frame.pop("pitch_prior", None)
        frame["pitch"] = (
            mapping(solution, clip["width"], clip["height"])
            if frame["eligible"]
            else None
        )
    baseline = sum(bool(f["pitch"]) for f in frames)
    cache_path = path.with_name("pitch-camera-v5.json")
    if recompute_motion or not cache_path.exists():
        steps = measure_steps(path.with_name("video.mp4"), clip, frames)
        write(cache_path, {"sha256": clip["sha256"], "steps": steps})
    cache = json.loads(cache_path.read_text())
    if cache["sha256"] != clip["sha256"]:
        raise ValueError("Camera motion belongs to a different clip")
    recover(
        frames,
        cache["steps"],
        clip["width"],
        clip["height"],
        clip["fps"],
        cuts,
        markings,
    )
    if "kits" in result["summary"]:
        from scripts.publish_t1_library import check_movie, refresh_tracking
        from scripts.run_t1 import export

        refresh_tracking(
            result, clip, path.with_name("video.mp4"), teams=False, rescan=False
        )
    count = sum(bool(f["pitch"]) for f in frames)
    estimated = sum(
        f["pitch"] is not None and f["pitch"]["source"] == "estimated" for f in frames
    )
    print(
        clip["id"],
        "mapped",
        count,
        "of",
        result["summary"]["gameplay"],
        "baseline",
        baseline,
        "estimated",
        estimated,
        flush=True,
    )
    if "kits" in result["summary"]:
        export(path.with_name("video.mp4"), result, path.parent, clip)
        check_movie(path.with_name("tracking.mp4"), clip)
        write(
            path.with_name("ready.json"),
            {"source_sha256": clip["sha256"], "summary": result["summary"]},
        )
    write(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--clip", help="Process a single library ID")
    parser.add_argument(
        "--recompute-motion",
        action="store_true",
        help="Re-measure camera motion from the local previews",
    )
    args = parser.parse_args()
    cv2.setNumThreads(3)
    clips = json.loads((ROOT / "index.json").read_text())
    clips = [c for c in clips if c["group"] != "Full match"]
    if args.clip:
        clips = [c for c in clips if c["id"] == args.clip]
        if not clips:
            parser.error("Unknown clip")
    sample([c for c in clips if c["group"] != "Originals"], args.device)
    for clip in clips:
        publish(clip, args.recompute_motion)
