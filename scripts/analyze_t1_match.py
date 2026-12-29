"""Resume long-match T1 analysis from saved detections in bounded sections."""

import argparse
import fcntl
import json
import mmap
import shutil
import subprocess
from collections import Counter
from functools import cache

import cv2
import torch

from scripts import prepare_t1_pitch as pitch
from scripts.prepare_t1 import BALL_HASH, MODEL_SHA256, digest
from scripts.prepare_t1_library import LIBRARY, atomic
from scripts.publish_t1_library import check_movie, diagnostics, refresh_tracking
from scripts.rescan_t1_ball import CHECKPOINT, build_model, rescan, reverse_scan
from scripts.run_t1 import analyze, export

NAME = "tottenham_arsenal_long"
ROOT = LIBRARY / NAME


def sections(clip, filtered):
    # Prefer broadcast breaks to splitting live passes. Limit peak memory.
    fps = round(clip["fps"])
    start = 0
    while start < clip["frames"]:
        end = min(start + 30 * fps, clip["frames"])
        if end < clip["frames"]:
            end = next(
                (
                    i
                    for i in range(end, start + 20 * fps, -1)
                    if i in filtered and i - 1 in filtered
                ),
                end,
            )
        yield start, end
        start = end


@cache
def detector(device):
    if digest(CHECKPOINT) != BALL_HASH:
        raise ValueError("Invalid M32 checkpoint")
    model = build_model()
    model.load_state_dict(
        torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model"]
    )
    return model.eval().to(device)


def process(parent, start, end, raw, device, enhance=False):
    name = f"{NAME}_{start:06d}" + ("_hd" if enhance else "")
    folder = LIBRARY / name
    folder.mkdir(exist_ok=True)
    video = folder / "video.mp4"
    fps = parent["fps"]
    if enhance and not video.exists():
        video.hardlink_to(LIBRARY / name.removesuffix("_hd") / "video.mp4")
    if not video.exists():
        tmp = folder / "partial.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-ss",
                str(start / fps),
                "-i",
                str(ROOT / "video.mp4"),
                "-frames:v",
                str(end - start),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(video)
    clip = {
        "id": name,
        "group": "Match section",
        "frames": end - start,
        "fps": fps,
        "width": parent["width"],
        "height": parent["height"],
        "sha256": digest(video),
        "offset": start,
        "parent_sha256": parent["sha256"],
    }
    check_movie(video, clip)
    path = folder / "tracks.json"
    if not path.exists() or (folder / "ready.json").exists():
        for i, row in enumerate(raw):
            if row["frame"] != i + start:
                raise ValueError("Frame mismatch")
            row["frame"] = i
        result = analyze(
            {
                "source": clip,
                "ball_sha256": BALL_HASH,
                "person_sha256": MODEL_SHA256,
                "frames": raw,
            },
            "colors",
            clip,
        )
        pitch.write(path, result)
    print("Pitch", start, flush=True)
    pitch.sample([clip], device)
    pitch.publish(clip)
    if enhance:
        with torch.inference_mode():
            model = detector(device)
            rescan(clip, model, device)
            reverse_scan(clip, model, device)
            reverse_scan(clip, model, device, local=True)
            reverse_scan(clip, model, device, wide=True)
    result = json.loads(path.read_text())
    print("Teams, trajectories and events", start, flush=True)
    refresh_tracking(result, clip, video, teams=True, rescan=enhance)
    diagnostics(result, [], None, clip)
    if any(f["frame"] != i for i, f in enumerate(result["frames"])):
        raise ValueError("Timeline mismatch")
    export(video, result, folder, clip)
    check_movie(folder / "tracking.mp4", clip)
    cv2.imwrite(str(folder / "poster.jpg"), cv2.resize(read_first(video), (240, 135)))
    pitch.write(path, result)
    summary = result["summary"]
    atomic(folder / "ready.json", {"source_sha256": clip["sha256"], "summary": summary})
    clip["mapped"] = sum(bool(f["pitch"]) for f in result["frames"])
    clip["events"] = dict(Counter(e["kind"] for e in summary["clip_stats"]["events"]))
    clip["control"] = summary["possession_frames"]
    print("Ready", clip, flush=True)
    return clip


def read_first(video):
    reader = cv2.VideoCapture(str(video))
    try:
        return reader.read()[1]
    finally:
        reader.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cv2.setNumThreads(3)
    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Device", device, flush=True)
    parent = next(
        c for c in json.loads((LIBRARY / "index.json").read_text()) if c["id"] == NAME
    )
    ready = json.loads((ROOT / "ready.json").read_text())
    if ready["source_sha256"] != parent["sha256"]:
        raise ValueError("Source changed")
    check_movie(ROOT / "video.mp4", parent)
    filtered = set(ready["summary"]["filtered_frames"])
    progress = ROOT / "sections.json"
    saved = json.loads(progress.read_text()) if progress.exists() else {}
    if saved and saved["source"] != parent["sha256"]:
        raise ValueError("Stale sections")
    done = {c["offset"]: c for c in saved.get("clips", [])}
    ranges = list(sections(parent, filtered))
    # Start near 8 minutes so there's an immediate gameplay example.
    ranges.sort(key=lambda r: not (r[0] <= 480 * parent["fps"] < r[1]))
    with (
        (ROOT / "detections.json").open("rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        marker = b'"frames": ['
        pos = data.find(marker)
        if pos < 0:
            raise ValueError("Unknown detections format")
        header = json.loads(data[:pos].rstrip().rstrip(b",") + b"}")
        if (
            header["source"]["sha256"] != parent["sha256"]
            or header["ball_sha256"] != BALL_HASH
            or header["person_sha256"] != MODEL_SHA256
            or any(
                header["source"][k] != parent[k]
                for k in ("width", "height", "fps", "frames")
            )
        ):
            raise ValueError("Stale detection cache")
        offsets = {0: pos + len(marker)}
        for a, b in sorted(ranges):
            if b == parent["frames"]:
                break
            boundary = data.find(b'}, {"grass":', offsets[a])
            # Locate the exact frame before walking back to its top-level key.
            idx = data.find(f'"frame": {b},'.encode(), boundary)
            if idx < 0:
                raise ValueError("Missing frame")
            offsets[b] = data.rfind(b'{"grass":', offsets[a], idx)
        offsets[parent["frames"]] = len(data)
        count = 0
        for enhance, start, end in [
            (mode, a, b) for mode in (False, True) for a, b in ranges
        ]:
            if all(i in filtered for i in range(start, end)):
                continue
            if start in done and (not enhance or done[start]["id"].endswith("_hd")):
                continue
            if enhance and start not in done:
                continue
            if shutil.disk_usage(ROOT).free < 3_000_000_000:
                raise RuntimeError("Low disk space")
            print("Processing", start, end, flush=True)
            raw = json.loads(b"[" + data[offsets[start] : offsets[end] - 2] + b"]")
            if len(raw) != end - start:
                raise ValueError("Wrong section length")
            try:
                done[start] = process(parent, start, end, raw, device, enhance)
            except (
                ValueError,
                RuntimeError,
                OSError,
                subprocess.CalledProcessError,
                ArithmeticError,
            ) as error:
                print("Section failed", start, enhance, repr(error), flush=True)
                continue
            atomic(
                progress,
                {
                    "source": parent["sha256"],
                    "total": sum(
                        any(i not in filtered for i in range(a, b)) for a, b in ranges
                    ),
                    "clips": [done[k] for k in sorted(done)],
                },
            )
            count += 1
            if args.limit and count >= args.limit:
                break


if __name__ == "__main__":
    with (ROOT / "sections.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
