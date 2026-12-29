"""Second M32 scale for T1 detector misses, cached separately from the original run."""

import argparse
import json
from collections import deque

import cv2
import torch

from scripts.prepare_t1 import (
    BALL_HASH,
    CHECKPOINT,
    build_model,
    decode,
    digest,
    json_value,
    letterbox,
    temporal_stack,
)
from scripts.prepare_t1_library import LIBRARY, atomic
from scripts.publish_t1_library import check_movie, reverse_meta, wide_frames
from src.vision.t1_temporal import search_crops

SIZE = (1280, 720)
REVERSE_SIZE = (960, 540)
WIDE_SIZE = (1920, 1080)


def wide_windows(cap, frames, fps):
    """No spatial prior is available during a long loss. Revisit the whole pitch."""
    targets = set(wide_frames(frames, fps))
    history = deque(maxlen=3)
    for i in range(max(targets, default=-1) + 1):
        if not cap.grab():
            raise ValueError("Truncated high-resolution input")
        if targets.isdisjoint((i, i + 1, i + 2)):
            continue
        ok, image = cap.retrieve()
        if not ok:
            raise ValueError("Invalid high-resolution frame")
        canvas, mapping = letterbox(image, *WIDE_SIZE)
        history.append(canvas)
        if i in targets:
            yield i, list(history), mapping


def reverse_windows(cap, frames):
    """Stream t+2, t+1, t windows without seeking or crossing shot boundaries."""
    window = deque()
    for i, row in enumerate(frames):
        ok, image = cap.read()
        if not ok:
            raise ValueError("Truncated reverse-pass input")
        if row.get("cut") or not row["eligible"]:
            window.clear()
        if not row["eligible"]:
            continue
        canvas, mapping = letterbox(cv2.flip(image, 1), *REVERSE_SIZE)
        window.append(canvas)
        if len(window) == 3:
            if not frames[i - 2]["ball"]:
                yield i - 2, list(reversed(window)), mapping
            window.popleft()


def local_windows(cap, frames, crops):
    history = deque(maxlen=3)
    for i in range(len(frames)):
        ok, image = cap.read()
        if not ok:
            raise ValueError("Truncated crop input")
        history.append(image)
        if str(i) not in crops:
            continue
        x, y, w, h = crops[str(i)]
        images = []
        for img in history:
            canvas, mapping = letterbox(img[y : y + h, x : x + w], *REVERSE_SIZE)
            images.append(canvas)
        yield i, images, mapping


def reverse_scan(clip, model, device, *, local=False, wide=False):
    folder = LIBRARY / clip["id"]
    result = json.loads((folder / "tracks.json").read_text())
    path = folder / "video.mp4"
    check_movie(path, clip)
    rows = result["frames"]
    if (
        result["source_sha256"] != clip["sha256"]
        or result["ball_sha256"] != BALL_HASH
        or len(rows) != clip["frames"]
        or any(x["frame"] != i for i, x in enumerate(rows))
    ):
        raise ValueError("Mismatched reverse-pass source")
    meta = reverse_meta(clip, rows, path)
    if local:
        meta.update(mode="local_960_v1", crops=search_crops(rows, clip))
    cache = folder / ("ball-local.json" if local else "ball-reverse.json")
    size = REVERSE_SIZE
    if wide:
        meta.update(mode="wide_1920_v1")
        cache = folder / "ball-wide.json"
        size = WIDE_SIZE
    if cache.exists() and json.loads(cache.read_text())["meta"] == meta:
        return
    candidates = {}
    cap = cv2.VideoCapture(str(path))
    try:
        windows = (
            wide_windows(cap, rows, clip["fps"])
            if wide
            else local_windows(cap, rows, meta["crops"])
            if local
            else reverse_windows(cap, rows)
        )
        for i, history, mapping in windows:
            output = model(torch.from_numpy(temporal_stack(history))[None].to(device))
            peaks = decode(
                {k: v.cpu() for k, v in output.items()},
                size,
                mapping,
                top_k=8,
                threshold=0.035,
            )
            for hit in peaks:
                if wide:
                    continue
                if local:
                    for axis, offset in enumerate(meta["crops"][str(i)][:2]):
                        hit["center"][axis] += offset
                        hit["bbox"][axis] += offset
                    continue
                hit["center"][0] = clip["width"] - hit["center"][0]
                hit["bbox"][0] = clip["width"] - hit["bbox"][0] - hit["bbox"][2]
            candidates[str(i)] = [
                p
                for p in peaks
                if 0 <= p["center"][0] < clip["width"]
                and 0 <= p["center"][1] < clip["height"]
            ]
    finally:
        cap.release()
    atomic(cache, {"meta": meta, "candidates": json_value(candidates)})
    print(clip["id"], len(candidates), meta["mode"], flush=True)


def rescan(clip, model, device):
    folder = LIBRARY / clip["id"]
    tracks = json.loads((folder / "tracks.json").read_text())
    path = folder / "video.mp4"
    check_movie(path, clip)
    frames = tracks["frames"]
    if (
        tracks["source_sha256"] != clip["sha256"]
        or tracks["ball_sha256"] != BALL_HASH
        or len(frames) != clip["frames"]
        or any(f["frame"] != i for i, f in enumerate(frames))
    ):
        raise ValueError("Mismatched timeline or model")
    missed = [f["frame"] for f in frames if f["eligible"] and not f["ball"]]
    meta = {
        "source": clip["sha256"],
        "weights": BALL_HASH,
        "preview": digest(path),
        "size": list(SIZE),
        "missing": missed,
    }
    cache = folder / "ball-rescan.json"
    if cache.exists() and json.loads(cache.read_text())["meta"] == meta:
        return
    history = []
    candidates = {}
    cap = cv2.VideoCapture(str(path))
    try:
        for i, f in enumerate(frames):
            ok, image = cap.read()
            if not ok or image.shape[:2] != (clip["height"], clip["width"]):
                raise ValueError("Unexpected preview geometry")
            if not f["eligible"]:
                history = []
                continue
            canvas, mapping = letterbox(image, *SIZE)
            history = (history[-2:] if history else [canvas, canvas]) + [canvas]
            if f["ball"]:
                continue
            output = model(torch.from_numpy(temporal_stack(history))[None].to(device))
            values = decode(
                {k: v.cpu() for k, v in output.items()},
                SIZE,
                mapping,
                top_k=5,
                threshold=0.05,
            )
            candidates[str(i)] = [
                v
                for v in values
                if 0 <= v["center"][0] < clip["width"]
                and 0 <= v["center"][1] < clip["height"]
            ]
    finally:
        cap.release()
    atomic(cache, {"meta": meta, "candidates": json_value(candidates)})
    print(
        clip["id"], len(missed), sum(bool(v) for v in candidates.values()), flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--wide", action="store_true", help="Search long gaps at 1920x1080"
    )
    group.add_argument(
        "--reverse", action="store_true", help="Use mirrored future context offline"
    )
    group.add_argument(
        "--local",
        action="store_true",
        help="Examine the projected neighbourhood at double scale",
    )
    args = parser.parse_args()
    if digest(CHECKPOINT) != BALL_HASH:
        raise ValueError("Unexpected checkpoint")
    cv2.setNumThreads(3)
    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = build_model()
    model.load_state_dict(
        torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model"]
    )
    model.eval().to(device)
    print(
        device,
        WIDE_SIZE
        if args.wide
        else REVERSE_SIZE
        if args.reverse or args.local
        else SIZE,
        flush=True,
    )
    with torch.inference_mode():
        for clip in json.loads((LIBRARY / "index.json").read_text()):
            if clip["group"] != "Full match":
                if args.local or args.reverse or args.wide:
                    reverse_scan(clip, model, device, local=args.local, wide=args.wide)
                else:
                    rescan(clip, model, device)


if __name__ == "__main__":
    main()
