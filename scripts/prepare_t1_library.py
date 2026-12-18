"""Generate verified, resumable T1 inputs for each registered short CV clip."""

import argparse
import json
from pathlib import Path
import subprocess
import re
from tempfile import TemporaryDirectory, NamedTemporaryFile
import traceback

from azure.identity import AzureCliCredential
from azure.storage.blob import BlobServiceClient

from scripts.prepare_t1 import (
    SOURCE,
    ROOT,
    BALL_HASH,
    MODEL_SHA256,
    digest,
    fetch,
    infer,
)
from scripts.evaluate_m33_azure_clips import OUTPUT, RECEIPT

LIBRARY = ROOT / "library"


def clips():
    entries = []
    for name, clip in SOURCE["sources"].items():
        if clip["kind"] == "short_clip":
            entries.append((name, "Originals", clip))
    order = ["test_match", "team_goal", "giroud", "southampton"]
    entries.sort(
        key=lambda entry: order.index(entry[0]) if entry[0] in order else len(order)
    )
    for group, path in [
        ("M26", "outputs/m26/youtube_vzpdt1jsasw_clip_upload.json"),
        ("M28", "outputs/m28/youtube_zolpfrlrv4a_clip_upload.json"),
        ("M33", RECEIPT),
    ]:
        receipt = json.loads(Path(path).read_text())
        if any(receipt[k] != SOURCE[k] for k in ("account_url", "container")):
            raise ValueError("Inconsistent storage origin")
        for row in receipt["clips"]:
            name = row.get("recording_id") or "m26_youtube_" + row["id"]
            video = next(
                s for s in row["probe"]["streams"] if s["codec_type"] == "video"
            )
            if video["r_frame_rate"] != "25/1":
                raise ValueError("Unexpected frame rate")
            clip = dict(
                **row["metadata"],
                blob=row["blob"],
                width=video["width"],
                height=video["height"],
                fps=25,
                frames=row["duration_seconds"] * 25,
                source_id=receipt["source_video_id"],
            )
            entries.append((name, group, clip))
    if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", k) for k, _, _ in entries):
        raise ValueError("Invalid recording ID")
    if len(set(k for k, _, _ in entries)) != len(entries):
        raise ValueError("Non-unique recording IDs")
    return entries


def atomic(path, value):
    text = json.dumps(value, allow_nan=False)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)


def prepare(service, name, group, clip, directory):
    dest = LIBRARY / name
    dest.mkdir(exist_ok=True)
    raw = (ROOT if name == "test_match" else dest) / "detections.json"
    movie = dest / "video.mp4"
    if raw.exists():
        data = json.loads(raw.read_text())
        if (
            data["source"] != clip
            or len(data["frames"]) != clip["frames"]
            or data["ball_sha256"] != BALL_HASH
            or data["person_sha256"] != MODEL_SHA256
        ):
            raise ValueError("Incompatible detection cache")
        if movie.exists():
            return
    cache = OUTPUT / "overlays" / name
    boxes = None
    if (
        group == "M33"
        and (cache / "source.mp4").is_file()
        and (cache / "people.json").is_file()
    ):
        path = cache / "source.mp4"
        saved = json.loads((cache / "people.json").read_text())
        if (
            saved["source_sha256"] != clip["sha256"]
            or saved["detector_sha256"] != MODEL_SHA256
            or len(saved["people"]) != clip["frames"]
            or saved["fps"] != clip["fps"]
            or saved["recording_id"] != name
            or any(saved[key] != clip[key] for key in ("width", "height"))
        ):
            raise ValueError("Invalid YOLOX cache")
        boxes = saved["people"]
    else:
        path = Path(directory) / "source.mp4"
        fetch(service.get_blob_client(SOURCE["container"], clip["blob"]), clip, path)
    if digest(path) != clip["sha256"]:
        raise ValueError("Wrong source hash")
    if not movie.exists():
        # Native clock, seekable H.264 preview with no boxes for the interactive layers.
        preview = dest / "preview.partial.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-g",
                "25",
                "-movflags",
                "+faststart",
                str(preview),
            ],
            check=True,
        )
        preview.replace(movie)
    if not raw.exists():
        infer(path, clip, dest, boxes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--groups", nargs="+", default=["Originals", "M26", "M28", "M33"]
    )
    groups = parser.parse_args().groups
    LIBRARY.mkdir(parents=True, exist_ok=True)
    entries = clips()
    atomic(
        LIBRARY / "index.json",
        [
            dict(
                id=k,
                group=g,
                **{
                    key: c[key]
                    for key in ("width", "height", "fps", "frames", "sha256")
                },
            )
            for k, g, c in entries
        ],
    )
    failed = []
    with (
        AzureCliCredential() as credential,
        BlobServiceClient(SOURCE["account_url"], credential) as service,
    ):
        for name, group, clip in entries:
            if group not in groups:
                continue
            print("Starting", name, flush=True)
            dest = LIBRARY / name
            dest.mkdir(exist_ok=True)
            try:
                with TemporaryDirectory() as directory:
                    prepare(service, name, group, clip, directory)
                atomic(dest / "progress.json", {"state": "detected"})
                print("Detected", name, flush=True)
            except Exception:
                traceback.print_exc()
                failed.append(name)
                atomic(dest / "progress.json", {"state": "error"})
    if failed:
        raise RuntimeError(failed)


if __name__ == "__main__":
    main()
