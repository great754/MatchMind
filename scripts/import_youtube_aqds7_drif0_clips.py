"""Upload the seven user-permitted aQds7_Drif0 intervals as verified Azure MP4s.

The full YouTube source is temporary only. Each Azure object is a separately
encoded, timestamp-verified clip and is uploaded create-only with full-content
SHA-256 readback verification.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from azure.core import MatchConditions
from azure.core.exceptions import ResourceExistsError
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContentSettings


ACCOUNT_URL = "https://tactiqaistorage.blob.core.windows.net"
CONTAINER = "soccertrack-v2"
VIDEO_ID = "aQds7_Drif0"
SOURCE_URL = "https://www.youtube.com/watch?v=aQds7_Drif0"
CLIPS = (
    ("07_28_07_40", 448, 460),
    ("08_40_08_52", 520, 532),
    ("09_20_09_25", 560, 565),
    ("09_32_09_39", 572, 579),
    ("10_31_10_41", 631, 641),
    ("16_36_16_46", 996, 1006),
    ("19_20_19_35", 1160, 1175),
)
RECEIPT = Path("outputs/youtube/aQds7_Drif0_clip_upload.json")


def call(command: list[str]) -> None:
    subprocess.run(command, check=True)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def probe(path: Path) -> dict:
    value = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration:stream=codec_type,width,height,r_frame_rate", "-of", "json", str(path),
    ], text=True))
    if float(value["format"]["duration"]) <= 0:
        raise ValueError("Clip has no finite duration")
    return value


def verify(blob, size: int, sha256: str) -> dict:
    properties = blob.get_blob_properties()
    if properties.size != size:
        raise ValueError("Azure blob size differs from encoded clip")
    actual = hashlib.sha256()
    total = 0
    for chunk in blob.download_blob(etag=properties.etag, match_condition=MatchConditions.IfNotModified).chunks():
        actual.update(chunk)
        total += len(chunk)
    if total != size or actual.hexdigest() != sha256:
        raise ValueError("Azure SHA-256 readback verification failed")
    return {"etag": properties.etag, "bytes": total, "sha256": sha256}


def main() -> None:
    if RECEIPT.exists():
        raise ValueError(f"Refusing to overwrite existing receipt: {RECEIPT}")
    downloader = shutil.which("yt-dlp")
    if not downloader:
        raise ValueError("yt-dlp is unavailable")
    credential = DefaultAzureCredential()
    service = BlobServiceClient(ACCOUNT_URL, credential=credential)
    entries = []
    try:
        with tempfile.TemporaryDirectory(prefix="tactiq-aqds7-") as temporary:
            work = Path(temporary)
            template = work / "source.%(ext)s"
            call([downloader, "--no-playlist", "--no-progress", "--merge-output-format", "mp4",
                  "--format", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b", "--output", str(template), SOURCE_URL])
            sources = list(work.glob("source.*"))
            if len(sources) != 1 or sources[0].suffix.lower() != ".mp4":
                raise ValueError("Expected exactly one MP4 source from the permitted video")
            source = sources[0]
            source_sha = digest(source)
            source_probe = probe(source)
            for ordinal, (clip_id, start, end) in enumerate(CLIPS, 1):
                local = work / f"{ordinal:02d}_{clip_id}.mp4"
                call(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-ss", str(start), "-t", str(end - start),
                      "-map", "0:v:0?", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                      "-c:a", "aac", "-movflags", "+faststart", str(local)])
                info = probe(local)
                if abs(float(info["format"]["duration"]) - (end - start)) > .35:
                    raise ValueError(f"Duration verification failed for {clip_id}")
                sha = digest(local)
                size = local.stat().st_size
                blob_name = f"cv/user_youtube_{VIDEO_ID}/clips/{ordinal:02d}_{clip_id}/{sha}.mp4"
                blob = service.get_blob_client(CONTAINER, blob_name)
                try:
                    with local.open("rb") as stream:
                        blob.upload_blob(stream, overwrite=False, content_settings=ContentSettings(content_type="video/mp4"), metadata={
                            "sha256": sha, "source_video_id": VIDEO_ID, "clip_start_seconds": str(start),
                            "clip_end_seconds": str(end), "recording_id": f"youtube_{VIDEO_ID}_{clip_id}",
                            "role": "user_permitted_cv_clip",
                        })
                    action = "uploaded"
                except ResourceExistsError:
                    action = "existing"
                video = next(item for item in info["streams"] if item["codec_type"] == "video")
                entries.append({
                    "ordinal": ordinal, "id": clip_id, "recording_id": f"youtube_{VIDEO_ID}_{clip_id}",
                    "start_seconds": start, "end_seconds": end, "duration_seconds": end - start,
                    "source_video_id": VIDEO_ID, "source_sha256": source_sha, "blob": blob_name, "action": action,
                    "metadata": verify(blob, size, sha), "probe": info, "width": video["width"], "height": video["height"],
                })
    finally:
        service.close()
        credential.close()
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps({
        "schema_version": "user-youtube-clip-upload-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "account_url": ACCOUNT_URL, "container": CONTAINER, "source_video_id": VIDEO_ID,
        "source_url_sha256": hashlib.sha256(SOURCE_URL.encode()).hexdigest(), "source_probe": source_probe,
        "clips": entries, "role": "user-permitted CV clips; no labels, training, serving registration, or promotion",
    }, indent=2) + "\n")
    print(json.dumps({"receipt": str(RECEIPT), "clips": len(entries), "bytes": sum(row["metadata"]["bytes"] for row in entries)}, indent=2))


if __name__ == "__main__":
    main()
