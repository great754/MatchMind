"""Local, read-only T1 library. Never executes inference inside API requests."""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from src.assistant.t1 import T1Question, answer


@lru_cache(maxsize=4)
def _digest(path, inode, size, modified):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def create_router(authorize, root=Path("outputs/t1/library")):
    root = Path(root).resolve()
    router = APIRouter(prefix="/cv/t1", dependencies=[Depends(authorize)])
    assets = ("poster.jpg", "tracking.mp4", "video.mp4", "tracks.json")

    def registry():
        try:
            clips = json.loads((root / "index.json").read_text())
            if not isinstance(clips, list) or not all(
                re.fullmatch(r"[A-Za-z0-9_-]{1,80}", item["id"]) for item in clips
            ):
                raise ValueError()
            for item in clips:
                if item.get("group") != "Full match":
                    continue
                folder = root / item["id"] / "fusion"
                if not folder.exists():
                    continue
                item["fusion"] = True
                try:
                    manifest = folder / "ready.json"
                    video = folder / "video.mp4"
                    if not all(
                        p.resolve().is_relative_to(root) for p in (video, manifest)
                    ):
                        raise ValueError()
                    ready = json.loads(manifest.read_text())
                    stat = video.stat()
                    if (
                        ready["player_source_sha256"] != item["sha256"]
                        or not ready["summary"]["clean_fusion"]
                        or stat.st_size != ready["bytes"]
                        or _digest(video, stat.st_ino, stat.st_size, stat.st_mtime_ns)
                        != ready["source_sha256"]
                    ):
                        raise ValueError()
                    item.update(
                        player_source_sha256=item["sha256"],
                        sha256=ready["source_sha256"],
                    )
                except (OSError, ValueError, TypeError, KeyError):
                    item["invalid_fusion"] = True
            return clips
        except (OSError, ValueError, TypeError, KeyError):
            raise HTTPException(
                503, "Computer Vision library is not prepared"
            ) from None

    def state(item):
        folder = root / item["id"]
        if item.get("invalid_fusion") or not folder.resolve().is_relative_to(root):
            return {"status": "error"}
        try:
            manifest = folder / "ready.json"
            required = assets
            if item.get("fusion"):
                manifest = folder / "fusion/ready.json"
                required = (
                    "fusion/video.mp4",
                    "fusion/index.json",
                    "fusion/sightings.json",
                    "poster.jpg",
                )
            elif (
                item.get("group") == "Full match"
                and (folder / "unified/ready.json").exists()
            ):
                manifest = folder / "unified/ready.json"
            if not manifest.is_file():
                progress = folder / "progress.json"
                if (
                    progress.is_file()
                    and json.loads(progress.read_text())["state"] == "error"
                ):
                    return {"status": "error"}
                return {"status": "processing" if folder.is_dir() else "pending"}
            ready = json.loads(manifest.read_text())
            summary = ready["summary"]
            if (
                ready["source_sha256"] != item["sha256"]
                or summary["fps"] != item["fps"]
                or summary["frames"] != item["frames"]
                or not 0 <= summary["observed"] <= summary["gameplay"] <= item["frames"]
                or not all(
                    (folder / name).resolve().is_relative_to(root)
                    and (folder / name).is_file()
                    and (folder / name).stat().st_size
                    for name in required
                )
            ):
                raise ValueError()
            return {"status": "ready", "summary": summary}
        except (OSError, ValueError, TypeError, KeyError):
            return {"status": "error"}

    @router.get("/catalog")
    def catalog():
        return {"clips": [{**item, **state(item)} for item in registry()]}

    def sections(parent):
        path = root / parent["id"] / "sections.json"
        if not path.exists():
            return {"clips": [], "total": 0}
        try:
            data = json.loads(path.read_text())
            original = parent.get("player_source_sha256", parent["sha256"])
            if data["source"] != original:
                raise ValueError()
            end = 0
            for c in data["clips"]:
                if (
                    c["parent_sha256"] != original
                    or c["group"] != "Match section"
                    or c["id"]
                    not in {
                        f"{parent['id']}_{c['offset']:06d}{suffix}"
                        for suffix in ("", "_hd")
                    }
                    or c["offset"] < end
                    or c["frames"] <= 0
                    or c["fps"] != parent["fps"]
                ):
                    raise ValueError()
                end = c["offset"] + c["frames"]
            if end > parent["frames"] or len(data["clips"]) > data["total"]:
                raise ValueError()
            return data
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(503, "Invalid match section index") from None

    def lookup(recording):
        items = registry()
        for item in items:
            if item["id"] == recording:
                return item
        for parent in items:
            if parent.get("group") == "Full match" and recording.startswith(
                parent["id"] + "_"
            ):
                return next(
                    (c for c in sections(parent)["clips"] if c["id"] == recording), None
                )
        return None

    @router.get("/{recording}/sections")
    def match_sections(recording: str):
        parent = lookup(recording)
        if not parent or parent.get("group") != "Full match":
            raise HTTPException(404, "Unknown full match")
        return sections(parent)

    @router.get("/{recording}/summary")
    def section_summary(recording: str):
        item = lookup(recording)
        if not item:
            raise HTTPException(404, "Unknown recording")
        return {**item, **state(item)}

    @router.get("/{recording}/unified/{page}")
    def unified(recording: str, page: str):
        item = lookup(recording)
        if (
            not item
            or item.get("group") != "Full match"
            or not re.fullmatch(r"index|[0-9]{1,8}", page)
        ):
            raise HTTPException(404, "Unknown match page")
        path = (
            root
            / recording
            / ("fusion" if item.get("fusion") else "unified")
            / ("index.json" if page == "index" else page + ".gz")
        )
        if (
            item.get("invalid_fusion")
            or not path.resolve().is_relative_to(root)
            or not path.is_file()
        ):
            raise HTTPException(404, "Missing match page")
        return FileResponse(
            path,
            media_type="application/json",
            headers={} if page == "index" else {"Content-Encoding": "gzip"},
        )

    @router.post("/{recording}/assistant")
    def ask(recording: str, body: T1Question):
        item = lookup(recording)
        if item is None:
            raise HTTPException(404, "Unknown T1 recording")
        export = state(item)
        if export["status"] != "ready":
            raise HTTPException(503, "T1 clip is not ready")
        if body.source_sha256 != item["sha256"] or body.frame >= item["frames"]:
            raise HTTPException(409, "The clip changed. Reload the viewer.")
        try:
            return answer(root / recording, item, export["summary"], body)
        except KeyError:
            raise HTTPException(503, "Incomplete T1 evidence") from None
        except LookupError:
            raise HTTPException(409, "Select a player from the current clip.") from None
        except (ValueError, TypeError, OSError):
            raise HTTPException(503, "T1 evidence unavailable") from None

    @router.get("/{recording}/{asset}")
    def read(
        recording: str,
        asset: Literal["poster.jpg", "tracking.mp4", "video.mp4", "tracks.json"],
    ):
        item = lookup(recording)
        if item is None:
            raise HTTPException(404, "Unknown T1 recording")
        if state(item)["status"] != "ready":
            raise HTTPException(503, "T1 clip is not ready")
        path = root / recording / asset
        if item.get("fusion"):
            if asset == "video.mp4":
                path = root / recording / "fusion" / asset
            elif asset != "poster.jpg":
                raise HTTPException(404, "Use the unified timeline for this match")
        if asset == "tracking.mp4":
            return FileResponse(
                path, media_type="video/mp4", filename=f"{recording}-T1.mp4"
            )
        return FileResponse(path)

    return router
