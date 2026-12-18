"""Local, read-only T1 library. Never executes inference inside API requests."""

import json
from pathlib import Path
import re
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse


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
            return clips
        except (OSError, ValueError, TypeError, KeyError):
            raise HTTPException(
                503, "Computer Vision library is not prepared"
            ) from None

    def state(item):
        folder = root / item["id"]
        if not folder.resolve().is_relative_to(root):
            return {"status": "error"}
        try:
            manifest = folder / "ready.json"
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
                    for name in assets
                )
            ):
                raise ValueError()
            return {"status": "ready", "summary": summary}
        except (OSError, ValueError, TypeError, KeyError):
            return {"status": "error"}

    @router.get("/catalog")
    def catalog():
        return {"clips": [{**item, **state(item)} for item in registry()]}

    @router.get("/{recording}/{asset}")
    def read(
        recording: str,
        asset: Literal["poster.jpg", "tracking.mp4", "video.mp4", "tracks.json"],
    ):
        item = next((c for c in registry() if c["id"] == recording), None)
        if item is None:
            raise HTTPException(404, "Unknown T1 recording")
        if state(item)["status"] != "ready":
            raise HTTPException(503, "T1 clip is not ready")
        path = root / recording / asset
        if asset == "tracking.mp4":
            return FileResponse(
                path, media_type="video/mp4", filename=f"{recording}-T1.mp4"
            )
        return FileResponse(path)

    return router
