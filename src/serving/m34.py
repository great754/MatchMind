"""M34 consecutive-frame review and frozen diagnostic API."""
from datetime import datetime, timezone
import json
from math import hypot
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.vision.intelligent23.inputs import write
from src.vision.m34 import evaluate

ROOT = Path("outputs/m34/review_v1")
FINE = "m32_m30_finetune"


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    state: Literal["visible", "absent", "uncertain"]
    box: tuple[float, float, float, float] | None = None
    assistance: Literal["manual", "model", "interpolation"]
    reviewer: str = Field(min_length=2, max_length=80)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    human_verified: Literal[True]

    @model_validator(mode="after")
    def visibility_box(self):
        if (self.box is None) == (self.state == "visible"):
            raise ValueError("Only visible balls require a box")
        if self.state != "visible" and self.assistance != "manual":
            raise ValueError("Visibility decisions require human review")
        return self


def create_router(authorize, root=ROOT):
    root = Path(root)
    router = APIRouter(prefix="/cv/m34", dependencies=[Depends(authorize)])
    lock = Lock()

    def read(file):
        try:
            return json.loads(file.read_text())
        except (OSError, ValueError):
            raise HTTPException(503, "M34 review data is unavailable") from None

    def sequence(sequence_id):
        data = read(root / "manifest.json")
        for item in data["sequences"]:
            if item["id"] == sequence_id:
                return data, item
        raise HTTPException(404, "Unknown review sequence")

    def history(item):
        path = root / item["id"] / "human_revisions.json"
        return read(path) if path.exists() else []

    def labels(item):
        return {row["frame"]: row for row in history(item) if row["source_sha256"] == item["source_sha256"]}

    def frame_path(item, frame):
        if not item["start"] <= frame < item["start"] + item["count"]:
            raise HTTPException(404, "Frame is outside the benchmark window")
        path = root / item["id"] / "frames" / f"{frame}.jpg"
        if not path.is_file():
            raise HTTPException(503, "Source frame unavailable")
        return path

    @router.get("/queue")
    def queue():
        manifest = read(root / "manifest.json")
        return {
            "models": list(manifest["m33_checkpoints"]),
            "sequences": [{**item, "reviewed": len(labels(item))} for item in manifest["sequences"]],
        }

    @router.get("/sequences/{sequence_id}/frames/{frame}.jpg")
    def image(sequence_id: str, frame: int):
        _, item = sequence(sequence_id)
        return FileResponse(frame_path(item, frame), media_type="image/jpeg")

    @router.get("/sequences/{sequence_id}/review")
    def review(sequence_id: str):
        _, item = sequence(sequence_id)
        suggestions = None
        if item["partition"] != "sealed":
            runs = read(root / sequence_id / f"{FINE}.json")
            suggestions = [row["candidates"] for row in runs["frozen"]]
        return {"sequence": item, "labels": labels(item), "suggestions": suggestions}

    @router.post("/sequences/{sequence_id}/frames/{frame}/decision")
    def save(sequence_id: str, frame: int, body: Decision):
        _, item = sequence(sequence_id)
        frame_path(item, frame)
        if body.source_sha256 != item["source_sha256"]:
            raise HTTPException(409, "The source revision has changed")
        if item["partition"] == "sealed" and body.assistance == "model":
            raise HTTPException(422, "The sealed sequence accepts source-only review")
        if body.box is not None:
            x, y, w, h = body.box
            if min(x, y) < 0 or min(w, h) <= 0 or x + w > item["width"] or y + h > item["height"]:
                raise HTTPException(422, "Draw a box within the original frame")
        with lock:
            records = history(item)
            decision = {"frame": frame, **body.model_dump(mode="json")}
            previous = next((row for row in reversed(records) if row["frame"] == frame), None)
            if previous and all(previous[key] == val for key, val in decision.items()):
                return previous
            entry = {
                **decision, "revision": len(records) + 1,
                "saved_at": datetime.now(timezone.utc).isoformat(),
            }
            write(root / sequence_id / "human_revisions.json", [*records, entry])
        return entry

    @router.get("/sequences/{sequence_id}/diagnostics/{model}")
    def diagnostics(sequence_id: str, model: str):
        manifest, item = sequence(sequence_id)
        if model not in manifest["m33_checkpoints"]:
            raise HTTPException(404, "Unknown frozen checkpoint")
        decisions = labels(item)
        if item["partition"] == "sealed":
            core = [row for row in manifest["sequences"] if row["partition"] in {"pilot", "development"}]
            if len(decisions) < item["count"] or any(len(labels(row)) < row["count"] for row in core):
                return {"sealed": True}
        runs = read(root / sequence_id / f"{model}.json")
        references = {frame - item["start"]: label for frame, label in decisions.items()}
        tolerance = hypot(item["width"], item["height"]) * manifest["tolerance_diagonal_fraction"]
        scores = {name: evaluate(rows, references, tolerance) for name, rows in runs.items()}
        fixed = scores["frozen"]
        return {
            "sealed": False, "frames": runs["frozen"], "labels": decisions, "tolerance_px": tolerance,
            "classes": fixed["frame_classes"],
            "metrics": {name: {key: value for key, value in score.items() if key != "frame_classes"}
                        for name, score in scores.items()} if decisions else {},
            "descriptive": {name: {
                "observed": sum(row["state"] == "OBSERVED" for row in rows),
                "lost": sum(row["state"] == "LOST" for row in rows),
                "resets": sum(row["reset"] for row in rows),
            } for name, rows in runs.items()},
        }

    return router
