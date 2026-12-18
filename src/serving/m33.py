"""Read-only M33 experimental video comparison routes."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse


ROOT = Path("outputs/m33/azure_aqds7_drif0_v3")


def create_router(authorize, root: Path = ROOT):
    root = Path(root)
    router = APIRouter(prefix="/cv/m33", dependencies=[Depends(authorize)])

    def result():
        try:
            value = json.loads((root / "result.json").read_text())
            if value.get("schema_version") != "cv-m33-independent-video-evaluation-v1":
                raise ValueError()
            return value
        except (OSError, ValueError, KeyError):
            raise HTTPException(503, "M33 experimental comparison is not ready") from None

    def find_clip(value, model, recording_id):
        clip = next((item for item in value["models"].get(model, {}).get("clips", [])
                     if item["recording_id"] == recording_id), None)
        if clip is None:
            raise HTTPException(404, "M33 model or recording is unavailable")
        return clip

    def asset(*parts):
        path = root.joinpath(*parts).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise HTTPException(404, "M33 asset is unavailable")
        return path

    @router.get("/catalog")
    def catalog():
        value = result()
        models = {}
        for name, model in value["models"].items():
            clips = []
            for clip in model["clips"]:
                clips.append({key: clip[key] for key in ("recording_id", "frames", "fps", "inference_fps", "candidate_coverage_by_threshold", "top5_candidate_frames", "linked_candidate_frames", "track_state_counts", "longest_lost_frames", "accuracy")})
            models[name] = {"checkpoint_sha256": model["checkpoint_sha256"], "clips": clips}
        return {"schema_version": "cv-m33-browser-v1", "read_only": True,
                "groups": {"dataset_or_preannotated": "Existing reviewed datasets remain in their review pages; their labels are not implied for M33.", "new_cv_evaluation": "Seven newly imported Azure clips with no ground truth yet."},
                "models": models}

    @router.get("/videos/{model}/{recording_id}.mp4")
    def video(model: str, recording_id: str):
        find_clip(result(), model, recording_id)
        return FileResponse(asset(model, f"{recording_id}.mp4"), media_type="video/mp4")

    @router.get("/source/{recording_id}.mp4")
    def source(recording_id: str):
        find_clip(result(), "m30_960_baseline", recording_id)
        return FileResponse(asset("overlays", recording_id, "source.mp4"), media_type="video/mp4")

    @router.get("/overlay/{model}/{recording_id}")
    def overlay(model: str, recording_id: str):
        clip = find_clip(result(), model, recording_id)
        try:
            people = json.loads(asset("overlays", recording_id, "people.json").read_text())
            ball = clip["frames_data"]
            if (people["recording_id"] != recording_id or people["fps"] != clip["fps"]
                    or people["frames"] != clip["frames"]
                    or len(people["people"]) != len(ball) or len(ball) != clip["frames"]
                    or any(row["frame"] != index for index, row in enumerate(ball))):
                raise ValueError("M33 overlay clock mismatch")
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(503, "M33 player overlays are unavailable or invalid") from None
        return {
            "width": people["width"], "height": people["height"], "fps": people["fps"],
            "frames": [
                {"people": boxes, "track": row["track"],
                 "candidates": [item["bbox"] for item in row["candidates"]]}
                for boxes, row in zip(people["people"], ball)
            ],
        }

    return router
