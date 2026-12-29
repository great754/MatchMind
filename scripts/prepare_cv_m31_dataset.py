"""M31 dataset-only expansion with immutable Azure inputs and Gemini review aids.

The script deliberately has three separate resumable phases:

``prepare`` extracts 1,000 native-dimension candidates and their past-only
three-frame contexts; ``gemini`` adds cached Gemini 3.1 Pro proposals; and
``report`` measures completed human corrections and decides whether any
confidence band is eligible for pseudo-label use.  It never trains or changes
the serving model.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import requests
from azure.core import MatchConditions
from azure.identity import AzureCliCredential
from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv

from scripts.annotate_cv_m25 import convert
from src.serving.cv import digest
from src.vision.events.passes import signature
from src.vision.intelligent23.inputs import write


ROOT = Path("outputs/m31/large_v1")
M25 = Path("configs/training/cv_m25_sources.json")
M26_REGISTRY = Path("configs/training/cv_m26_youtube_sources.json")
M26_RECEIPT = Path("outputs/m26/youtube_vzpdt1jsasw_clip_upload.json")
M28_REGISTRY = Path("configs/training/cv_m28_youtube_sources.json")
M28_RECEIPT = Path("outputs/m28/youtube_zolpfrlrv4a_clip_upload.json")
MODEL = "gemini-3.1-pro-preview"
TARGET = 1000
REVIEW_TARGET = 180
SCHEMA = {
    "type": "object",
    "properties": {
        "ball_visible": {"type": "boolean"},
        "box_2d": {"type": ["array", "null"], "items": {"type": "number"}},
        "uncertain": {"type": "boolean"},
        "confidence": {"type": "number"},
    },
    "required": ["ball_visible", "box_2d", "uncertain", "confidence"],
    "additionalProperties": False,
}
PROMPT = (
    "These are three consecutive normal football broadcast frames: t-2, t-1 and current t. "
    "Locate the actual match ball in CURRENT frame t only. If it is visible, return a minimal box "
    "around the FULL OUTER EDGE of the entire visible ball in [ymin,xmin,ymax,xmax], normalized "
    "0..1000, with a one-to-two-pixel safety margin. Never return a centre point, logo or partial "
    "patch. Do not mistake boots, socks, pitch markings, advertising, crowd or spectators for the ball. "
    "If absent, obscured or uncertain, return ball_visible false, box_2d null, uncertain true. "
    "Return confidence from 0.0 to 1.0 for this decision. Return JSON only."
)


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_rows() -> list[dict]:
    """Load only previously user-authorized existing Azure footage."""
    m25 = _read(M25)
    rows: list[dict] = []
    for recording_id, value in m25["sources"].items():
        # This is the protected evaluation clip, never M31 pseudo-label material.
        if recording_id == "giroud":
            continue
        rows.append({
            "recording_id": recording_id,
            "blob": value["blob"], "metadata": {key: value[key] for key in ("etag", "bytes", "sha256")},
            "fps": float(value["fps"]), "frames": int(value["frames"]),
            "width": int(value["width"]), "height": int(value["height"]),
            "match_group": value["original_match_group"],
            "match_identity_confirmed": recording_id == "tottenham_arsenal_long",
            "split": "unassigned",
            "source_family": "existing_azure",
            "priority": 700 if recording_id == "tottenham_arsenal_long" else 0,
        })
    for registry_path, receipt_path, family in ((M26_REGISTRY, M26_RECEIPT, "m26_youtube"), (M28_REGISTRY, M28_RECEIPT, "m28_youtube")):
        registry, receipt = _read(registry_path), _read(receipt_path)
        blobs = {item.get("recording_id") or f"{family}_{item['id']}": item for item in receipt["clips"]}
        for source in registry["recordings"]:
            item = blobs.get(source["recording_id"])
            if item is None:
                raise ValueError(f"Missing immutable Azure receipt for {source['recording_id']}")
            rows.append({
                "recording_id": source["recording_id"], "blob": item["blob"], "metadata": item["metadata"],
                "fps": float(source["fps"]), "frames": int(source["frames"]),
                "width": int(source["width"]), "height": int(source["height"]),
                "match_group": registry["match_group"], "match_identity_confirmed": False,
                "split": "unassigned", "source_family": family, "priority": 0,
            })
    seen = [row["recording_id"] for row in rows]
    if len(seen) != len(set(seen)):
        raise ValueError("M31 source registry has duplicate recording IDs")
    return rows


def _allocate(rows: list[dict], target: int) -> dict[str, int]:
    """Reserve broad coverage without consuming adjacent frames as substitutes."""
    long = next(row for row in rows if row["recording_id"] == "tottenham_arsenal_long")
    others = [row for row in rows if row is not long]
    if len(others) < 10:
        raise ValueError("M31 requires all existing short sources for diversity")
    allocation = {long["recording_id"]: min(700, target - len(others) * 12)}
    remaining = target - allocation[long["recording_id"]]
    base, extra = divmod(remaining, len(others))
    for index, row in enumerate(sorted(others, key=lambda item: item["recording_id"])):
        allocation[row["recording_id"]] = base + (1 if index < extra else 0)
    if sum(allocation.values()) != target:
        raise AssertionError("M31 allocation does not total target")
    return allocation


def _candidate_frames(source: dict, count: int) -> list[int]:
    # At least three source frames are required for the t-2/t-1/t context.
    low, high = 2, source["frames"] - 1
    if high - low + 1 < count:
        raise ValueError(f"{source['recording_id']} cannot provide {count} non-repeated candidates")
    points = np.linspace(low, high, count + 2, dtype=np.int64)[1:-1].tolist()
    if len(set(points)) != len(points):
        raise ValueError("Candidate allocation would create exact duplicate frames")
    return points


def _fetch(blob, metadata: dict, target: Path) -> None:
    properties = blob.get_blob_properties()
    if str(properties.etag) != metadata["etag"] or properties.size != metadata["bytes"]:
        raise ValueError("Azure source changed since its pinned receipt")
    h = hashlib.sha256()
    with target.open("wb") as stream:
        for chunk in blob.download_blob(etag=properties.etag, match_condition=MatchConditions.IfNotModified).chunks():
            stream.write(chunk)
            h.update(chunk)
    if h.hexdigest() != metadata["sha256"]:
        raise ValueError("Azure source SHA-256 differs from its pinned receipt")


def _is_wide_gameplay(image: np.ndarray) -> tuple[bool, dict]:
    """Conservative non-model screen; human review remains authoritative."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([30, 22, 25]), np.array([98, 255, 255]))
    green_fraction = float(np.mean(green > 0))
    # Close-ups/replays/celebrations are disproportionately non-pitch.  This is
    # a triage flag, not a semantic label or a replacement for review.
    return green_fraction >= 0.16, {"pitch_green_fraction": round(green_fraction, 6)}


def _save_image(path: Path, image: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    # JPEG preserves decoded source dimensions while keeping the 1,000-image
    # cache within local disk constraints.  Coordinates remain native pixels.
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 97]):
        raise OSError(f"Could not write {path}")
    return digest(path)


def prepare(root: Path = ROOT, target: int = TARGET) -> dict:
    root = Path(root)
    manifest_path = root / "m31_large_1000.json"
    root.mkdir(parents=True, exist_ok=True)
    # The dataset cache is one immutable transaction.  A non-blocking advisory
    # lock turns an accidental second invocation into a clear error rather than
    # allowing concurrent writers to race on the same context files/manifest.
    lock = (root / ".prepare.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock.close()
        raise RuntimeError("M31 extraction is already running for this output root") from error
    if manifest_path.exists():
        existing = _read(manifest_path)
        if len(existing.get("frames", [])) != target:
            raise ValueError("Existing M31 manifest has a different target; preserve it and choose a new output root")
        return existing
    rows = _source_rows()
    allocation = _allocate(rows, target)
    sources = {row["recording_id"]: {key: value for key, value in row.items() if key not in {"priority"}} for row in rows}
    all_frames: list[dict] = []
    # The project has a verified Azure CLI login.  Using that direct credential
    # avoids long managed-identity probes on a developer workstation while
    # retaining the same authenticated Azure account boundary.
    credential = AzureCliCredential()
    service = BlobServiceClient(_read(M25)["account_url"], credential=credential)
    try:
        with tempfile.TemporaryDirectory(prefix="tactiq-m31-") as temporary:
            temp = Path(temporary)
            for source in rows:
                local = temp / (source["recording_id"] + ".mp4")
                _fetch(service.get_blob_client(_read(M25)["container"], source["blob"]), source["metadata"], local)
                capture = cv2.VideoCapture(str(local))
                actual = (int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                expected = (source["frames"], source["width"], source["height"])
                if actual != expected:
                    raise ValueError(f"{source['recording_id']} decoded geometry changed: {actual} != {expected}")
                for frame in _candidate_frames(source, allocation[source["recording_id"]]):
                    context_images = []
                    for previous in (frame - 2, frame - 1, frame):
                        capture.set(cv2.CAP_PROP_POS_FRAMES, previous)
                        ok, image = capture.read()
                        if not ok or image.shape[:2] != (source["height"], source["width"]):
                            raise ValueError(f"Could not decode immutable context for {source['recording_id']}:{previous}")
                        context_images.append(image)
                    eligible, screen = _is_wide_gameplay(context_images[-1])
                    fid = hashlib.sha256((source["metadata"]["sha256"] + ":m31:" + str(frame)).encode()).hexdigest()
                    context = []
                    for offset, image in zip((-2, -1, 0), context_images):
                        path = root / "context" / source["recording_id"] / f"{fid}_{frame + offset}.jpg"
                        context.append({"frame": frame + offset, "path": str(path), "sha256": _save_image(path, image), "native_dimensions": [source["width"], source["height"]]})
                    # The current context frame is also the annotation image.
                    # Referencing it avoids a fourth duplicate native-dimension
                    # cache file for every candidate.
                    image_path = Path(context[-1]["path"])
                    image_sha = context[-1]["sha256"]
                    all_frames.append({
                        "frame_id": fid, "recording_id": source["recording_id"], "frame": frame,
                        "timestamp": frame / source["fps"], "image": str(image_path), "image_sha256": image_sha,
                        "width": source["width"], "height": source["height"], "context": context,
                        "native_dimensions": [source["width"], source["height"]], "resized": False,
                        "shot_type": "broadcast_gameplay" if eligible else "uncertain",
                        "selection_screen": screen, "selection_reason": "M31 temporally spaced native-dimension candidate; conservative wide-gameplay screen",
                        "annotation_state": "unreviewed", "existing_reference": None, "proposals": [],
                        "original_match_group": source["match_group"], "match_identity_confirmed": source["match_identity_confirmed"],
                        "split": source["split"], "proposal_sources_allowed": ["Gemini 3.1 Pro full-ball temporal proposal"],
                    })
                capture.release()
    finally:
        service.close()
        credential.close()
    if len(all_frames) != target or len({row["frame_id"] for row in all_frames}) != target:
        raise ValueError("M31 selection did not create exactly one thousand unique candidates")
    review_ids = _review_ids(all_frames, REVIEW_TARGET)
    for row in all_frames:
        row["review_batch"] = "m31_representative_180" if row["frame_id"] in review_ids else None
    manifest = {
        "schema_version": "cv-m31-large-gemini-dataset-v1", "batch_id": "m31_large_1000",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "sources": sources, "frames": all_frames,
        "review_batch_id": "m31_representative_180", "training_performed": False,
        # Calibration review must compare representative human decisions with
        # Gemini proposals.  Opening it before the proposal pass completes
        # would make a box appear pre-accepted and leave most frames without a
        # comparable suggestion.
        "summary": {"target_candidates": target, "selected": len(all_frames), "review_batch": len(review_ids), "gemini_frames": 0, "gemini_valid_boxes": 0, "pseudo_labels_accepted": 0, "review_ready": False},
        "policy": {"human_annotations_authoritative": True, "pseudo_labels_separate": True, "minimum_precision_for_auto_acceptance": 0.95, "pseudo_acceptance_enabled": False, "giroud_protected": True, "no_training_or_promotion": True},
    }
    write(manifest_path, manifest)
    return manifest


def _review_ids(rows: list[dict], desired: int) -> set[str]:
    """Select only pre-screened broadcast gameplay for the ball-box review."""
    # Frame-type triage is not what the human calibration queue measures. Keep
    # uncertain candidates in the 1,000-frame manifest, but reserve the box
    # review itself for the requested wide broadcast gameplay.
    eligible = [row for row in rows if row.get("shot_type") == "broadcast_gameplay"]
    if len(eligible) < desired:
        raise ValueError("M31 has too few broadcast-gameplay candidates for its review batch")
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in eligible:
        groups[row["recording_id"]].append(row)
    chosen: list[dict] = []
    ordered = sorted(groups.items())
    while len(chosen) < desired:
        progressed = False
        for _, items in ordered:
            index = sum(1 for row in chosen if row in items)
            if index < len(items):
                chosen.append(items[index]); progressed = True
                if len(chosen) == desired:
                    break
        if not progressed:
            break
    return {row["frame_id"] for row in chosen}


def set_review_frames_to_broadcast(root: Path = ROOT) -> dict:
    """Auditable curation of an existing M31 queue requested by the user.

    The conservative screening evidence remains in ``selection_screen``. This
    changes neither Gemini suggestions nor existing human ball annotations.
    """
    root = Path(root)
    path = root / "m31_large_1000.json"
    manifest = _read(path)
    review = [row for row in manifest["frames"] if row.get("review_batch") == "m31_representative_180"]
    if not review:
        raise ValueError("M31 review batch is missing")
    changed = []
    for row in review:
        if row.get("shot_type") != "broadcast_gameplay":
            changed.append({"frame_id": row["frame_id"], "previous_shot_type": row.get("shot_type")})
            row["shot_type"] = "broadcast_gameplay"
            row["selection_reason"] = (
                f"{row['selection_reason']}; curated into the M31 broadcast-gameplay "
                "ball-box review queue at the user's request"
            )
    manifest.setdefault("curation_history", []).append({
        "action": "set_m31_review_frames_to_broadcast_gameplay",
        "at_utc": datetime.now(timezone.utc).isoformat(),
        "changed_frames": changed,
        "preserved": ["selection_screen", "Gemini proposals", "human_revisions"],
    })
    manifest.setdefault("summary", {})["review_broadcast_gameplay"] = len(review)
    manifest["summary"]["review_uncertain_frames"] = 0
    write(path, manifest)
    return {"curated_review_frames": len(review), "changed": len(changed)}


def _cost(usage: dict) -> float:
    # Current project estimate matching M28; source token rates are captured in
    # the manifest rather than disguised as an invoice.
    return (float(usage.get("promptTokenCount", 0)) * 2 + float(usage.get("candidatesTokenCount", 0)) * 12 + float(usage.get("thoughtsTokenCount", 0)) * 12) / 1_000_000


def gemini(root: Path = ROOT, limit: int | None = None) -> dict:
    """Add only cacheable review-aid proposals; never create training labels."""
    load_dotenv(".env")
    if not os.environ.get("GEMINI_API_KEY"):
        raise ValueError("GEMINI_API_KEY is not configured")
    root = Path(root); path = root / "m31_large_1000.json"; manifest = _read(path)
    cache = root / "gemini_pro"; cache.mkdir(exist_ok=True)
    new_calls = 0
    # The human calibration sample is operationally urgent.  Annotate its 180
    # representative frames first so review can begin without waiting for all
    # 1,000 background candidates; the subsequent pass resumes the remainder.
    rows = sorted(manifest["frames"], key=lambda row: (row.get("review_batch") != "m31_representative_180", row["recording_id"], row["frame"]))
    for row in rows:
        if row.get("gemini"):
            continue
        if limit is not None and new_calls >= limit:
            break
        if digest(row["image"]) != row["image_sha256"] or any(digest(item["path"]) != item["sha256"] for item in row["context"]):
            raise ValueError(f"M31 source cache changed for {row['frame_id']}")
        key = signature([row["image_sha256"], MODEL, PROMPT, SCHEMA, *[entry["sha256"] for entry in row["context"]]])
        saved = cache / f"{key}.json"
        if saved.exists():
            response = _read(saved)
        else:
            parts = [{"text": PROMPT}] + [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(Path(item["path"]).read_bytes()).decode()}} for item in row["context"]]
            result = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent", headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, json={"contents": [{"parts": parts}], "generationConfig": {"temperature": 0, "maxOutputTokens": 1024, "responseMimeType": "application/json", "responseJsonSchema": SCHEMA}}, timeout=(10, 120), allow_redirects=False)
            response = result.json(); new_calls += 1
            if result.status_code != 200:
                write(cache / f"{key}.http_error.json", response)
                raise RuntimeError(f"Gemini Pro HTTP {result.status_code}; resumable cache preserved")
            write(saved, response)
        item = {"model": MODEL, "cache_key": key, "raw_response_sha256": digest(saved), "usage": response.get("usageMetadata", {}), "proposal_not_truth": True, "valid": False, "temporal_context_frames": [entry["frame"] for entry in row["context"]]}
        try:
            text = "".join(part.get("text", "") for part in response["candidates"][0]["content"]["parts"] if not part.get("thought"))
            parsed = json.loads(text); confidence = parsed.get("confidence")
            if not isinstance(confidence, (float, int)) or not 0 <= confidence <= 1:
                raise ValueError("Gemini confidence missing or outside [0,1]")
            box = convert({key: parsed[key] for key in ("ball_visible", "box_2d", "uncertain")}, row["width"], row["height"])
            item.update(parsed=parsed, confidence=float(confidence), valid=True)
            if box:
                row["proposals"].append({"proposal_id": "gemini-pro-full-ball:" + row["frame_id"][:12], "bbox": box, "confidence": float(confidence), "source_pipeline": "Gemini 3.1 Pro full-ball temporal proposal", "native_box": True, "proposal_not_truth": True, "context_frames": [entry["frame"] for entry in row["context"]]})
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            item["diagnostic"] = "Invalid response retained; manual review required"
        row["gemini"] = item
        # Persist review readiness as soon as the representative collection is
        # complete.  The remaining background candidates may take hours and
        # must not keep an otherwise complete human-calibration review locked.
        review_rows = [item for item in manifest["frames"] if item.get("review_batch") == "m31_representative_180"]
        manifest.setdefault("summary", {})["review_ready"] = bool(review_rows) and all(item.get("gemini") for item in review_rows)
        manifest["summary"]["review_gemini_complete"] = manifest["summary"]["review_ready"]
        write(path, manifest)
    gemini_rows = [row["gemini"] for row in manifest["frames"] if row.get("gemini")]
    complete = len(gemini_rows) == len(manifest["frames"])
    review_rows = [row for row in manifest["frames"] if row.get("review_batch") == "m31_representative_180"]
    review_complete = bool(review_rows) and all(row.get("gemini") for row in review_rows)
    manifest["summary"].update(gemini_frames=len(gemini_rows), gemini_valid_boxes=sum(bool(row["proposals"]) for row in manifest["frames"] if row.get("gemini")), gemini_network_calls_recorded=new_calls, estimated_standard_usd=round(sum(_cost(row["usage"]) for row in gemini_rows), 6), gemini_complete=complete, review_ready=review_complete, review_gemini_complete=review_complete)
    write(path, manifest)
    return manifest


def report(root: Path = ROOT) -> dict:
    """Measure Gemini against latest human corrections without leaking them into labels."""
    root = Path(root); manifest = _read(root / "m31_large_1000.json")
    revisions_path = root / "human_revisions.json"; revisions = _read(revisions_path) if revisions_path.exists() else []
    latest = {row["task_id"]: row for row in revisions}
    by_id = {row["frame_id"]: row for row in manifest["frames"]}
    groups: dict[str, Counter] = defaultdict(Counter)
    for task_id, human in latest.items():
        row = by_id.get(task_id)
        if row is None or not row.get("gemini") or not row["gemini"].get("valid"):
            continue
        confidence = row["gemini"].get("confidence", 0.0)
        band = f"{math.floor(confidence * 10) / 10:.1f}-{min(1.0, math.floor(confidence * 10) / 10 + .1):.1f}"
        proposed = next((item for item in row["proposals"] if item["source_pipeline"].startswith("Gemini")), None)
        correct = human.get("state") == "visible" and proposed is not None and human.get("bbox") == proposed.get("bbox") and human.get("accepted_proposal") == proposed.get("proposal_id")
        groups[band]["reviewed"] += 1
        groups[band]["correct"] += int(correct)
    calibrated = {}
    for band, counts in sorted(groups.items()):
        precision = counts["correct"] / counts["reviewed"]
        # Enough evidence is deliberately more than a single lucky correction.
        enabled = counts["reviewed"] >= 30 and precision >= .95
        calibrated[band] = {"reviewed": counts["reviewed"], "correct_full_box": counts["correct"], "precision": precision, "eligible_for_auto_acceptance": enabled}
    accepted = 0
    for row in manifest["frames"]:
        proposal = next((item for item in row["proposals"] if item["source_pipeline"].startswith("Gemini")), None)
        if proposal is None or not row.get("gemini", {}).get("valid"):
            continue
        confidence = row["gemini"]["confidence"]
        band = f"{math.floor(confidence * 10) / 10:.1f}-{min(1.0, math.floor(confidence * 10) / 10 + .1):.1f}"
        row["pseudo_label_status"] = "eligible_but_not_auto_materialized" if calibrated.get(band, {}).get("eligible_for_auto_acceptance") else "manual_review_required"
        accepted += int(row["pseudo_label_status"] == "eligible_but_not_auto_materialized")
    result = {"schema_version": "cv-m31-gemini-calibration-v1", "human_corrections": len(latest), "confidence_groups": calibrated, "pseudo_labels_eligible": accepted, "automatic_labels_materialized": 0, "policy": "No pseudo-label becomes a human label. Any band needs at least 30 reviewed samples and measured full-box precision >= 0.95 before it can be enabled; this report only marks eligibility.", "remaining_review": max(0, REVIEW_TARGET - len({task_id for task_id in latest if task_id in by_id and by_id[task_id].get("review_batch")}))}
    review_rows = [row for row in manifest["frames"] if row.get("review_batch") == "m31_representative_180"]
    review_complete = bool(review_rows) and all(row.get("gemini") for row in review_rows)
    manifest["summary"].update(gemini_calibration_reviewed=len(latest), pseudo_labels_accepted=0, pseudo_labels_eligible=accepted, review_ready=review_complete, review_gemini_complete=review_complete)
    write(root / "m31_calibration.json", result); write(root / "m31_large_1000.json", manifest)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "gemini", "report", "curate-broadcast-review"))
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.target != TARGET and args.action != "prepare":
        raise ValueError("Only a 1,000-candidate M31 manifest is supported")
    value = (
        prepare(args.output, args.target) if args.action == "prepare" else
        gemini(args.output, args.limit) if args.action == "gemini" else
        report(args.output) if args.action == "report" else
        set_review_frames_to_broadcast(args.output)
    )
    print(json.dumps({"action": args.action, "summary": value.get("summary", value), "root": str(args.output)}, indent=2))
