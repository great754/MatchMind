"""Resolve the migrated CV evidence needed by the original assistant."""

import hashlib
import json
import logging
from pathlib import Path

from src.artifacts.store import AzureBlobArtifactStore, AzureBlobFileStore


def resolve_evidence(
    store, registry, manifest=Path("outputs/world_model_azure_migration_manifest.json")
):
    if not isinstance(store, AzureBlobArtifactStore) or not manifest.is_file():
        return registry
    try:
        migration = json.loads(manifest.read_text())
        if migration["schema_version"] != "world-model-azure-migration-v1":
            raise ValueError("Unknown migration schema")
        verified = {
            f["blob_path"]: f for f in migration["files"] if f.get("verified") is True
        }
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        logging.getLogger(__name__).warning(
            "CV migration manifest unavailable or invalid"
        )
        return registry
    files = AzureBlobFileStore(store.client, store.cache / "cv-evidence")
    resolved = dict(registry)
    layers = {
        "ball_m14": (
            "manifest.json",
            "ball_frames.jsonl",
            "video_ball_observations.jsonl",
        ),
        "cv_passes_v1": ("manifest.json", "events.json", "evidence_frames.jsonl"),
    }
    for name, original in registry.items():
        path = Path(original)
        layer = path.parent.name
        if (
            layer not in layers
            or path.parent.parent != Path("outputs/world_model")
            or path.name != name
        ):
            continue
        prefix = f"world_model/{layer}/{name}"
        if f"{prefix}/manifest.json" not in verified:
            continue
        # A migrated but unverifiable layer stays unavailable. Never substitute
        # an older directory for a failed download or checksum.
        resolved.pop(name)
        try:
            for filename in layers[layer]:
                blob = f"{prefix}/{filename}"
                ref = verified[blob]
                cached = files.materialize(blob)
                if (
                    cached.stat().st_size != ref["bytes"]
                    or hashlib.sha256(cached.read_bytes()).hexdigest() != ref["sha256"]
                ):
                    raise ValueError("Mismatched evidence")
            resolved[name] = str(cached.parent)
        # Each optional layer is isolated from Azure SDK and filesystem
        # failures. Log the type only because SDK errors can contain URLs.
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning(
                "CV evidence %s unavailable (%s)", prefix, type(exc).__name__
            )
    return resolved
