"""Summarize human-reviewed M34 frames without pooling evaluation partitions."""
import json
from math import hypot

from scripts.prepare_m34_review import ROOT
from src.vision.m34 import evaluate


def summarize(root=ROOT):
    manifest = json.loads((root / "manifest.json").read_text())
    groups = {"development": [], "sealed": [], "expansion": []}
    for item in manifest["sequences"]:
        path = root / item["id"] / "human_revisions.json"
        decisions = json.loads(path.read_text()) if path.exists() else []
        labels = {
            row["frame"] - item["start"]: row for row in decisions
            if row["human_verified"] and row["source_sha256"] == item["source_sha256"]
        }
        groups["development" if item["partition"] == "pilot" else item["partition"]].append((item, labels))
    results = {}
    for group, items in groups.items():
        reviewed = sum(len(labels) for _, labels in items)
        target = sum(item["count"] for item, _ in items)
        results[group] = {"reviewed": reviewed, "target": target, "models": {}}
        if group == "sealed" and (reviewed < target or any(
                len(labels) < item["count"] for item, labels in groups["development"])):
            results[group]["withheld"] = True
            continue
        if not reviewed:
            continue
        for model in manifest["m33_checkpoints"]:
            traces, labels = {}, {}
            dimensions = {(item["width"], item["height"]) for item, _ in items}
            if len(dimensions) != 1:
                raise ValueError("Normalize localization criteria before pooling mixed resolutions")
            tolerance = hypot(*dimensions.pop()) * manifest["tolerance_diagonal_fraction"]
            for item, decisions in items:
                runs = json.loads((root / item["id"] / f"{model}.json").read_text())
                for variant, frames in runs.items():
                    table = traces.setdefault(variant, [])
                    references = labels.setdefault(variant, {})
                    references.update({len(table)+index: row for index, row in decisions.items()})
                    # No label at this sentinel, so tracker continuity stops
                    # at the clip boundary even for fully reviewed windows.
                    table.extend([*frames, {}])
            results[group]["models"][model] = {}
            for variant, table in traces.items():
                values = evaluate(table, labels[variant], tolerance)
                values.pop("frame_classes")
                results[group]["models"][model][variant] = values
    return results


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
