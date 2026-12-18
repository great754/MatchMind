"""Audit T1 estimates and simulate short dropouts without using human labels for inference."""

import json
from collections import Counter
from math import dist, hypot
from statistics import median

from scripts.prepare_t1_library import LIBRARY
from src.vision.t1_occlusion import predict_gap


def audit(clip, result, totals, errors):
    frames = result["frames"]
    tolerance = 0.01 * hypot(clip["width"], clip["height"])
    estimates = [row for row in frames if row.get("ball_estimate")]
    totals.update(
        clips=int(bool(estimates)),
        gameplay=result["summary"]["gameplay"],
        observed=result["summary"]["observed"],
        estimated=len(estimates),
    )
    for f in estimates:
        e = f["ball_estimate"]
        totals[e["basis"]] += 1
        totals["episodes"] += int(f["frame"] == e["anchor"] + 1)
        ref = f.get("reference")
        if ref:
            totals["reviewed"] += 1
            if ref["box"]:
                x, y, w, h = ref["box"]
                totals["matched"] += int(
                    dist(e["center"], [x + w / 2, y + h / 2]) <= tolerance
                )

    # Non-overlapping windows with a visible detection at each step. Withhold all
    # ball evidence after the anchor and stop before any reacquisition veto.
    length = max(1, round(0.20 * clip["fps"]))
    for start in range(1, len(frames) - length + 1, length):
        window = frames[start : start + length]
        if not frames[start - 1]["ball"] or not all(f["ball"] for f in window):
            continue
        totals["windows"] += 1
        prior = frames[max(0, start - round(clip["fps"])) : start]
        hidden = [
            dict(f, ball=None, nearest=None, streak=0, owner=None, candidates=[])
            for f in window
        ]
        predictions = list(predict_gap(prior + hidden, len(prior), clip))
        if len(predictions) != length:
            continue
        anchor = prior[-1]["ball"]["center"]
        target = window[-1]["ball"]["center"]
        adjusted = [
            value + sum(f["pan"][k] for f in window) for k, value in enumerate(anchor)
        ]
        errors.append(
            [
                dist(p, target) / tolerance
                for p in (anchor, adjusted, predictions[-1]["center"])
            ]
        )


def main():
    totals = Counter()
    errors = []
    for clip in json.loads((LIBRARY / "index.json").read_text()):
        result = json.loads((LIBRARY / clip["id"] / "tracks.json").read_text())
        if (
            result["source_sha256"] != clip["sha256"]
            or len(result["frames"]) != clip["frames"]
        ):
            raise ValueError("T1 timeline mismatch")
        audit(clip, result, totals, errors)
    print(dict(totals))
    print("Paired 0.2 s windows", len(errors))
    for label, values in zip(("Static", "Pan only", "Player-relative"), zip(*errors)):
        print(
            label,
            "median endpoint error (% diagonal)",
            round(median(values), 3),
            "within 1%",
            sum(v <= 1 for v in values),
        )


if __name__ == "__main__":
    main()
