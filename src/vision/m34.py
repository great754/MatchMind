"""Frozen-track replay and human-reference scoring for M34."""
from collections import Counter
from math import dist
from statistics import mean

from src.vision.temporal26.tracking import BallTrack


class TraceTrack(BallTrack):
    """Record the actual causal filter's inputs to association without changing them."""

    def _predict(self, frame, camera_translation=(0., 0.)):
        super()._predict(frame, camera_translation)
        self.gates = {}
        self.inactive = self.x is None
        self.had_track_before = self.had_track
        self.missing_before = self.missing

    def _innovation(self, center):
        result = super()._innovation(center)
        self.gates[tuple(center)] = result[0]
        return result


def replay(rows, threshold=.10, translations=None, maximum_missing=8):
    tracker = TraceTrack(maximum_missing=maximum_missing)
    frames = []
    for index, row in enumerate(rows):
        candidates = row["candidates"]
        eligible = [candidate for candidate in candidates if candidate["score"] >= threshold]
        translation = translations[index - 1] if translations is not None and index else (0., 0.)
        point = tracker.step(index, eligible, camera_translation=translation)
        decisions = []
        allowed = any(value <= tracker.gate_squared for value in tracker.gates.values())
        for candidate in candidates:
            gate = tracker.gates.get(tuple(candidate["center"]))
            if candidate["score"] < threshold:
                reason = "Below detector threshold"
            elif candidate["id"] == point.source_candidate:
                if tracker.inactive:
                    reason = "Reacquired after reset" if tracker.had_track_before else "Initial detection"
                elif gate is not None and gate > tracker.gate_squared:
                    reason = "Strong candidate reacquired outside the motion gate"
                else:
                    reason = "Selected inside the motion gate"
            elif tracker.inactive and tracker.had_track_before and candidate["score"] < .65:
                reason = "Below 0.65 confidence required after reset"
            elif tracker.inactive:
                reason = "Another candidate had higher confidence"
            elif gate is not None and gate <= tracker.gate_squared:
                reason = "Another candidate ranked closer to the predicted track"
            elif allowed:
                reason = "Outside the motion gate while another candidate passed"
            elif tracker.missing_before < tracker.maximum_missing:
                reason = "Outside the motion gate before reacquisition is allowed"
            elif candidate["score"] < .65:
                reason = "Outside the motion gate and below 0.65 for reacquisition"
            else:
                reason = "Another reacquisition candidate had higher confidence"
            decisions.append({
                **candidate, "reason": reason,
                "gate_squared": round(gate, 3) if gate is not None else None,
            })
        frames.append({
            "candidates": decisions, "selected": point.source_candidate,
            "offline": row.get("linked"), "reset": point.state == "LOST" and not tracker.inactive,
            "camera_translation": list(translation),
        })
    for row, point in zip(frames, tracker.interpolate_short_gaps()):
        row.update(state=point.state, center=list(map(float, point.center)) if point.state != "LOST" else None)
    return frames


def center(box):
    x, y, width, height = box
    return (x + width / 2, y + height / 2)


def evaluate(frames, labels, tolerance):
    """Score exact reviewed frames. Unknown frames break continuity and censor gaps."""
    output = {name: Counter() for name in ("raw", "kalman", "offline")}
    errors = {name: [] for name in output}
    classes = Counter()
    breakdown = []
    visible = correct_track = correct_inferred = top5 = 0
    delays, gap, longest_gap, reacquisition_gap = [], 0, 0, None
    tracked_before = False
    for index, frame in enumerate(frames):
        label = labels.get(index)
        classification = "unreviewed"
        if not label or label["state"] == "uncertain":
            tracked_before, gap, reacquisition_gap = False, 0, None
            if label:
                classification = "invisible_or_ambiguous"
                classes[classification] += 1
            breakdown.append(classification)
            continue
        truth = center(label["box"]) if label["state"] == "visible" else None
        visible += truth is not None
        candidates = frame["candidates"]
        selected = next((c for c in candidates if c["id"] == frame["selected"]), None)
        for name, predicted in zip(output, (candidates[0] if candidates else None, selected, frame["offline"])):
            error = dist(predicted["center"], truth) if predicted and truth is not None else None
            correct = error is not None and error <= tolerance
            output[name]["tp"] += int(correct)
            output[name]["fp"] += int(predicted is not None and not correct)
            output[name]["fn"] += int(truth is not None and not correct)
            if correct:
                errors[name].append(error)
        available = truth is not None and any(dist(c["center"], truth) <= tolerance for c in candidates)
        top5 += int(available)
        selected_correct = truth is not None and selected is not None and dist(selected["center"], truth) <= tolerance
        path_correct = truth is not None and frame["center"] is not None and dist(frame["center"], truth) <= tolerance
        correct_track += int(path_correct)
        correct_inferred += int(path_correct and frame["state"] != "OBSERVED")
        if truth is None:
            classification = "invisible_or_ambiguous"
        elif selected_correct and path_correct:
            classification = "correct_observation"
        elif not available:
            classification = "no_correct_candidate"
        elif selected_correct or (tracked_before and selected is None):
            classification = "track_lost_after_correct_selection"
        else:
            classification = "association_rejected_or_misranked"
        classes[classification] += 1
        breakdown.append(classification)
        gap = gap + 1 if truth is not None and frame["state"] == "LOST" else 0
        longest_gap = max(longest_gap, gap)
        if truth is None:
            if tracked_before:
                reacquisition_gap = 0
        elif selected_correct and path_correct:
            if reacquisition_gap is not None and reacquisition_gap > 0:
                delays.append(reacquisition_gap)
            tracked_before, reacquisition_gap = True, None
        elif tracked_before:
            reacquisition_gap = (reacquisition_gap or 0) + 1

    def ratio(num, den):
        return num / den if den else None

    for name, counts in output.items():
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        output[name] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": ratio(tp, tp+fp), "recall": ratio(tp, tp+fn), "f1": ratio(2*tp, 2*tp+fp+fn),
            "mean_center_error_px": mean(errors[name]) if errors[name] else None,
        }
    return {
        "visible": visible, "scorable": sum(label["state"] != "uncertain" for label in labels.values()),
        "methods": output, "top1_recall": output["raw"]["recall"], "top5_recall": ratio(top5, visible),
        "correct_track_coverage": ratio(correct_track, visible), "correct_inferred_frames": correct_inferred,
        "longest_visible_lost_frames": longest_gap, "reacquisition_delays_visible_frames": delays,
        "wrong_associations": output["kalman"]["fp"], "oracle_classes": classes,
        "frame_classes": breakdown,
    }
