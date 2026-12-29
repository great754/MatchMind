"""Audit all retained ball-label sources before M29 training.

Human annotations remain authoritative.  Gemini proposals are measured here
but cannot become targets merely because a proposal exists.
"""
from __future__ import annotations

from collections import Counter
import math


def _latest(revisions: list[dict]) -> dict[str, dict]:
    return {row["task_id"]: row for row in revisions}


def _valid_box(box, width, height) -> bool:
    return (isinstance(box, list) and len(box) == 4 and
            all(isinstance(value, (int, float)) and math.isfinite(value) for value in box) and
            box[0] >= 0 and box[1] >= 0 and box[2] > 0 and box[3] > 0 and
            box[0] + box[2] <= width and box[1] + box[3] <= height)


def _batch_humans(batch: dict, revisions: list[dict], name: str) -> tuple[list[dict], list[str]]:
    by_id = {row["frame_id"]: row for row in batch["frames"]}
    errors: list[str] = []
    rows: list[dict] = []
    for task_id, decision in _latest(revisions).items():
        frame = by_id.get(task_id)
        if frame is None:
            errors.append(f"{name}: human revision references unknown frame {task_id}")
            continue
        context = frame.get("context", [])
        if len(context) != 3 or [entry.get("frame") for entry in context] != [frame["frame"] - 2, frame["frame"] - 1, frame["frame"]]:
            errors.append(f"{name}: {task_id} lacks exact past-only t-2,t-1,t context")
        state = decision.get("state")
        if state not in {"visible", "not_visible", "uncertain"}:
            errors.append(f"{name}: {task_id} has invalid state")
        if state == "visible" and not _valid_box(decision.get("bbox"), frame["width"], frame["height"]):
            errors.append(f"{name}: {task_id} has invalid visible box")
        if state != "visible" and decision.get("bbox") is not None:
            errors.append(f"{name}: {task_id} has a box for non-visible state")
        rows.append({"state": state, "recording_id": frame["recording_id"],
                     "match_group": frame.get("original_match_group", "unknown"),
                     "match_identity_confirmed": bool(frame.get("match_identity_confirmed", False)),
                     "accepted_proposal": decision.get("accepted_proposal"), "source": name})
    return rows, errors


def audit(*, prior_human_counts: dict, prior_identified_match_groups: list[str],
          m27_batch: dict, m27_revisions: list[dict], m28_batch: dict, m28_revisions: list[dict]) -> dict:
    """Return an evidence-only M29 readiness result.

    ``prior_human_counts`` is the audited M22/M25 inventory excluding the five
    early M27 decisions included in the historical M27 snapshot.  This makes
    the current M27/M28 latest-decision counts replace, rather than double
    count, earlier revisions.
    """
    m27_rows, m27_errors = _batch_humans(m27_batch, m27_revisions, "m27")
    m28_rows, m28_errors = _batch_humans(m28_batch, m28_revisions, "m28")
    rows = m27_rows + m28_rows
    states = Counter(row["state"] for row in rows)
    total = {state: int(prior_human_counts.get(state, 0)) + states[state]
             for state in ("visible", "not_visible", "uncertain")}
    human_frames = sum(total.values())
    eligible = human_frames - total["uncertain"]
    raw_gemini = sum(sum(proposal.get("source_pipeline", "").startswith("Gemini")
                         for proposal in frame.get("proposals", []))
                     for frame in m28_batch["frames"])
    # A reviewer may accept a proposal, but that produces a human decision and
    # must not be relabelled as an automatically accepted pseudo-label.
    human_assisted = sum(bool(row["accepted_proposal"]) for row in rows)
    accepted_pseudo = 0
    identified = sorted(set(prior_identified_match_groups))
    blockers = []
    if len(identified) < 3:
        blockers.append("fewer than three independently identified original matches; match-disjoint train/validation/test is impossible")
    if len(identified) < 10:
        blockers.append("fewer than the M28 target of ten independently identified original matches")
    if human_frames < 500:
        blockers.append(f"only {human_frames} human-reviewed frames; {500-human_frames} more are required for the 500-frame target")
    if accepted_pseudo == 0:
        blockers.append("no quality-controlled Gemini pseudo-label set exists for the required second configuration; raw proposals remain excluded")
    # Zero is the desired current value: raw Gemini output must remain separate.
    quality_errors = m27_errors + m28_errors
    if quality_errors:
        blockers.append("human annotation or temporal-context integrity check failed")
    return {
        "schema_version": "cv-m29-readiness-audit-v1",
        "human_authoritative": {"total": human_frames, "eligible_for_training": eligible, **total,
                                  "sources": {"prior_m22_m25": sum(prior_human_counts.values()), "m27_latest": len(m27_rows), "m28_latest": len(m28_rows)}},
        "gemini_pseudo_labels": {"raw_m28_proposals": raw_gemini, "human_decisions_assisted_by_a_proposal": human_assisted,
                                  "accepted_as_training_targets": accepted_pseudo,
                                  "policy": "raw Gemini proposals remain review aids and are excluded from both M29 configurations"},
        "source_diversity": {"identified_original_match_groups": identified,
                               "identified_original_match_count": len(identified),
                               "m27_m28_match_identity_confirmed": any(row["match_identity_confirmed"] for row in rows)},
        "temporal_context": {"m27_latest_human_rows": len(m27_rows), "m28_latest_human_rows": len(m28_rows),
                             "integrity_errors": quality_errors, "passed": not quality_errors},
        "duplicates": {"exact_duplicate_audit": "The completed M27 full audit found zero exact source-frame and image duplicates. M28 cross-source duplicate comparison remains required before fitting.",
                       "nearby_frame_pairs": "M27's last completed full audit found 122 pairs within two frames; random/adjacent-frame splits are prohibited."},
        "training": {"started": False, "architecture_changed": False, "checkpoint_selected": False,
                     "status": "blocked" if blockers else "eligible", "blockers": blockers,
                     "required_configurations": ["human-verified only", "human-verified plus quality-controlled Gemini pseudo-labels"]},
    }
