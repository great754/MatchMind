"""Write the M29 readiness audit; never start training as a side effect."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.vision.dataset29 import audit


def read(path: Path):
    return json.loads(path.read_text())


def run(output=Path("outputs/m29/readiness_audit_v1.json")):
    m27_report = read(Path("outputs/m27/audit_v1.json"))
    m27_batch = read(Path("outputs/m27/youtube_v1/m27_youtube_48.json"))
    m27_revisions = read(Path("outputs/m27/youtube_v1/human_revisions.json"))
    # The M27 full audit already includes the current latest M27 revisions.
    # Subtract their *current* state distribution before adding them through
    # the M29 unified reader; this works for a fresh or an older audit output.
    latest = {row["task_id"]: row for row in m27_revisions}
    current = Counter(row["state"] for row in latest.values())
    prior = {"visible": m27_report["visible_ball_frames"] - current["visible"],
             "not_visible": m27_report["confirmed_not_visible_frames"] - current["not_visible"],
             "uncertain": m27_report["uncertain_frames"] - current["uncertain"]}
    report = audit(
        prior_human_counts=prior,
        prior_identified_match_groups=m27_report["independently_identified_match_groups"],
        m27_batch=m27_batch,
        m27_revisions=m27_revisions,
        m28_batch=read(Path("outputs/m28/youtube_v1/m28_youtube_60.json")),
        m28_revisions=read(Path("outputs/m28/youtube_v1/human_revisions.json")),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
