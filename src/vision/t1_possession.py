"""Adapt anonymous T1 tracks to the SoccerTrack possession and transfer pipeline."""

from itertools import groupby

import numpy as np
import pandas as pd

from src.analytics.config import AnalyticsConfig
from src.analytics.motion import calculate_motion
from src.analytics.passes import detect_passes
from src.analytics.pipeline import team_possession_summary
from src.analytics.possession import attribute_possession, detect_possession
from src.analytics.shot_evidence import ShotOptions
from src.analytics.shots import detect_shots
from src.vision.t1_carrier import carrier_display
from src.vision.t1_contacts import refine
from src.vision.t1_evidence import contact_hit, prepare_contacts, side
from src.vision.t1_finish import extend_finishes
from src.vision.t1_goal import extract, refine_shots
from src.vision.t1_identity import number_participants
from src.vision.t1_teams import TEAMS

# SoccerTrack's summary expects these keys. They are anonymous here and
# make no assertion about attack direction, match identity or home side.
SIDES = dict(zip(TEAMS, ("left", "right"), strict=True))


def project(h, point):
    x, y, z = h @ [*point, 1.0]
    if z <= 1e-7 or not np.isfinite([x, y, z]).all():
        return np.nan, np.nan
    return x / z, y / z


def _current_player(frame, row, tracks):
    """Display only present-frame evidence. Never carry over a past owner."""
    if not frame["eligible"] or frame.get("penalty_mark"):
        return None
    if row["state"] in ("controlled", "candidate"):
        direct = row["state"] == "controlled"
        key = row["possessing_player_id"] if direct else row["candidate_player_id"]
        pid, team = tracks[int(key)]
        basis = "control" if direct else "candidate"
    elif row["state"] == "unknown":
        estimate = frame.get("ball_estimate")
        if (
            not estimate
            or estimate.get("carrier_search")
            or estimate.get("basis")
            not in (
                "carrier",
                "screened",
                "proximity",
                "possession",
            )
        ):
            return None
        pid = estimate.get("player_id")
        team = next((side(p) for p in frame["players"] if p["id"] == pid), None)
        basis = "occlusion"
    else:
        return None
    if team not in SIDES or not any(
        p["id"] == pid and side(p) == team for p in frame["players"]
    ):
        return None
    return {"player_id": pid, "team": team, "basis": basis}


def _clip_stats(possession, transfers, motion, config, tracks):
    # Clip-local kit IDs do not tell us which goal either team attacks.
    shots = detect_shots(
        possession, motion, config, ShotOptions(direction_mode="velocity_only")
    )
    events = []
    for t in transfers.itertuples():
        if t.outcome not in ("completed", "intercepted"):
            continue
        sender, team = tracks[int(t.sender_id)]
        receiver, _ = tracks[int(t.receiver_id)]
        events.append(
            {
                "kind": t.outcome,
                "start": int(t.start_frame),
                "end": int(t.end_frame),
                "team": team,
                "player_id": sender,
                "receiver_id": receiver,
                **(
                    {"ground_evidence": True}
                    if getattr(t, "ground_evidence", False) is True
                    else {}
                ),
                **({"reception": t.reception} if hasattr(t, "reception") else {}),
                **(
                    {
                        "observed_frames": int(t.observed_frames),
                        "max_gap": int(t.max_gap),
                    }
                    if hasattr(t, "observed_frames")
                    else {}
                ),
            }
        )
    completed = [e for e in events if e["kind"] == "completed"]
    for shot in shots.itertuples():
        # A completed back-pass can look like a fast shot at the keeper.
        if any(
            e["start"] <= shot.start_frame and shot.end_frame <= e["end"]
            for e in completed
        ):
            continue
        shooter, team = (
            (None, None) if pd.isna(shot.shooter_id) else tracks[int(shot.shooter_id)]
        )
        events.append(
            {
                "kind": "shot",
                "start": int(shot.start_frame),
                "end": int(shot.end_frame),
                "team": team,
                "player_id": shooter,
                "receiver_id": None,
            }
        )
    return {
        "events": sorted(events, key=lambda e: e["start"]),
        "unresolved": int((transfers.outcome == "unresolved").sum()),
        "flight_frames": int(np.isfinite(motion.smoothed_speed_mps).sum()),
    }


def apply_possession(result, clip, *, preview=None, visual=None):
    frames = result["frames"]
    for f in frames:
        f.setdefault("proximity_support", f.get("owner"))
        f.pop("shot_view", None)
    config = AnalyticsConfig(fps=clip["fps"])
    video_contacts = "width" in clip and all(
        "box" in p for f in frames for p in f["players"]
    )
    if video_contacts:
        prepare_contacts(frames, clip)
    # A tracker ID can switch kits at a crossing. Keep the two tracks
    # independent for smoothing and control, then restore the displayed ID.
    tracks = sorted(
        {(p["id"], side(p)) for f in frames for p in f["players"] if side(p) in SIDES}
    )
    columns = {key: j for j, key in enumerate(tracks)}
    ids = list(range(len(tracks)))
    positions = np.full((len(frames), len(ids), 2), np.nan)
    ball = np.full((len(frames), 2), np.nan)
    for i, frame in enumerate(frames):
        if not frame["eligible"] or not frame.get("pitch"):
            continue
        h = np.reshape(frame["pitch"]["h"], (3, 3))
        for player in frame["players"]:
            if side(player) in SIDES:
                positions[i, columns[player["id"], side(player)]] = project(
                    h, player["foot"]
                )
        hit = contact_hit(frame)
        if hit:
            ball[i] = project(h, hit["center"])
    velocities = np.full_like(positions, np.nan)
    for j in range(len(ids)):
        motion = calculate_motion(
            positions[:, j],
            config.fps,
            config.player_smoothing_frames,
            config.median_frames,
            config.player_speed_limit_mps,
        )
        positions[:, j] = motion.positions
        velocities[:, j] = motion.velocity
    motion = calculate_motion(
        ball,
        config.fps,
        config.ball_smoothing_frames,
        config.median_frames,
        config.ball_speed_limit_mps,
    )
    possession = detect_possession(
        positions, velocities, ids, [SIDES[team] for _, team in tracks], motion, config
    )
    if video_contacts:
        possession, transfers = refine(
            frames,
            possession,
            columns,
            [SIDES[team] for _, team in tracks],
            config.fps,
            motion.positions,
        )
    else:
        transfers = detect_passes(possession, motion, config)
    stats = _clip_stats(possession, transfers, motion, config, tracks)
    if preview is not None and visual is None:
        visual = extract(preview, clip, frames)
    if visual is not None:
        if len(visual) != len(frames):
            raise ValueError("Visual evidence timeline mismatch")
        for f, row in zip(frames, possession.to_dict("records"), strict=True):
            f["on_ball"] = _current_player(f, row, tracks)
            f["owner"] = (
                f["on_ball"]["player_id"]
                if f["on_ball"] and f["on_ball"]["basis"] == "control"
                else None
            )
        refine_shots(stats, frames, clip, visual)
        if preview is not None:
            extend_finishes(stats, frames, clip, visual, preview)
        contacts = {
            e[k]
            for e in stats["events"]
            if e["kind"] != "shot"
            for k in ("start", "end")
        }
        for event in stats["events"]:
            if event.get("basis") != "visual":
                continue
            # Do not credit the defender under an airborne path with
            # possession. A measured reception always takes precedence.
            for j in range(event["start"] + 1, event["end"] + 1):
                if j in contacts:
                    break
                possession.at[j, "state"] = "shot_flight"
                for col in (
                    "possessing_player_id",
                    "possessing_team",
                    "candidate_player_id",
                ):
                    possession.at[j, col] = None
    summary = team_possession_summary(possession, transfers, config.fps)
    records = possession.to_dict("records")
    attribution = attribute_possession(records, config.fps)
    for f, row, credit in zip(frames, records, attribution, strict=True):
        owner, team = (
            tracks[credit["player_id"]]
            if credit["player_id"] is not None
            else (None, None)
        )
        # Keep historical pixel proximity only for reproducing the frozen
        # ball estimates. A metric possession cannot seed its own evidence.
        f["owner"] = owner if row["state"] == "controlled" else None
        distance = row["nearest_distance_m"]
        f["on_ball"] = _current_player(f, row, tracks)
        f["control"] = {
            "state": row["state"],
            "source": row.get("source") if row["state"] == "controlled" else None,
            "distance_m": round(distance, 2)
            if distance is not None and np.isfinite(distance)
            else None,
            "player_id": owner,
            "team": team,
            "attribution": credit["attribution"],
        }
        carrier_display(f)
    spells = []
    for owner, group in groupby(frames, key=lambda f: f["owner"]):
        if owner is not None:
            events = list(group)
            spells.append([events[0]["frame"], events[-1]["frame"], owner])
    result["summary"].update(
        possession_frames=int((possession.state == "controlled").sum()),
        spells=spells,
        keeper_ids=sorted(
            {p["id"] for f in frames for p in f["players"] if p.get("keeper_team")}
        ),
        clip_stats=stats,
        possession_basis="completed_observable_transfers",
        team_possession={name: summary[side] for name, side in SIDES.items()},
    )
    if "roster" in result["summary"] or any(
        "roster_number" in p for f in frames for p in f["players"]
    ):
        number_participants(result, clip["fps"], clip)
