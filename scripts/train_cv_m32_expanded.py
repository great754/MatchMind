"""M32 human-only 960x540 training for the unchanged M26 detector.

This is deliberately an offline experiment runner.  It combines only durable
human decisions, keeps complete clip IDs out of the opposite partition, and
never turns a Gemini proposal into a target.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.train_cv_m29_preliminary import INITIAL, SEED, _m28_rows, _read
from scripts.train_cv_m30_highres import HumanRows, collate, configure, digest, evaluate, loss, render
from src.vision.intelligent23.inputs import write
from src.vision.temporal26.model import ARCHITECTURE, build_model


M27 = Path("outputs/m27/temporal_human_only_v1.json")
M31 = Path("outputs/m31/large_v1/m31_large_1000.json")
M31_REVISIONS = Path("outputs/m31/large_v1/human_revisions.json")
M30_CHECKPOINT = Path("outputs/m30/full_960_v1/best.pt")
SIZE = (960, 540)
VALIDATION_CLIPS = frozenset({"m28_youtube_02_03_02_16", "m28_youtube_04_24_04_43"})


def _m31_rows():
    manifest = _read(M31)
    latest = {row["task_id"]: row for row in _read(M31_REVISIONS)}
    rows = []
    for frame in manifest["frames"]:
        decision = latest.get(frame["frame_id"])
        # M31 annotations are trusted only after the reviewer made a definite
        # visibility decision. Gemini's accepted/rejected state is provenance,
        # never a target source.
        if decision is None or decision["state"] == "uncertain":
            continue
        if frame.get("shot_type") != "broadcast_gameplay":
            raise ValueError("M31 non-broadcast frame entered the review training export")
        if decision["state"] == "visible" and not decision.get("bbox"):
            raise ValueError("M31 visible human decision is missing a box")
        if decision["state"] != "visible" and decision.get("bbox") is not None:
            raise ValueError("M31 non-visible human decision carries a box")
        rows.append({
            "dataset": "m31_human_revision", "recording_id": frame["recording_id"],
            "frame": frame["frame"], "timestamp": frame["timestamp"],
            "path": frame["image"], "image_sha256": frame["image_sha256"],
            "state": decision["state"], "bbox": decision.get("bbox"),
            "width": frame["width"], "height": frame["height"],
            "temporal_context": frame["context"], "match_group": frame["original_match_group"],
            "match_identity_status": "confirmed" if frame["match_identity_confirmed"] else "unconfirmed",
            "eligible_for_training": True, "origin": "completed_human_m31_revision",
            "gemini_is_label": False,
        })
    return rows


def _candidate_rows():
    m27 = _read(M27)
    if m27.get("policy", {}).get("proposals_are_targets") or m27.get("policy", {}).get("weak_labels_are_targets"):
        raise ValueError("M27 policy would admit non-human targets")
    prior = [dict(row, gemini_is_label=False) for row in m27["rows"]
             if row.get("eligible_for_training") and row["state"] in {"visible", "not_visible"}]
    return prior + _m28_rows() + _m31_rows()


def load_rows():
    candidates = _candidate_rows()
    repeated = Counter((row["recording_id"], row["frame"]) for row in candidates)
    # Different JPEG cache encodings can produce different hashes for the same
    # source frame. Do not choose between conflicting human decisions silently:
    # preserve both source records and exclude the complete duplicate group.
    rows = [row for row in candidates if repeated[(row["recording_id"], row["frame"])] == 1]
    if any(row["recording_id"] == "giroud" or row["gemini_is_label"] for row in rows):
        raise ValueError("Protected Giroud or Gemini label found")
    for row in rows:
        frames = [entry.get("frame") for entry in row["temporal_context"]]
        if len(frames) != 3 or frames != sorted(frames) or frames[-1] != row["frame"]:
            raise ValueError("M32 requires ordered past-only t-2,t-1,t context")
        if any(not Path(entry["path"]).is_file() for entry in row["temporal_context"]):
            raise ValueError("M32 temporal input is unavailable")
    return rows


def split_rows(rows):
    validation = [row for row in rows if row["recording_id"] in VALIDATION_CLIPS]
    training = [row for row in rows if row["recording_id"] not in VALIDATION_CLIPS]
    train_inputs = {(row["recording_id"], item["frame"]) for row in training for item in row["temporal_context"]}
    val_inputs = {(row["recording_id"], item["frame"]) for row in validation for item in row["temporal_context"]}
    if not validation or not training or train_inputs & val_inputs:
        raise ValueError("M32 clip-disjoint temporal partition failed")
    return training, validation, {
        "kind": "clip-disjoint-preliminary", "validation_recording_ids": sorted(VALIDATION_CLIPS),
        "shared_temporal_input_frames": 0, "independent_match_evaluation": False,
    }


def audit(output: Path):
    candidates = _candidate_rows(); rows = load_rows(); training, validation, split = split_rows(rows)
    source_ids = Counter((row["recording_id"], row["frame"]) for row in candidates)
    duplicate_groups = sum(count > 1 for count in source_ids.values())
    withheld = sum(count for count in source_ids.values() if count > 1)
    image_hashes = [row["image_sha256"] for row in rows]
    result = {
        "schema_version": "cv-m32-human-data-audit-v1", "human_annotation_records_before_deduplication": len(candidates),
        "eligible_human_rows": len(rows),
        "by_dataset": dict(Counter(row["dataset"] for row in rows)),
        "by_state": dict(Counter(row["state"] for row in rows)),
        "recordings": sorted({row["recording_id"] for row in rows}),
        "source_match_groups": sorted({row["match_group"] for row in rows}),
        "exact_duplicate_images": len(image_hashes) - len(set(image_hashes)),
        "duplicate_source_frame_groups_withheld": duplicate_groups,
        "human_records_withheld_for_conflicting_duplicate_source_frames": withheld,
        "exact_duplicate_recording_frames_after_exclusion": len(rows) - len({(r["recording_id"], r["frame"]) for r in rows}),
        "training_rows": len(training), "validation_rows": len(validation), "split": split,
        "gemini_labels_used": False, "giroud_rows": 0,
        "limitations": "Clip-disjoint only. Several clips have unconfirmed original-match identity, so this is not independent match-disjoint generalization.",
    }
    result["passed"] = not result["exact_duplicate_images"] and not result["exact_duplicate_recording_frames_after_exclusion"]
    write(output, result)
    if not result["passed"]:
        raise ValueError("M32 data audit failed")
    return result


def _curve(history, path):
    values = [item["train_loss"] for item in history] + [item["validation"]["loss"] for item in history]
    lo, hi = min(values), max(values); span = max(hi - lo, 1e-8)
    def poly(key, color):
        points = " ".join(f"{55+i*650/max(1,len(history)-1):.1f},{225-(item[key] if key == 'train_loss' else item['validation']['loss']-lo)/span*170:.1f}" for i,item in enumerate(history))
        return f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{points}"/>'
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="280"><rect width="100%" height="100%" fill="white"/><text x="20" y="25">M32 loss curves</text><line x1="55" y1="225" x2="705" y2="225" stroke="black"/>{poly("train_loss", "#2474b5")}{poly("validation", "#c54b34")}</svg>')


def run(*, output: Path, initialization: str, epochs: int, overfit: bool = False):
    import torch
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from torch.utils.data import DataLoader
    if not 1 <= epochs <= 100:
        raise ValueError("M32 permits 1–100 epochs")
    if output.exists():
        raise ValueError("M32 output is immutable; choose a fresh path")
    if digest(INITIAL) != "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec":
        raise ValueError("Pinned ImageNet ResNet-18 initialization changed")
    rows = load_rows(); training, validation, split = split_rows(rows)
    if overfit:
        # This checks coordinate/target/decode plumbing, rather than claiming
        # that the difficult smallest-ball distribution is solved. Include
        # both the new M31 work and legacy labels, prioritising boxes that
        # remain resolvable at stride four.
        visible = [row for row in training if row["state"] == "visible"]
        ranked = lambda values: sorted(values, key=lambda row: row["bbox"][2] * row["bbox"][3], reverse=True)
        new = ranked([row for row in visible if row["dataset"] == "m31_human_revision"])[:8]
        legacy = ranked([row for row in visible if row["dataset"] != "m31_human_revision"])[:8]
        training = new + legacy
        if len(training) != 16:
            raise ValueError("M32 overfit gate needs eight M31 and eight legacy visible rows")
        validation = training
        split = {"kind": "16-human-visible-overfit-gate-large-boxes", "new_m31_rows": 8, "legacy_rows": 8, "independent_match_evaluation": False}
    if initialization not in {"imagenet", "m30_960"}:
        raise ValueError("initialization must be imagenet or m30_960")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    output.mkdir(parents=True)
    audit_path = output / "data_audit.json"; audit(audit_path)
    manifest = {"schema_version": "cv-m32-expanded-human-only-v1", "architecture": ARCHITECTURE,
                "resolution": list(SIZE), "device": device, "initialization": initialization,
                "pretrained_resnet18_verified": True, "eligible_human_rows": len(rows),
                "training_rows": len(training), "validation_rows": len(validation), "split": split,
                "gemini_labels_used": False, "giroud_protected": True, "promotion": "forbidden"}
    write(output / "manifest.json", manifest)
    model = build_model(INITIAL)
    if initialization == "m30_960":
        state = torch.load(M30_CHECKPOINT, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        manifest["m30_checkpoint_sha256"] = digest(M30_CHECKPOINT); write(output / "manifest.json", manifest)
    model = model.to(device)
    batch = 1
    train_loader = DataLoader(HumanRows(training, SIZE, True), batch_size=batch, shuffle=True, num_workers=0, collate_fn=collate, generator=torch.Generator().manual_seed(SEED))
    validation_loader = DataLoader(HumanRows(validation, SIZE, False), batch_size=1, shuffle=False, num_workers=0, collate_fn=collate)
    history=[]; best=None; stale=0; started=time.perf_counter(); optimizer=None; scheduler=None
    for epoch in range(1, epochs + 1):
        phase = "frozen" if epoch <= 4 else "finetune"
        params = configure(model, phase)
        if optimizer is None or epoch == 7:
            optimizer = torch.optim.AdamW(params, lr=4e-4 if phase == "frozen" else 8e-5, weight_decay=5e-4)
            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=.5, patience=4)
        model.train(); losses=[]
        for images, target, _, _ in train_loader:
            images=images.to(device); target={key:value.to(device) for key,value in target.items()}
            optimizer.zero_grad(set_to_none=True); value,_=loss(model(images), target); value.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0); optimizer.step(); losses.append(float(value.detach().cpu()))
        metric = evaluate(model, validation_loader, device, SIZE)
        score = metric["f1"] if metric["f1"] is not None else -1.
        scheduler.step(score)
        entry={"epoch":epoch,"phase":phase,"learning_rate":optimizer.param_groups[0]["lr"],"train_loss":float(np.mean(losses)),"validation":{key:value for key,value in metric.items() if key!="samples"}}
        history.append(entry); write(output / "history.json", history)
        rank=(score, metric["mean_iou"] if metric["mean_iou"] is not None else -1., -metric["loss"])
        if best is None or rank > best["rank"]:
            best={"rank":rank,"epoch":epoch}; stale=0
            torch.save({"architecture":ARCHITECTURE,"model":{key:value.detach().cpu() for key,value in model.state_dict().items()},"manifest_sha256":digest(output / "manifest.json"),"history":history,"promotion":"forbidden"}, output / "best.pt")
        else:
            stale += 1
        if not overfit and epoch >= 24 and stale >= 12:
            break
    state=torch.load(output / "best.pt",map_location=device,weights_only=True); model.load_state_dict(state["model"])
    metric=evaluate(model,validation_loader,device,SIZE); video=render(metric.pop("samples"),output / "annotated_validation.mp4"); _curve(history, output / "loss_curve.svg")
    result={"checkpoint":str(output / "best.pt"),"checkpoint_sha256":digest(output / "best.pt"),"selected_epoch":best["epoch"],"selected_by":"F1, then IoU, then validation loss","metrics":metric,"history":history,"loss_curve":str(output / "loss_curve.svg"),"video":video,"seconds":time.perf_counter()-started,"interpretation":"overfit gate" if overfit else "preliminary clip-disjoint result; no independent match generalization or serving promotion"}
    write(output / "result.json",result); return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("action",choices=("audit","train")); parser.add_argument("--output",type=Path,required=True); parser.add_argument("--initialization",default="imagenet"); parser.add_argument("--epochs",type=int,default=60); parser.add_argument("--overfit",action="store_true"); args=parser.parse_args()
    value=audit(args.output) if args.action == "audit" else run(output=args.output,initialization=args.initialization,epochs=args.epochs,overfit=args.overfit)
    print(json.dumps(value,indent=2))
