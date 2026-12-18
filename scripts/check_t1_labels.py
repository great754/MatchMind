"""Sparse development checks, isolated from T1 association and inference."""

import json
from math import dist, hypot

from scripts.prepare_t1 import (
    BALL_HASH,
    CHECKPOINT,
    ROOT,
    SIZE,
    build_model,
    decode,
    digest,
    json_value,
)
from scripts.train_cv_m30_highres import HumanRows, iou
from scripts.train_cv_m32_expanded import load_rows, split_rows


def center(box):
    x, y, w, h = box
    return (x + w / 2, y + h / 2)


def tiny_ball(rows):
    import torch

    torch.set_num_threads(4)
    if digest(CHECKPOINT) != BALL_HASH:
        raise ValueError("Unexpected M32 checkpoint")
    model = build_model()
    model.load_state_dict(
        torch.load(CHECKPOINT, weights_only=True, map_location="cpu")["model"]
    )
    model.eval()
    output = []
    with torch.inference_mode():
        for tensor, _, row, mapping in HumanRows(rows, SIZE):
            candidates = decode(model(tensor[None]), SIZE, mapping, threshold=0.15)
            best = candidates[0] if candidates else None
            output.append(
                dict(
                    clip=row["recording_id"],
                    frame=row["frame"],
                    width=row["bbox"][2],
                    center_error=dist(best["center"], center(row["bbox"]))
                    if best
                    else None,
                    iou=iou(best["bbox"], row["bbox"]) if best else 0.0,
                )
            )
    return output


def check():
    train, validation, _ = split_rows(load_rows())
    annotated = [r for r in train if r["recording_id"] == "test_match"]
    frames = json.loads((ROOT / "tracks.json").read_text())["frames"]
    reviewed = [r for r in annotated if frames[r["frame"]]["eligible"]]
    visible = [r for r in reviewed if r["bbox"]]
    correct = observed = 0
    for r in reviewed:
        hit = frames[r["frame"]]["ball"]
        if hit:
            observed += 1
            if r["bbox"] and dist(center(r["bbox"]), hit["center"]) <= 0.01 * hypot(
                r["width"], r["height"]
            ):
                correct += 1
    result = dict(
        sample="sparse M32 training labels only",
        total=len(annotated),
        eligible=len(reviewed),
        visible=len(visible),
        observed=observed,
        correct=correct,
    )
    for name, rows in [("training", train), ("validation", validation)]:
        sample = [r for r in rows if r["bbox"] and 8.5 <= r["bbox"][2] < 9.5]
        result[name + "_nine_pixel"] = tiny_ball(sample) if sample else []
    text = json.dumps(json_value(result), indent=2, allow_nan=False)
    (ROOT / "development_check.json").write_text(text)
    print(text)


if __name__ == "__main__":
    check()
