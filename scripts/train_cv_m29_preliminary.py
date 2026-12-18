"""Preliminary clip-disjoint M29 training for the unchanged M26 detector.

This is intentionally not a cross-match generalization experiment.  It uses
every eligible human-reviewed row exactly once in a train or validation role,
never turns a Gemini proposal into a label, and keeps complete clip units out
of the training partition.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.serving.cv import digest
from src.vision.intelligent23.inputs import write
from src.vision.temporal26.model import ARCHITECTURE, build_model
from src.vision.temporal26.sampling import temporal_stack
from src.vision.temporal26.supervision import targets
from scripts.train_cv_m26_development import loss


M27 = Path("outputs/m27/temporal_human_only_v1.json")
M28 = Path("outputs/m28/youtube_v1/m28_youtube_60.json")
M28_REVISIONS = Path("outputs/m28/youtube_v1/human_revisions.json")
INITIAL = Path("outputs/m22/pretrained/resnet18-f37072fd.pth")
OUTPUT = Path("outputs/m29/preliminary_clip_disjoint_v1")
OUTPUT_HW = (96, 160)
SEED = 20261129
VALIDATION_CLIPS = frozenset({"m28_youtube_02_03_02_16", "m28_youtube_04_24_04_43"})
THRESHOLD = 0.25
TOLERANCE_PX = 8.0


def _read(path: Path): return json.loads(path.read_text())


def _m28_rows():
    batch = _read(M28); revisions = {row["task_id"]: row for row in _read(M28_REVISIONS)}
    rows = []
    for frame in batch["frames"]:
        decision = revisions.get(frame["frame_id"])
        if decision is None or decision["state"] == "uncertain":
            continue
        if decision["state"] == "visible" and not decision.get("bbox"):
            raise ValueError("Visible M28 human decision is missing a box")
        if decision["state"] != "visible" and decision.get("bbox") is not None:
            raise ValueError("Non-visible M28 human decision carries a box")
        rows.append({"dataset": "m28_latest_human_revision", "recording_id": frame["recording_id"], "frame": frame["frame"],
                     "timestamp": frame["timestamp"], "path": frame["image"], "image_sha256": frame["image_sha256"],
                     "state": decision["state"], "bbox": decision.get("bbox"), "width": frame["width"], "height": frame["height"],
                     "temporal_context": frame["context"], "match_group": frame["original_match_group"],
                     "match_identity_status": "unknown", "eligible_for_training": True,
                     "origin": "completed_human_m28_revision", "gemini_is_label": False})
    return rows


def load_rows():
    data = _read(M27)
    if data.get("policy", {}).get("proposals_are_targets") or data.get("policy", {}).get("weak_labels_are_targets"):
        raise ValueError("M27 export policy would admit non-human targets")
    m27 = [dict(row, gemini_is_label=False) for row in data["rows"]
           if row.get("eligible_for_training") and row["state"] in {"visible", "not_visible"}]
    rows = m27 + _m28_rows()
    if len(rows) != 315:
        raise ValueError(f"Expected the audited 315 eligible human rows, found {len(rows)}")
    if any(row["recording_id"] == "giroud" or row["gemini_is_label"] for row in rows):
        raise ValueError("Protected or non-human label found")
    for row in rows:
        context = row.get("temporal_context", [])
        frames=[entry.get("frame") for entry in context]
        if len(context) != 3 or frames[-1] != row["frame"] or frames != sorted(frames) or any(frame > row["frame"] for frame in frames):
            raise ValueError("Row lacks ordered past-only t-2,t-1,t context")
        for entry in context:
            if not Path(entry["path"]).exists(): raise ValueError("Missing temporal input " + entry["path"])
    return data, rows


def split_rows(rows):
    """Use complete clip IDs so a temporal stack can never cross partitions."""
    validation = [row for row in rows if row["recording_id"] in VALIDATION_CLIPS]
    training = [row for row in rows if row["recording_id"] not in VALIDATION_CLIPS]
    if not validation or not training: raise ValueError("Empty preliminary partition")
    train_clips = {row["recording_id"] for row in training}; val_clips = {row["recording_id"] for row in validation}
    if train_clips & val_clips: raise ValueError("Clip-disjoint split failed")
    train_inputs = {(row["recording_id"], entry["frame"]) for row in training for entry in row["temporal_context"]}
    val_inputs = {(row["recording_id"], entry["frame"]) for row in validation for entry in row["temporal_context"]}
    if train_inputs & val_inputs: raise ValueError("Temporal input window overlap across partitions")
    return training, validation, {"kind": "clip-disjoint-preliminary", "validation_recording_ids": sorted(val_clips),
                                  "training_recording_ids": sorted(train_clips), "shared_recording_ids": [],
                                  "shared_temporal_input_frames": 0, "independent_match_evaluation": False}


def _augment(images):
    """Training-only broadcast robustness augmentation, shared over a stack."""
    alpha = random.uniform(.78, 1.22); beta = random.uniform(-24, 24)
    result = [cv2.convertScaleAbs(image, alpha=alpha, beta=beta) for image in images]
    if random.random() < .35:
        kernel = random.choice((3, 5)); result = [cv2.GaussianBlur(image, (kernel, kernel), random.uniform(.2, 1.4)) for image in result]
    if random.random() < .30:
        quality = random.randint(35, 78); result = [cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR) for image in result]
    if random.random() < .18:
        height, width = result[-1].shape[:2]; w=max(8, width//12); h=max(8, height//12); x=random.randrange(0, max(1, width-w)); y=random.randrange(0, max(1, height-h))
        for image in result: image[y:y+h, x:x+w] = 0
    return result


class Rows:
    def __init__(self, rows, *, training): self.rows=rows; self.training=training
    def __len__(self): return len(self.rows)
    def __getitem__(self, index):
        import torch
        row=self.rows[index]; images=[cv2.imread(entry["path"], cv2.IMREAD_COLOR) for entry in row["temporal_context"]]
        if any(image is None for image in images): raise ValueError("Unreadable temporal input")
        if self.training: images=_augment(images)
        h,w=OUTPUT_HW; images=[cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA) for image in images]
        box=None
        if row["state"] == "visible":
            x,y,bw,bh=row["bbox"]; box=[x*w/row["width"],y*h/row["height"],bw*w/row["width"],bh*h/row["height"]]
        target=targets(row["state"],box,OUTPUT_HW)
        return torch.from_numpy(temporal_stack(images)), {key:torch.from_numpy(value) for key,value in target.items()}, row


def _collate(batch):
    import torch
    images=torch.stack([item[0] for item in batch]); target={key:torch.stack([item[1][key] for item in batch]) for key in batch[0][1]}
    return images,target,[item[2] for item in batch]


def _decode(output):
    import torch
    heat=output["heatmap"][0,0].sigmoid(); score,index=torch.max(heat.flatten(),0)
    score=float(score.detach().cpu())
    if score < THRESHOLD:return None,score
    iy,ix=divmod(int(index),heat.shape[1]); offset=output["offset"][0,:,iy,ix].detach().cpu().numpy(); size=np.exp(np.clip(output["size"][0,:,iy,ix].detach().cpu().numpy(),-4,4))
    cx=(ix+float(offset[0]))*4; cy=(iy+float(offset[1]))*4; bw=float(np.clip(size[0]*4,1,OUTPUT_HW[1])); bh=float(np.clip(size[1]*4,1,OUTPUT_HW[0]))
    return {"center":[cx,cy],"bbox":[cx-bw/2,cy-bh/2,bw,bh]},score


def _iou(a,b):
    x=max(a[0],b[0]); y=max(a[1],b[1]); r=min(a[0]+a[2],b[0]+b[2]); q=min(a[1]+a[3],b[1]+b[3]); hit=max(0,r-x)*max(0,q-y); union=a[2]*a[3]+b[2]*b[3]-hit
    return hit/union if union else 0.


def evaluate(model, loader, device):
    import torch
    model.eval(); losses=[]; tp=fp=fn=0; errors=[]; ious=[]; samples=[]; started=time.perf_counter(); frames=0
    with torch.inference_mode():
        for images,target,rows in loader:
            images=images.to(device); target_gpu={key:value.to(device) for key,value in target.items()}; output=model(images); value,_=loss(output,target_gpu); losses.append(float(value.detach().cpu()))
            for index,row in enumerate(rows):
                single={key:value[index:index+1] for key,value in output.items()}; prediction,score=_decode(single); frames+=1
                truth_box=None
                if row["state"] == "visible":
                    x,y,w,h=row["bbox"]; truth_box=[x*OUTPUT_HW[1]/row["width"],y*OUTPUT_HW[0]/row["height"],w*OUTPUT_HW[1]/row["width"],h*OUTPUT_HW[0]/row["height"]]
                    truth_center=[truth_box[0]+truth_box[2]/2,truth_box[1]+truth_box[3]/2]
                    if prediction is not None:
                        error=float(np.linalg.norm(np.asarray(truth_center)-np.asarray(prediction["center"])))
                        if error <= TOLERANCE_PX: tp+=1; errors.append(error); ious.append(_iou(truth_box,prediction["bbox"]))
                        else: fn+=1; fp+=1
                    else: fn+=1
                elif prediction is not None: fp+=1
                samples.append({"row":row,"prediction":prediction,"score":score,"truth_box_model":truth_box})
    seconds=time.perf_counter()-started; precision=tp/(tp+fp) if tp+fp else None; recall=tp/(tp+fn) if tp+fn else None
    return {"mean_loss":float(np.mean(losses)),"tp":tp,"fp":fp,"fn":fn,"precision":precision,"recall":recall,
            "f1":None if precision is None or recall is None or not precision+recall else 2*precision*recall/(precision+recall),
            "mean_center_error_model_px":float(np.mean(errors)) if errors else None,"mean_bbox_iou_for_true_positives":float(np.mean(ious)) if ious else None,
            "threshold":THRESHOLD,"center_tolerance_model_px":TOLERANCE_PX,"inference_frames":frames,"inference_seconds":seconds,
            "inference_fps":frames/seconds if seconds else None,"samples":samples}


def _freeze(model, phase):
    for parameter in model.parameters(): parameter.requires_grad=False
    modules=[model.backbone.conv1,model.lateral,model.refine,model.heatmap,model.offset,model.size]
    if phase == "finetune": modules += [model.backbone.layer3,model.backbone.layer4]
    for module in modules:
        for parameter in module.parameters(): parameter.requires_grad=True


def _video(samples, path):
    writer=None; count=0
    for item in samples:
        row=item["row"]; image=cv2.imread(row["path"],cv2.IMREAD_COLOR)
        if image is None: continue
        image=cv2.resize(image,(960,540),interpolation=cv2.INTER_AREA); sx=960/row["width"]; sy=540/row["height"]
        if row["state"] == "visible":
            x,y,w,h=row["bbox"];cv2.rectangle(image,(round(x*sx),round(y*sy)),(round((x+w)*sx),round((y+h)*sy)),(40,220,40),2)
        pred=item["prediction"]
        if pred:
            x,y,w,h=pred["bbox"]; x*=960/OUTPUT_HW[1];y*=540/OUTPUT_HW[0];w*=960/OUTPUT_HW[1];h*=540/OUTPUT_HW[0]
            cv2.rectangle(image,(round(x),round(y)),(round(x+w),round(y+h)),(230,80,40),2)
        cv2.putText(image,f"{row['recording_id']} frame {row['frame']}  score {item['score']:.3f}",(16,32),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
        if writer is None: writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),2,(960,540))
        writer.write(image); count+=1
    if writer: writer.release()
    if count == 0 or not path.exists() or path.stat().st_size == 0: raise ValueError("Annotated video was not written")
    return {"path":str(path),"frames":count,"fps":2,"truth_color":"green","prediction_color":"blue"}


def _loss_svg(history,path):
    width,height=720,280; values=[entry["train_loss"] for entry in history]+[entry["validation_loss"] for entry in history]; lo=min(values); hi=max(values); span=max(hi-lo,1e-6)
    def line(field,color):
        points=[]
        for index,entry in enumerate(history): points.append(f"{60+index*620/max(1,len(history)-1):.1f},{230-(entry[field]-lo)/span*180:.1f}")
        return f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{" ".join(points)}"/>'
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/><text x="20" y="25" font-size="16">M29 preliminary loss curve</text><line x1="60" y1="230" x2="680" y2="230" stroke="black"/>{line("train_loss","#2474b5")}{line("validation_loss","#c54b34")}<text x="70" y="260" fill="#2474b5">train</text><text x="140" y="260" fill="#c54b34">validation</text></svg>')


def run(*, output=OUTPUT, epochs=6):
    import torch
    from torch.utils.data import DataLoader
    if not 3 <= epochs <= 12: raise ValueError("Use 3–12 bounded preliminary epochs")
    output=Path(output)
    if output.exists(): raise ValueError("Refuse to overwrite a preliminary experiment")
    if not INITIAL.exists() or digest(INITIAL) != "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec": raise ValueError("Pinned ImageNet ResNet-18 weights missing or changed")
    source,rows=load_rows(); training,validation,split=split_rows(rows)
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(4); device="mps" if torch.backends.mps.is_available() else "cpu"
    output.mkdir(parents=True); snapshot={"rows":rows,"all_labels_human_verified":True,"gemini_labels_used":False,"preliminary_only":True,"split":split};write(output/"dataset_snapshot.json",snapshot)
    manifest={"schema_version":"cv-m29-preliminary-clip-disjoint-v1","architecture":ARCHITECTURE,"initial_checkpoint_sha256":digest(INITIAL),"pretrained_resnet18_verified":True,"device":device,"input_hw":list(OUTPUT_HW),"eligible_rows":len(rows),"training_rows":len(training),"validation_rows":len(validation),"split":split,"human_only":True,"gemini_pseudo_labels_used":False,"independent_generalization":False,"source_m27_export_sha256":digest(M27),"source_m28_manifest_sha256":digest(M28),"dataset_snapshot_sha256":digest(output/"dataset_snapshot.json")};write(output/"manifest.json",manifest)
    train_loader=DataLoader(Rows(training,training=True),batch_size=4,shuffle=True,num_workers=0,collate_fn=_collate,generator=torch.Generator().manual_seed(SEED)); val_loader=DataLoader(Rows(validation,training=False),batch_size=1,shuffle=False,num_workers=0,collate_fn=_collate)
    model=build_model(INITIAL).to(device); history=[]; best=None; patience=0; started=time.perf_counter()
    for epoch in range(1,epochs+1):
        phase="frozen_backbone" if epoch <= 2 else "finetune_later_resnet"
        _freeze(model,phase); trainable=[p for p in model.parameters() if p.requires_grad]; lr=5e-4 if phase=="frozen_backbone" else 1e-4; optimizer=torch.optim.AdamW(trainable,lr=lr,weight_decay=5e-4)
        model.train(); train_losses=[]
        for images,target,_ in train_loader:
            images=images.to(device); target={key:value.to(device) for key,value in target.items()};optimizer.zero_grad(set_to_none=True); value,_=loss(model(images),target);value.backward();torch.nn.utils.clip_grad_norm_(trainable,5.);optimizer.step();train_losses.append(float(value.detach().cpu()))
        metrics=evaluate(model,val_loader,device); entry={"epoch":epoch,"phase":phase,"learning_rate":lr,"train_loss":float(np.mean(train_losses)),"validation_loss":metrics["mean_loss"],"validation_metrics":{key:value for key,value in metrics.items() if key!="samples"}};history.append(entry);write(output/"history.json",history)
        if best is None or metrics["mean_loss"] < best["validation_loss"]:
            patience=0;best={"epoch":epoch,"validation_loss":metrics["mean_loss"],"metrics":metrics};torch.save({"architecture":ARCHITECTURE,"model":{key:value.detach().cpu() for key,value in model.state_dict().items()},"manifest_sha256":digest(output/"manifest.json"),"history":history,"preliminary_only":True,"promotion":"forbidden"},output/"best.pt")
        else:
            patience+=1
            if patience >= 2: break
    _loss_svg(history,output/"loss_curve.svg")
    state=torch.load(output/"best.pt",map_location=device,weights_only=True);model.load_state_dict(state["model"],strict=True); final=evaluate(model,val_loader,device); video=_video(final.pop("samples"),output/"validation_annotated.mp4")
    result={"checkpoint":str(output/"best.pt"),"checkpoint_sha256":digest(output/"best.pt"),"history":history,"best_epoch":best["epoch"],"selected_validation_loss":best["validation_loss"],"validation":final,"annotated_video":video,"loss_curve":str(output/"loss_curve.svg"),"seconds":time.perf_counter()-started,"interpretation":"Preliminary clip-disjoint validation only. Clip units and temporal input windows are disjoint, but source-match identity is not independently established; this is not generalization performance and the checkpoint is not promoted."};write(output/"result.json",result);return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,default=OUTPUT);parser.add_argument("--epochs",type=int,default=6);args=parser.parse_args();print(json.dumps(run(output=args.output,epochs=args.epochs),indent=2))
