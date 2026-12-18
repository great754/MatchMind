"""M30 high-resolution, human-only experiments for the unchanged M26 model.

The script fixes M29's direct stretching: every source image is letterboxed,
and boxes are transformed/inverted through that exact mapping.  It is an
offline research runner and cannot register a serving model.
"""
from __future__ import annotations

import argparse, json, math, random, time
from pathlib import Path
import cv2, numpy as np

from src.serving.cv import digest
from src.vision.intelligent23.inputs import write
from src.vision.temporal26.model import ARCHITECTURE, build_model
from src.vision.temporal26.sampling import temporal_stack
from src.vision.temporal26.supervision import targets
from scripts.train_cv_m29_preliminary import INITIAL, SEED, load_rows, split_rows


OUTPUT = Path("outputs/m30")
NATIVE_TOLERANCE_DIAGONAL = .01


def parse_resolution(value: str) -> tuple[int,int]:
    width,height=(int(x) for x in value.lower().split("x"))
    if (width,height) not in {(640,360),(960,540)}: raise ValueError("M30 supports controlled 640x360 or 960x540 experiments")
    return width,height


def letterbox(image: np.ndarray, width: int, height: int):
    """Preserve aspect ratio in a black canvas, returning native->model map."""
    ih,iw=image.shape[:2]; scale=min(width/iw,height/ih); rw,rh=round(iw*scale),round(ih*scale); left=(width-rw)//2; top=(height-rh)//2
    canvas=np.zeros((height,width,3),np.uint8);canvas[top:top+rh,left:left+rw]=cv2.resize(image,(rw,rh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    return canvas,{"scale":scale,"left":left,"top":top,"native_width":iw,"native_height":ih,"width":width,"height":height}


def map_box(box, mapping):
    x,y,w,h=box;s=mapping["scale"];return [x*s+mapping["left"],y*s+mapping["top"],w*s,h*s]


def unmap_box(box, mapping):
    x,y,w,h=box;s=mapping["scale"];return [(x-mapping["left"])/s,(y-mapping["top"])/s,w/s,h/s]


def _augment(images):
    alpha=random.uniform(.82,1.18); beta=random.uniform(-18,18);out=[cv2.convertScaleAbs(x,alpha=alpha,beta=beta) for x in images]
    if random.random()<.3:
        k=random.choice((3,5));out=[cv2.GaussianBlur(x,(k,k),random.uniform(.15,1.1)) for x in out]
    if random.random()<.25:
        q=random.randint(48,85);out=[cv2.imdecode(cv2.imencode('.jpg',x,[cv2.IMWRITE_JPEG_QUALITY,q])[1],cv2.IMREAD_COLOR) for x in out]
    # Never occlude the reviewed ball: random occlusion may be placed only after
    # the positive box has been mapped and rejected if it intersects it.
    return out


class HumanRows:
    def __init__(self, rows, size, training=False):self.rows,self.size,self.training=rows,size,training
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        import torch
        row=self.rows[index];width,height=self.size;raw=[cv2.imread(x["path"],cv2.IMREAD_COLOR) for x in row["temporal_context"]]
        if any(x is None for x in raw):raise ValueError("Unreadable stored temporal input")
        images,mapping=zip(*(letterbox(x,width,height) for x in raw));images=list(images)
        if self.training:images=_augment(images)
        box=map_box(row["bbox"],mapping[-1]) if row["state"]=="visible" else None
        target=targets(row["state"],box,(height,width))
        return torch.from_numpy(temporal_stack(images)),{k:torch.from_numpy(v) for k,v in target.items()},row,mapping[-1]


def collate(batch):
    import torch
    return torch.stack([x[0] for x in batch]),{k:torch.stack([x[1][k] for x in batch]) for k in batch[0][1]},[x[2] for x in batch],[x[3] for x in batch]


def loss(outputs,target):
    """Hard-negative BCE plus correctly channel-normalized box regression."""
    import torch
    from torch.nn import functional as F
    logits=outputs["heatmap"]; heat=target["heatmap"];valid=target["valid"];mask=target["mask"]
    raw=F.binary_cross_entropy_with_logits(logits,heat,reduction="none")*valid
    # A positive-cell multiplier plus a fixed hard-negative budget makes small
    # ball heatmaps compete with confusing boots, socks and pitch texture.
    positive=(heat>.35).float(); pos=(raw*(1+63*positive)).sum()/((valid*(1+63*positive)).sum().clamp_min(1))
    negative=raw*(1-positive); hard=[]
    for item in negative.flatten(1):hard.append(torch.topk(item,k=min(512,item.numel())).values.mean())
    classification=pos+torch.stack(hard).mean()
    denominator=(mask.sum()*2).clamp_min(1.)
    offset=(F.smooth_l1_loss(outputs["offset"],target["offset"],reduction="none")*mask).sum()/denominator
    size=(F.smooth_l1_loss(outputs["size"],target["size"],reduction="none")*mask).sum()/denominator
    total=classification+.35*offset+.8*size
    if not torch.isfinite(total):raise ValueError("non-finite M30 loss")
    return total,{"classification":float(classification.detach().cpu()),"offset":float(offset.detach().cpu()),"size":float(size.detach().cpu())}


def decode(output, size, mapping, top_k=5, threshold=.15):
    import torch
    width,height=size; heat=output["heatmap"][0,0].sigmoid(); pooled=torch.nn.functional.max_pool2d(heat[None,None],3,1,1)[0,0]; heat=heat*(heat==pooled)
    values,indices=torch.topk(heat.flatten(),k=min(top_k,heat.numel()));result=[]
    for score,index in zip(values,indices):
        score=float(score.detach().cpu());
        if score<threshold:continue
        iy,ix=divmod(int(index),heat.shape[1]);offset=output["offset"][0,:,iy,ix].detach().cpu().numpy();wh=np.exp(np.clip(output["size"][0,:,iy,ix].detach().cpu().numpy(),-5,5))*4
        cx=(ix+float(offset[0]))*4;cy=(iy+float(offset[1]))*4;box=[cx-wh[0]/2,cy-wh[1]/2,float(wh[0]),float(wh[1])];native=unmap_box(box,mapping)
        result.append({"score":score,"bbox":native,"center":[native[0]+native[2]/2,native[1]+native[3]/2]})
    return result


def iou(a,b):
    x=max(a[0],b[0]);y=max(a[1],b[1]);r=min(a[0]+a[2],b[0]+b[2]);q=min(a[1]+a[3],b[1]+b[3]);hit=max(0,r-x)*max(0,q-y);u=a[2]*a[3]+b[2]*b[3]-hit;return hit/u if u else 0.


def evaluate(model,loader,device,size,threshold=.15):
    import torch
    model.eval(); tp=fp=fn=0;errors=[];ious=[];topk=0;losses=[];samples=[];started=time.perf_counter()
    with torch.inference_mode():
      for images,target,rows,mappings in loader:
        images=images.to(device); gpu={k:v.to(device) for k,v in target.items()};out=model(images);value,_=loss(out,gpu);losses.append(float(value.detach().cpu()))
        for n,row in enumerate(rows):
          pred=decode({k:v[n:n+1] for k,v in out.items()},size,mappings[n],threshold=threshold);tol=NATIVE_TOLERANCE_DIAGONAL*math.hypot(row["width"],row["height"])
          if row["state"]=="visible":
            truth=[float(v) for v in row["bbox"]];dist=[math.dist(truth[:2]+[0,0],truth[:2]+[0,0])]*0 # retain native truth below
            truth_center=[truth[0]+truth[2]/2,truth[1]+truth[3]/2];near=[p for p in pred if math.dist(p["center"],truth_center)<=tol]
            if near:topk+=1
            first=pred[0] if pred else None
            if first and math.dist(first["center"],truth_center)<=tol:tp+=1;errors.append(math.dist(first["center"],truth_center));ious.append(iou(first["bbox"],truth))
            elif first:fp+=1;fn+=1
            else:fn+=1
          elif pred:fp+=1
          samples.append({"row":row,"predictions":pred})
    sec=time.perf_counter()-started;p=tp/(tp+fp) if tp+fp else None;r=tp/(tp+fn) if tp+fn else None;visible=sum(x["row"]["state"]=="visible" for x in samples)
    return {"loss":float(np.mean(losses)),"tp":tp,"fp":fp,"fn":fn,"precision":p,"recall":r,"f1":None if p is None or r is None or not p+r else 2*p*r/(p+r),"mean_center_error_native_px":float(np.mean(errors)) if errors else None,"mean_iou":float(np.mean(ious)) if ious else None,"top5_center_recall":topk/visible if visible else None,"threshold":threshold,"native_tolerance_diagonal_fraction":NATIVE_TOLERANCE_DIAGONAL,"fps":len(samples)/sec if sec else None,"seconds":sec,"samples":samples}


def configure(model,phase):
    for p in model.parameters():p.requires_grad=False
    modules=[model.backbone.conv1,model.lateral,model.refine,model.heatmap,model.offset,model.size]
    if phase=="finetune":modules += [model.backbone.layer3,model.backbone.layer4]
    for module in modules:
      for p in module.parameters():p.requires_grad=True
    return [p for p in model.parameters() if p.requires_grad]


def render(samples,path):
    writer=None;count=0
    for item in samples:
      row=item["row"];image=cv2.imread(row["path"],cv2.IMREAD_COLOR)
      if image is None:continue
      h,w=image.shape[:2];scale=min(960/w,540/h);image=cv2.resize(image,(round(w*scale),round(h*scale)));canvas=np.zeros((540,960,3),np.uint8);top=(540-image.shape[0])//2;left=(960-image.shape[1])//2;canvas[top:top+image.shape[0],left:left+image.shape[1]]=image
      if row["state"]=="visible":
       x,y,bw,bh=row["bbox"];cv2.rectangle(canvas,(round(left+x*scale),round(top+y*scale)),(round(left+(x+bw)*scale),round(top+(y+bh)*scale)),(40,220,40),2)
      for p in item["predictions"]:
       x,y,bw,bh=p["bbox"];cv2.rectangle(canvas,(round(left+x*scale),round(top+y*scale)),(round(left+(x+bw)*scale),round(top+(y+bh)*scale)),(230,80,40),1)
      if writer is None:writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),2,(960,540))
      writer.write(canvas);count+=1
    if writer:writer.release()
    if not count or not path.exists():raise ValueError("annotated video unavailable")
    return {"path":str(path),"frames":count,"resolution":[960,540],"human_box":"green","top5_candidates":"blue"}


def run(*,resolution=(640,360),epochs=50,overfit=False,output=OUTPUT):
    import torch
    from torch.utils.data import DataLoader
    if not 1<=epochs<=100:raise ValueError("M30 supports 1–100 epochs")
    output=Path(output)
    if output.exists():raise ValueError("choose fresh immutable output")
    if digest(INITIAL)!="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec":raise ValueError("ImageNet initialization changed")
    _,rows=load_rows();train,val,split=split_rows(rows)
    if overfit:
      train=[x for x in train if x["state"]=="visible"][:16];val=train;split={"kind":"overfit-sanity-16-human-visible-rows","independent_match_evaluation":False}
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(4);device="mps" if torch.backends.mps.is_available() else "cpu";output.mkdir(parents=True)
    width,height=resolution;batch=1 if width>=960 else 2;loader=DataLoader(HumanRows(train,resolution,True),batch_size=batch,shuffle=True,num_workers=0,collate_fn=collate,generator=torch.Generator().manual_seed(SEED));validation=DataLoader(HumanRows(val,resolution,False),batch_size=1,shuffle=False,num_workers=0,collate_fn=collate)
    manifest={"schema_version":"cv-m30-highres-v1","architecture":ARCHITECTURE,"resolution":[width,height],"device":device,"pretrained_resnet18_verified":True,"initial_sha256":digest(INITIAL),"eligible_human_rows":315,"training_rows":len(train),"validation_rows":len(val),"split":split,"gemini_labels_used":False,"letterbox":True,"promotion":"forbidden"};write(output/"manifest.json",manifest)
    model=build_model(INITIAL).to(device);history=[];best=None;bad=0;started=time.perf_counter()
    for epoch in range(1,epochs+1):
      phase="frozen" if epoch<=4 else "finetune";params=configure(model,phase);opt=torch.optim.AdamW(params,lr=4e-4 if phase=="frozen" else 8e-5,weight_decay=5e-4);model.train();losses=[]
      for images,target,_,_ in loader:
       images=images.to(device);target={k:v.to(device) for k,v in target.items()};opt.zero_grad(set_to_none=True);value,_=loss(model(images),target);value.backward();torch.nn.utils.clip_grad_norm_(params,5.);opt.step();losses.append(float(value.detach().cpu()))
      metric=evaluate(model,validation,device,resolution);score=(-1 if metric["f1"] is None else metric["f1"],-1 if metric["mean_iou"] is None else metric["mean_iou"],-metric["loss"]);entry={"epoch":epoch,"phase":phase,"train_loss":float(np.mean(losses)),"validation":{k:v for k,v in metric.items() if k!="samples"}};history.append(entry);write(output/"history.json",history)
      if best is None or score>best["score"]:
       best={"score":score,"epoch":epoch,"metrics":metric};bad=0;torch.save({"architecture":ARCHITECTURE,"model":{k:v.detach().cpu() for k,v in model.state_dict().items()},"history":history,"manifest_sha256":digest(output/"manifest.json"),"promotion":"forbidden"},output/"best.pt")
      else:bad+=1
      if not overfit and epoch>=16 and bad>=10:break
    saved=torch.load(output/"best.pt",map_location=device,weights_only=True);model.load_state_dict(saved["model"]);metric=evaluate(model,validation,device,resolution);video=render(metric.pop("samples"),output/"annotated_validation.mp4")
    result={"checkpoint":str(output/"best.pt"),"checkpoint_sha256":digest(output/"best.pt"),"history":history,"selected_epoch":best["epoch"],"selected_by":"F1, then IoU, then validation loss","metrics":metric,"video":video,"seconds":time.perf_counter()-started,"interpretation":"overfit sanity" if overfit else "preliminary clip-disjoint high-resolution result; not independent generalization and not served"};write(output/"result.json",result);return result


if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--resolution",default="640x360");p.add_argument("--epochs",type=int,default=50);p.add_argument("--overfit",action="store_true");p.add_argument("--output",type=Path,required=True);a=p.parse_args();print(json.dumps(run(resolution=parse_resolution(a.resolution),epochs=a.epochs,overfit=a.overfit,output=a.output),indent=2))
