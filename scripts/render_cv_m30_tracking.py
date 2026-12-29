"""Render raw M30 candidates and provenance-preserving M26 tracks for Azure clips."""
from __future__ import annotations
import argparse,hashlib,json,tempfile
from pathlib import Path
import cv2,numpy as np
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
from azure.core import MatchConditions
from src.vision.temporal26.model import build_model
from src.vision.temporal26.linking import link_candidates
from src.vision.temporal26.tracking import BallTrack
from scripts.train_cv_m30_highres import decode,letterbox

RECEIPT=Path('outputs/m28/youtube_zolpfrlrv4a_clip_upload.json'); CHECKPOINT=Path('outputs/m30/full_640_v1/best.pt'); SIZE=(640,360)

def fetch(blob,expected,target):
 p=blob.get_blob_properties()
 if p.etag!=expected['etag'] or p.size!=expected['bytes']:raise ValueError('pinned Azure clip changed')
 h=hashlib.sha256()
 with target.open('wb') as out:
  for part in blob.download_blob(etag=p.etag,match_condition=MatchConditions.IfNotModified).chunks():out.write(part);h.update(part)
 if h.hexdigest()!=expected['sha256']:raise ValueError('Azure clip hash mismatch')

def motion(previous,current):
 a=cv2.cvtColor(cv2.resize(previous,(320,180)),cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(cv2.resize(current,(320,180)),cv2.COLOR_BGR2GRAY);pts=cv2.goodFeaturesToTrack(a,100,.01,7)
 if pts is None:return (0.,0.)
 nxt,status,_=cv2.calcOpticalFlowPyrLK(a,b,pts,None)
 if nxt is None or status is None:return (0.,0.)
 good=status.ravel().astype(bool)
 if not np.any(good):return (0.,0.)
 delta=np.median(nxt[good]-pts[good],axis=0).ravel();return (float(delta[0]*previous.shape[1]/320),float(delta[1]*previous.shape[0]/180))

def run(recording_ids,output=Path('outputs/m30/tracking_640_v1')):
 import torch
 receipt=json.loads(RECEIPT.read_text()); clips={x['recording_id']:x for x in receipt['clips']}; selected=[clips[x] for x in recording_ids]
 output.mkdir(parents=True,exist_ok=False);device='mps' if torch.backends.mps.is_available() else 'cpu';model=build_model('outputs/m22/pretrained/resnet18-f37072fd.pth').to(device);model.load_state_dict(torch.load(CHECKPOINT,map_location=device,weights_only=True)['model']);model.eval();credential=DefaultAzureCredential();service=BlobServiceClient(receipt['account_url'],credential=credential);result=[]
 try:
  with tempfile.TemporaryDirectory(prefix='tactiq-m30-track-') as tmp:
   for item in selected:
    local=Path(tmp)/(item['recording_id']+'.mp4');fetch(service.get_blob_client(receipt['container'],item['blob']),item['metadata'],local);cap=cv2.VideoCapture(str(local));fps=cap.get(cv2.CAP_PROP_FPS);raw=[];frames=[];model_frames=[]
    while True:
     ok,image=cap.read()
     if not ok:break
     canvas,mapping=letterbox(image,*SIZE)
     stack=model_frames[-2:]+[canvas]
     while len(stack)<3:stack.insert(0,canvas)
     from src.vision.temporal26.sampling import temporal_stack
     with torch.inference_mode():out=model(torch.from_numpy(temporal_stack(stack)).unsqueeze(0).to(device))
     candidates=decode(out,SIZE,mapping,top_k=5,threshold=.15);raw.append(candidates);frames.append(image);model_frames.append(canvas)
    cap.release(); linked=link_candidates(raw,translations=[motion(a,b) for a,b in zip(frames,frames[1:])]);tracker=BallTrack();track=[]
    for index,(candidates,chosen) in enumerate(zip(raw,linked)):
     # Preserve the DP link separately, but let the causal Kalman gate choose
     # among all current-frame visual candidates.  Restricting it to the sparse
     # linked path made ordinary reacquisition impossible.
     pool=candidates;track.append(tracker.step(index,pool,camera_translation=(0.,0.)))
    raw_path=output/(item['recording_id']+'_raw.mp4');track_path=output/(item['recording_id']+'_tracked.mp4');writers=[cv2.VideoWriter(str(raw_path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(frames[0].shape[1],frames[0].shape[0])),cv2.VideoWriter(str(track_path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(frames[0].shape[1],frames[0].shape[0]))]
    for index,(image,candidates,point,chosen) in enumerate(zip(frames,raw,track,linked)):
     a=image.copy();b=image.copy()
     for c in candidates:
      x,y,w,h=map(int,c['bbox']);cv2.rectangle(a,(x,y),(x+w,y+h),(255,180,0),1)
     if np.isfinite(point.center).all():
      color={'OBSERVED':(48,210,96),'PREDICTED':(20,180,255),'INTERPOLATED':(240,150,30),'LOST':(80,80,220)}[point.state];cv2.circle(b,tuple(map(int,point.center)),8,color,2);cv2.putText(b,point.state,(12,30),cv2.FONT_HERSHEY_SIMPLEX,.8,color,2)
     writers[0].write(a);writers[1].write(b)
    [x.release() for x in writers];result.append({'recording_id':item['recording_id'],'frames':len(frames),'fps':fps,'raw_video':str(raw_path),'tracked_video':str(track_path),'raw_candidate_frames':sum(bool(x) for x in raw),'linked_candidate_frames':sum(x is not None for x in linked),'track_states':{k:sum(p.state==k for p in track) for k in ('OBSERVED','PREDICTED','INTERPOLATED','LOST')},'continuous_ground_truth':'unavailable; no quantitative continuity/reacquisition claim'})
 finally:service.close();credential.close()
 (output/'result.json').write_text(json.dumps({'checkpoint':str(CHECKPOINT),'device':device,'clips':result,'experimental':True,'serving_integration':False},indent=2)+'\n');return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('recording_id',nargs='+');p.add_argument('--output',type=Path,default=Path('outputs/m30/tracking_640_v1'));a=p.parse_args();print(json.dumps(run(a.recording_id,a.output),indent=2))
