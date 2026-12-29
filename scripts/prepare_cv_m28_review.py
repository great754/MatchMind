"""Prepare M26-model-assisted, Gemini-ready M28 human-review samples from Azure."""
from __future__ import annotations
import argparse,base64,hashlib,json,os,tempfile
from datetime import datetime,timezone
from pathlib import Path
import cv2,numpy as np,requests
from dotenv import load_dotenv
from azure.core import MatchConditions
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
from src.serving.cv import digest
from scripts.annotate_cv_m25 import SCHEMA,convert
from src.vision.events.passes import signature
from src.vision.intelligent23.inputs import write
from src.vision.temporal26.model import build_model
from src.vision.temporal26.sampling import temporal_stack

PUBLIC=Path('configs/training/cv_m28_youtube_sources.json'); RECEIPT=Path('outputs/m28/youtube_zolpfrlrv4a_clip_upload.json'); ROOT=Path('outputs/m28/youtube_v1'); CHECKPOINT=Path('outputs/m26/m27_development_fit_v1/last.pt')
FRACTIONS=(.05,.15,.25,.35,.45,.55,.65,.75,.85,.95)

def fetch(blob,expected,target):
 props=blob.get_blob_properties()
 if props.etag!=expected['etag'] or props.size!=expected['bytes']:raise ValueError('Pinned M28 Azure clip changed')
 h=hashlib.sha256();total=0
 with target.open('wb') as out:
  for part in blob.download_blob(etag=props.etag,match_condition=MatchConditions.IfNotModified).chunks():out.write(part);h.update(part);total+=len(part)
 if total!=expected['bytes'] or h.hexdigest()!=expected['sha256']:raise ValueError('M28 Azure SHA mismatch')

def m26_model():
 import torch
 state=torch.load(CHECKPOINT,map_location='cpu',weights_only=True);model=build_model('outputs/m22/pretrained/resnet18-f37072fd.pth');model.load_state_dict(state['model'],strict=True);model.eval();return model

def proposal(model,images,width,height):
 import torch
 small=[cv2.resize(image,(160,96),interpolation=cv2.INTER_AREA) for image in images]
 with torch.inference_mode():out=model(torch.from_numpy(temporal_stack(small)).unsqueeze(0));heat=torch.sigmoid(out['heatmap'][0,0]);score,index=torch.max(heat.flatten(),0);iy,ix=divmod(int(index),heat.shape[1]);offset=out['offset'][0,:,iy,ix].detach().cpu().numpy();size=np.exp(np.clip(out['size'][0,:,iy,ix].detach().cpu().numpy(),-3,3))
 sx,sy=width/160,height/96;cx=(ix+float(offset[0]))*4*sx;cy=(iy+float(offset[1]))*4*sy;bw=float(np.clip(size[0]*4*sx,2,250));bh=float(np.clip(size[1]*4*sy,2,250));x=float(np.clip(cx-bw/2,0,width-bw));y=float(np.clip(cy-bh/2,0,height-bh));return {'bbox':[x,y,bw,bh],'confidence':float(score),'raw_model_score':float(score)}

def run(root=ROOT):
 root=Path(root)
 if root.exists():raise ValueError('Preserve the existing M28 batch and human revisions')
 public=json.loads(PUBLIC.read_text());receipt=json.loads(RECEIPT.read_text());private={row['recording_id']:row for row in receipt['clips']}
 if {row['recording_id'] for row in public['recordings']}!=set(private):raise ValueError('M28 public registry/private receipt mismatch')
 model=m26_model();credential=DefaultAzureCredential();service=BlobServiceClient(receipt['account_url'],credential=credential);rows=[];sources={}
 try:
  with tempfile.TemporaryDirectory(prefix='tactiq-m28-review-') as raw:
   temp=Path(raw)
   for source in public['recordings']:
    item=private[source['recording_id']];local=temp/(source['recording_id']+'.mp4');fetch(service.get_blob_client(receipt['container'],item['blob']),item['metadata'],local)
    cap=cv2.VideoCapture(str(local));fps=float(cap.get(cv2.CAP_PROP_FPS));frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (fps,frames,width,height)!=(source['fps'],source['frames'],source['width'],source['height']):raise ValueError('M28 source clock changed')
    sources[source['recording_id']]={'fps':fps,'frames':frames,'width':width,'height':height,'sha256':item['metadata']['sha256'],'source_video_id':public['source_video_id'],'match_group':public['match_group'],'match_identity_confirmed':False}
    for ordinal,fraction in enumerate(FRACTIONS):
     frame=max(2,min(frames-1,round((frames-1)*fraction)));fid=hashlib.sha256((item['metadata']['sha256']+':m28:'+str(frame)).encode()).hexdigest();context=[];pixels=[]
     for previous in (frame-2,frame-1,frame):
      cap.set(cv2.CAP_PROP_POS_FRAMES,previous);ok,image=cap.read()
      if not ok or image.shape[:2]!=(height,width):raise ValueError('M28 decode mismatch')
      path=root/'context'/source['recording_id']/(f'{fid}_{previous}.png');path.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(path),image);context.append({'frame':previous,'path':str(path),'sha256':digest(path)});pixels.append(image)
     image_path=root/'images'/(fid+'.png');image_path.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(image_path),pixels[-1]);m26=proposal(model,pixels,width,height)
     rows.append({'frame_id':fid,'recording_id':source['recording_id'],'frame':frame,'timestamp':frame/fps,'image':str(image_path),'image_sha256':digest(image_path),'width':width,'height':height,'context':context,'proposals':[{'proposal_id':'m26-development:'+fid[:12],'bbox':m26['bbox'],'confidence':m26['confidence'],'source_pipeline':'M26 development checkpoint raw proposal','native_box':True,'proposal_not_truth':True,'context_frames':[x['frame'] for x in context]}],'m26_raw':m26,'shot_type':'broadcast_gameplay','annotation_state':'unreviewed','existing_reference':None,'selection_reason':f'M28 source-time diversity {ordinal+1}/10; M26 raw proposal did not select this frame','original_match_group':public['match_group'],'match_identity_confirmed':False,'split':'unassigned','proposal_sources_allowed':['M26 development checkpoint raw proposal','Gemini 3.1 Pro temporal proposal']})
    cap.release()
 finally:service.close();credential.close()
 manifest={'schema_version':'cv-m28-youtube-review-v1','batch_id':'m28_youtube_60','sources':sources,'frames':rows,'new_human_labels':0,'training_performed':False,'summary':{'selected':len(rows),'m26_proposal_frames':len(rows),'gemini_frames':0,'gemini_valid_boxes':0,'review_ready':True},'policy':{'human_labels_only':True,'no_training_or_promotion':True,'match_identity_confirmed':False}}
 write(root/'m28_youtube_60.json',manifest);return manifest

def gemini(root=ROOT,full_ball=False):
 """Cached Gemini Pro temporal proposals; all responses remain human-review aids."""
 load_dotenv('.env');key=os.environ.get('GEMINI_API_KEY')
 if not key:raise ValueError('GEMINI_API_KEY is not configured')
 root=Path(root);path=root/'m28_youtube_60.json';batch=json.loads(path.read_text());cache=root/'gemini_pro';cache.mkdir(exist_ok=True);calls=0;cost=0.
 prompt=('These are three consecutive football broadcast frames: t-2, t-1 and current t. Locate the actual match ball in the CURRENT frame only. Return one tight box_2d in [ymin,xmin,ymax,xmax], normalized 0..1000. Do not mistake a boot, sock, advertising, spectator, marking, or other round object for the ball. If the current ball is not confidently identifiable, return ball_visible false, box_2d null, uncertain true. Return JSON only.')
 if full_ball:prompt=('These are three consecutive football broadcast frames: t-2, t-1 and current t. Locate the actual match ball in the CURRENT frame only. Return a box around the FULL OUTER EDGE of the entire visible ball in [ymin,xmin,ymax,xmax], normalized 0..1000. Do not return a centre point, logo, highlight or a partial patch: cover the full visible circular ball with a minimal one-to-two-pixel safety margin. If partially occluded, cover the visible extent. If uncertain, return ball_visible false, box_2d null, uncertain true. Return JSON only.')
 revisions=json.loads((root/'human_revisions.json').read_text()) if (root/'human_revisions.json').exists() else [];reviewed={x['task_id'] for x in revisions}
 for row in batch['frames']:
  if full_ball and row['frame_id'] in reviewed:continue
  if digest(row['image'])!=row['image_sha256']:raise ValueError('M28 source image changed')
  sig=signature([row['image_sha256'],'gemini-3.1-pro-preview',prompt,SCHEMA,*[x['sha256'] for x in row['context']]]);saved=cache/(sig+'.json')
  if saved.exists():response=json.loads(saved.read_text())
  else:
   parts=[{'text':prompt}]+[{'inline_data':{'mime_type':'image/png','data':base64.b64encode(Path(x['path']).read_bytes()).decode()}} for x in row['context']]
   raw=requests.post('https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-pro-preview:generateContent',headers={'x-goog-api-key':key},json={'contents':[{'parts':parts}],'generationConfig':{'temperature':0,'maxOutputTokens':1024,'responseMimeType':'application/json','responseJsonSchema':SCHEMA}},timeout=(10,120),allow_redirects=False);response=raw.json();calls+=1
   if raw.status_code!=200:write(cache/(sig+'.http_error.json'),response);raise RuntimeError('Gemini Pro HTTP '+str(raw.status_code)+'; no automatic retry')
   write(saved,response)
  usage=response.get('usageMetadata',{});cost+=(usage.get('promptTokenCount',0)*2+(usage.get('candidatesTokenCount',0)+usage.get('thoughtsTokenCount',0))*12)/1e6
  item={'model':'gemini-3.1-pro-preview','cache_key':sig,'raw_response_sha256':digest(saved),'usage':usage,'valid':False,'proposal_not_truth':True,'temporal_context_frames':[x['frame'] for x in row['context']]}
  try:
   text=''.join(x.get('text','') for x in response['candidates'][0]['content']['parts'] if not x.get('thought'));parsed=json.loads(text);box=convert(parsed,row['width'],row['height']);item.update(parsed=parsed,valid=True)
   if full_ball:
    old=[p for p in row['proposals'] if p['source_pipeline'].startswith('Gemini')];row.setdefault('proposal_history',[]).extend({**p,'superseded_by':'full-ball prompt v2'} for p in old);row['proposals']=[p for p in row['proposals'] if not p['source_pipeline'].startswith('Gemini')]
   if box:row['proposals'].append({'proposal_id':('gemini-pro-full-ball:' if full_ball else 'gemini-pro-temporal:')+row['frame_id'][:12],'bbox':box,'confidence':None,'source_pipeline':'Gemini 3.1 Pro full-ball temporal proposal' if full_ball else 'Gemini 3.1 Pro past-only temporal proposal','native_box':True,'proposal_not_truth':True,'context_frames':[x['frame'] for x in row['context']]})
  except (ValueError,KeyError,TypeError,json.JSONDecodeError):item['diagnostic']='Invalid response preserved; human review required'
  row['gemini']=item;write(path,batch)
 batch['summary'].update(gemini_model='gemini-3.1-pro-preview',gemini_frames=sum('usage' in x.get('gemini',{}) for x in batch['frames']),gemini_valid_boxes=sum(any(p['source_pipeline'].startswith('Gemini') for p in x['proposals']) for x in batch['frames']),gemini_network_calls_recorded=calls,estimated_standard_usd=cost);write(path,batch);return batch
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','gemini','gemini-full-ball'],nargs='?',default='prepare');parser.add_argument('--output',type=Path,default=ROOT);args=parser.parse_args();value=run(args.output) if args.action=='prepare' else gemini(args.output,args.action=='gemini-full-ball');print(json.dumps({'frames':len(value['frames']),'summary':value['summary'],'root':str(args.output)},indent=2))
