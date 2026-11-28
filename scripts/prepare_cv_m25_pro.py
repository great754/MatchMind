"""Prepare a separately reviewable M25 batch from the pinned Azure broadcast.

This collection intentionally exposes only M22 temporal and Gemini Pro boxes.  It
does not reuse the pilot's M16/M21/M23 suggestions or its human labels.
"""
import argparse,base64,hashlib,json,os,subprocess,threading
from datetime import datetime,timezone
from pathlib import Path

import cv2,numpy as np,requests
from azure.identity import DefaultAzureCredential
from azure.storage.blob import ContainerClient
from dotenv import load_dotenv
from PIL import Image,ImageDraw

from scripts.annotate_cv_m25 import SCHEMA,convert
from src.highlights.azure_stream import azure_video_source
from src.highlights.render import probe
from src.serving.cv import digest
from src.serving.media import AzureClipMedia
from src.vision.events.passes import signature
from src.vision.intelligent23.inputs import write

ROOT=Path('outputs/m25/dataset_v2')
MODEL='gemini-3.1-pro-preview'
PROMPT=('Inspect this entire football broadcast frame carefully and locate the actual match ball, if it is genuinely visible. '
        'Return one tight box_2d in [ymin,xmin,ymax,xmax], normalized 0..1000. Do not mistake a boot, sock, advertising, spectator, pitch marking, or another round object for the ball. '
        'If the ball is occluded, too small to identify confidently, or ambiguous, return ball_visible false, box_2d null, uncertain true. Do not infer a location from player gaze or an expected trajectory. Return JSON only.')
# Fresh, wide-spread candidate times.  They deliberately do not overlap the first
# pilot selection and need visual source inspection before becoming a review batch.
CANDIDATE_SECONDS=(68,184,276,392,466,584,664,782,846,974,1048,1166,1244,1362,1444,1516,1664,1742,1826,1964,2046,2128,2264,2352,2438,2516,2638,2714,2856,2918,3022,3060)

def source():
    return json.loads(Path('configs/training/cv_m25_sources.json').read_text())['sources']['tottenham_arsenal_long'].copy()

def client():
    load_dotenv('.env')
    return ContainerClient(os.environ['MATCHMIND_BLOB_ACCOUNT_URL'],os.environ['MATCHMIND_MEDIA_BLOB_CONTAINER'],credential=DefaultAzureCredential(),max_single_get_size=1024**2,max_chunk_get_size=1024**2)

def checked_source(blob_client):
    value=source();props=blob_client.get_blob_client(value['blob']).get_blob_properties()
    if props.etag!=value['etag'] or props.size!=value['bytes']:raise ValueError('Pinned Azure broadcast changed')
    return value

def prepare(root=ROOT):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);azure=client();value=checked_source(azure)
    media=AzureClipMedia(azure);media.sources['tottenham_arsenal_long']=value['blob'];media.register_half=lambda *a:None
    rows=[]
    with azure_video_source(media,'tottenham_arsenal_long',{'match_id':'tottenham_arsenal_long','half':1},threading.Event(),byte_budget=600*1024**2) as (url,_,__,state):
        info=probe(url);fps=float(__import__('fractions').Fraction(info['fps']))
        if (info['width'],info['height'],round(fps))!=(1280,720,50):raise ValueError('Unexpected broadcast metadata')
        value.update(width=info['width'],height=info['height'],fps=fps,duration=info['duration'],frames=round(info['duration']*fps),range_integrity='ETag-conditioned Azure byte ranges')
        for ordinal,second in enumerate(CANDIDATE_SECONDS):
            frame=round(second*fps);fid=hashlib.sha256((value['sha256']+':m25-pro:'+str(frame)).encode()).hexdigest();image=root/'images'/(fid+'.png');image.parent.mkdir(exist_ok=True)
            # An interrupted range read can leave a zero/corrupt PNG; it is a
            # disposable cache entry, so replace only that exact invalid file.
            pixels=cv2.imread(str(image)) if image.exists() else None
            if pixels is None or pixels.shape[:2]!=(720,1280):
                image.unlink(missing_ok=True)
                run=subprocess.run(['ffmpeg','-nostdin','-v','error','-ss',str(second),'-i',url,'-frames:v','1','-threads','1',str(image)],capture_output=True,timeout=90)
                if run.returncode:raise ValueError('Azure frame extraction failed')
            pixels=cv2.imread(str(image))
            if pixels is None or pixels.shape[:2]!=(720,1280):raise ValueError('Invalid candidate frame')
            hsv=cv2.cvtColor(pixels,cv2.COLOR_BGR2HSV);green=float(np.mean(cv2.inRange(hsv,np.array([28,25,25]),np.array([95,255,255]))>0));contrast=float(cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY).std())
            rows.append({'ordinal':ordinal,'frame_id':fid,'recording_id':'tottenham_arsenal_long','frame':frame,'timestamp':frame/fps,'image':str(image),'image_sha256':digest(image),'width':1280,'height':720,'green_fraction':green,'contrast':contrast,'existing_reference':None,'proposals':[],'shot_type':'uncertain','annotation_state':'unreviewed','selection_reason':'fresh source-time diversity; manually inspected wide broadcast candidate; no detector-success selection','original_match_group':value['original_match_group'],'split':'unassigned'})
        value['range_bytes_read']=state['bytes']
    write(root/'source.json',value);write(root/'candidates.json',rows)
    for page,start in enumerate(range(0,len(rows),12)):
        sheet=Image.new('RGB',(1200,4*210),'#111820');draw=ImageDraw.Draw(sheet)
        for offset,row in enumerate(rows[start:start+12]):
            image=Image.open(row['image']);image.thumbnail((390,175));x=(offset%3)*400;y=(offset//3)*210;sheet.paste(image,(x,y+28));draw.text((x+3,y+3),f"{row['ordinal']} · {row['timestamp']:.1f}s",fill='white')
        sheet.save(root/f'candidate_sheet_{page}.jpg')
    print('CANDIDATES',len(rows),'range bytes',value['range_bytes_read'],flush=True)

def finalize(indices,root=ROOT):
    root=Path(root);rows=json.loads((root/'candidates.json').read_text());indices=[int(i) for i in indices]
    if len(indices)!=20 or len(set(indices))!=20 or any(i<0 or i>=len(rows) for i in indices):raise ValueError('Select exactly 20 distinct inspected candidates')
    chosen=[rows[i] for i in indices]
    if (root/'pro_20.json').exists():raise ValueError('Pro batch already exists; preserve review progress')
    for row in chosen:
        row['shot_type']='broadcast_gameplay';row['eligibility']={'visually_inspected':True,'replay_detection':'manual source contact-sheet check; not a certified replay classifier','human_annotation_created':False};row['proposal_sources_allowed']=['M22 temporal native box','Gemini 3.1 Pro full-frame proposal']
    value={'schema_version':'cv-m25-pro-v1','batch_id':'m25_pro_20','sources':{'tottenham_arsenal_long':json.loads((root/'source.json').read_text())},'frames':chosen,'candidate_count':len(rows),'selected_candidate_ordinals':indices,'new_human_labels':0,'training_performed':False,'summary':{'selected':20,'verified_reused':0,'m22_proposal_frames':0,'m22_status':'pending_local_runtime','gemini_frames':0,'gemini_valid_boxes':0,'proposal_sources':'M22 temporal native box; Gemini 3.1 Pro full-frame proposal','review_ready':False,'max_cost_usd':1.0}}
    write(root/'pro_20.json',value);print('FINALIZED',indices,flush=True)

def m22(root=ROOT):
    import torch
    from src.vision.football22.inference import FootballDetector
    from src.vision.football22.model import spacing
    root=Path(root);path=root/'pro_20.json';batch=json.loads(path.read_text());torch.set_num_threads(4)
    checkpoint=Path('outputs/m24/inputs_v1/model/m22_giroud.pth');config=json.loads(Path('outputs/m24/inputs_v1/model/m22_config.json').read_text());detector=FootballDetector(checkpoint,digest(checkpoint),config)
    azure=client();value=batch['sources']['tottenham_arsenal_long'];checked=checked_source(azure)
    if checked['sha256']!=value['sha256']:raise ValueError('Source identity changed')
    media=AzureClipMedia(azure);media.sources['tottenham_arsenal_long']=value['blob'];media.register_half=lambda *a:None
    with azure_video_source(media,'tottenham_arsenal_long',{'match_id':'tottenham_arsenal_long','half':1},threading.Event(),byte_budget=500*1024**2) as (url,_,__,state):
        for row in batch['frames']:
            if digest(row['image'])!=row['image_sha256']:raise ValueError('Source image changed')
            context=[]
            for delta in [2*spacing(value['fps']),spacing(value['fps'])]:
                previous=max(0,row['frame']-delta);image=root/'m22_context'/f"{row['frame_id']}_{previous}.png";image.parent.mkdir(exist_ok=True)
                if not image.exists():
                    run=subprocess.run(['ffmpeg','-nostdin','-v','error','-ss',str(previous/value['fps']),'-i',url,'-frames:v','1','-threads','1',str(image)],capture_output=True,timeout=90)
                    if run.returncode:raise ValueError('M22 context decode failed')
                context.append(cv2.imread(str(image)))
            context.append(cv2.imread(row['image']));raw=detector.infer(context,row['frame']);cache=root/'m22_native'/f"{row['frame_id']}.json";write(cache,raw)
            # Preserve cached Gemini Pro suggestions: M22 can be rerun without
            # changing the independently cached remote proposal source.
            row['proposals']=[p for p in row['proposals'] if not p['source_pipeline'].startswith('M22')]
            for i,candidate in enumerate(raw['candidates'][:3]):row['proposals'].append({'proposal_id':f"m22:{row['frame_id'][:12]}:{i}",'bbox':candidate['bbox'],'confidence':candidate['confidence'],'source_pipeline':'M22 temporal native box','native_box':True,'checkpoint_sha256':digest(checkpoint),'context_frames':[max(0,row['frame']-2*spacing(value['fps'])),max(0,row['frame']-spacing(value['fps'])),row['frame']],'current_only_confidence':candidate['current_only_confidence'],'observation_eligible':candidate['observation_eligible'],'source':'EXISTING_MODEL_NEW_INFERENCE','prediction_timestamp_utc':datetime.now(timezone.utc).isoformat(),'prediction_timestamp_semantics':'Local inference recording time'})
            print('M22',row['frame'],len(raw['candidates']),flush=True)
    batch['summary'].update(m22_proposal_frames=sum(any(p['source_pipeline'].startswith('M22') for p in row['proposals']) for row in batch['frames']),m22_status='complete',review_ready=True);batch['m22_source_range_bytes']=state['bytes'];write(path,batch)

def gemini(max_cost=1.0,root=ROOT):
    if not 0<max_cost<=1:raise ValueError('Budget must be positive and at most $1')
    load_dotenv('.env');key=os.environ.get('GEMINI_API_KEY')
    if not key:raise ValueError('GEMINI_API_KEY is not configured')
    root=Path(root);path=root/'pro_20.json';batch=json.loads(path.read_text());cache_root=root/'gemini_pro';cache_root.mkdir(exist_ok=True);cost=0.;calls=0
    # Conservative reservation at documented Pro standard rates: 16k input + 1024 output per call.
    reserve=(16000*2+1024*12)/1e6
    for row in batch['frames']:
        if digest(row['image'])!=row['image_sha256']:raise ValueError('Source image changed')
        sig=signature([row['image_sha256'],MODEL,PROMPT,SCHEMA]);cache=cache_root/(sig+'.json')
        if cache.exists():response=json.loads(cache.read_text())
        else:
            if cost+reserve>max_cost:raise ValueError('Gemini Pro maximum cost reservation reached')
            body={'contents':[{'parts':[{'text':PROMPT},{'inline_data':{'mime_type':'image/png','data':base64.b64encode(Path(row['image']).read_bytes()).decode()}}]}],'generationConfig':{'temperature':0,'maxOutputTokens':1024,'responseMimeType':'application/json','responseJsonSchema':SCHEMA}}
            raw=requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent',headers={'x-goog-api-key':key},json=body,timeout=(10,120),allow_redirects=False);response=raw.json();calls+=1
            if raw.status_code!=200:
                write(cache_root/(sig+'.http_error.json'),response);raise RuntimeError('Gemini Pro HTTP '+str(raw.status_code)+'; no automatic retries')
            write(cache,response)
        usage=response.get('usageMetadata',{});cost+=(usage.get('promptTokenCount',0)*2+(usage.get('candidatesTokenCount',0)+usage.get('thoughtsTokenCount',0))*12)/1e6
        row['proposals']=[p for p in row['proposals'] if not p['source_pipeline'].startswith('Gemini')]
        item={'model':MODEL,'model_version':response.get('modelVersion','unreported'),'cache_key':sig,'raw_response_sha256':digest(cache),'usage':usage,'valid':False,'proposal_not_truth':True}
        try:
            text=''.join(part.get('text','') for part in response['candidates'][0]['content']['parts'] if not part.get('thought'));parsed=json.loads(text);box=convert(parsed,row['width'],row['height']);item.update(parsed=parsed,valid=True)
            if box:row['proposals'].append({'proposal_id':'gemini-pro:'+row['frame_id'][:12],'bbox':box,'confidence':None,'source_pipeline':'Gemini 3.1 Pro full-frame proposal','native_box':True,'coordinate_convention':'ymin,xmin,ymax,xmax normalized 1000','source_frame_id':row['frame_id'],'model_version':response.get('modelVersion','unreported'),'configuration':{'cache_key':sig,'temperature':0,'max_output_tokens':1024},'source':'GEMINI_RESPONSE','prediction_timestamp_utc':datetime.fromtimestamp(cache.stat().st_mtime,timezone.utc).isoformat(),'prediction_timestamp_semantics':'Local response recording time, not remote inference start'})
        except (ValueError,KeyError,TypeError):item['diagnostic']='Invalid output preserved; human review required'
        row['gemini']=item;write(path,batch);print('GEMINI',row['frame'],'valid',item['valid'],flush=True)
    batch['summary'].update(gemini_model=MODEL,gemini_frames=sum('usage' in r.get('gemini',{}) for r in batch['frames']),gemini_valid_boxes=sum(any(p['source_pipeline'].startswith('Gemini') for p in r['proposals']) for r in batch['frames']),gemini_new_calls_this_run=calls,estimated_standard_usd=cost);write(path,batch);print(batch['summary'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','finalize','m22','gemini']);parser.add_argument('--indices');parser.add_argument('--max-cost-usd',type=float,default=1.0);args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='finalize':finalize(args.indices.split(',') if args.indices else [])
    elif args.action=='m22':m22()
    else:gemini(args.max_cost_usd)
