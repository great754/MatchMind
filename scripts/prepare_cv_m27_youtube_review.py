"""Prepare a human-review-only M27 batch from six verified Azure M26 clips.

This deliberately reuses M25's source-coordinate manifest/revision contract.
M22 and Gemini Pro suggestions are aids only; no label is created here.
"""
from __future__ import annotations
import argparse,base64,hashlib,json,os,tempfile
from datetime import datetime,timezone
from pathlib import Path
import cv2
import requests
from azure.core import MatchConditions
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv
from scripts.annotate_cv_m25 import SCHEMA,convert
from src.serving.cv import digest
from src.vision.events.passes import signature
from src.vision.football22.inference import FootballDetector
from src.vision.intelligent23.inputs import write

PUBLIC=Path('configs/training/cv_m26_youtube_sources.json'); RECEIPT=Path('outputs/m26/youtube_vzpdt1jsasw_clip_upload.json'); ROOT=Path('outputs/m27/youtube_v1')
FRACTIONS=(.10,.22,.34,.46,.58,.70,.82,.90)
MODEL='gemini-3.1-pro-preview'
PROMPT=('Inspect this entire football broadcast frame carefully and locate the actual match ball, if it is genuinely visible. '
        'Return one tight box_2d in [ymin,xmin,ymax,xmax], normalized 0..1000. Do not mistake a boot, sock, advertising, spectator, pitch marking, or another round object for the ball. '
        'If the ball is occluded, too small to identify confidently, or ambiguous, return ball_visible false, box_2d null, uncertain true. Do not infer a location from player gaze or an expected trajectory. Return JSON only.')

def fetch(blob, expected, target):
    props=blob.get_blob_properties()
    if props.etag!=expected['etag'] or props.size!=expected['bytes']:raise ValueError('Pinned source changed')
    h=hashlib.sha256();total=0
    with target.open('wb') as out:
        for block in blob.download_blob(etag=props.etag,match_condition=MatchConditions.IfNotModified).chunks():out.write(block);h.update(block);total+=len(block)
    if total!=expected['bytes'] or h.hexdigest()!=expected['sha256']:raise ValueError('Azure source SHA-256 mismatch')

def frame(cap,index,width,height):
    cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,pixels=cap.read()
    if not ok or pixels.shape[:2]!=(height,width):raise ValueError('Source frame decode mismatch')
    return pixels

def run(root=ROOT):
    root=Path(root)
    if root.exists():raise ValueError('Preserve the existing M27 review batch and append-only human revisions')
    public=json.loads(PUBLIC.read_text());receipt=json.loads(RECEIPT.read_text());private={f"m26_youtube_{row['id']}":row for row in receipt['clips']}
    if {r['recording_id'] for r in public['recordings']}!=set(private):raise ValueError('Public source registry and private receipt differ')
    checkpoint=Path('outputs/m25/training_v1/best.pt')
    if not checkpoint.exists():raise ValueError('M25 proposal checkpoint unavailable; do not substitute a model')
    config=json.loads(Path('configs/vision/cv_m22.json').read_text());detector=FootballDetector(checkpoint,digest(checkpoint),config)
    credential=DefaultAzureCredential();service=BlobServiceClient(receipt['account_url'],credential=credential);rows=[];sources={}
    try:
        with tempfile.TemporaryDirectory(prefix='tactiq-m27-review-') as temporary:
            temporary=Path(temporary)
            for source in public['recordings']:
                private_source=private[source['recording_id']]; local=temporary/(source['recording_id']+'.mp4');fetch(service.get_blob_client(receipt['container'],private_source['blob']),private_source['metadata'],local)
                cap=cv2.VideoCapture(str(local));fps=float(cap.get(cv2.CAP_PROP_FPS));frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if (fps,frames,width,height)!=(source['fps'],source['frames'],source['width'],source['height']):raise ValueError('Public source clock changed')
                sources[source['recording_id']]={'fps':fps,'frames':frames,'width':width,'height':height,'source_video_id':public['source_video_id'],'match_group':public['match_group'],'match_identity_confirmed':False,'sha256':private_source['metadata']['sha256']}
                for ordinal,fraction in enumerate(FRACTIONS):
                    index=max(2,min(frames-1,round((frames-1)*fraction)));fid=hashlib.sha256((private_source['metadata']['sha256']+':m27:'+str(index)).encode()).hexdigest();image=root/'images'/(fid+'.png');image.parent.mkdir(parents=True,exist_ok=True)
                    context=[]
                    for previous in (index-2,index-1,index):
                        pixels=frame(cap,previous,width,height);path=root/'context'/source['recording_id']/(f'{fid}_{previous}.png');path.parent.mkdir(parents=True,exist_ok=True)
                        if not cv2.imwrite(str(path),pixels):raise ValueError('M27 context image write failed')
                        context.append({'frame':previous,'path':str(path),'sha256':digest(path)})
                        if previous==index and not cv2.imwrite(str(image),pixels):raise ValueError('M27 source image write failed')
                    raw=detector.infer([cv2.imread(item['path']) for item in context],index,regions=[(0,0,width,height)])
                    proposals=[{'proposal_id':f'm22-m27:{fid[:12]}:{i}','bbox':candidate['bbox'],'confidence':candidate['confidence'],'source_pipeline':'M22 temporal whole-frame proposal','native_box':True,'context_frames':[item['frame'] for item in context],'current_only_confidence':candidate['current_only_confidence'],'observation_eligible':candidate['observation_eligible'],'proposal_not_truth':True} for i,candidate in enumerate(raw['candidates'][:3])]
                    rows.append({'frame_id':fid,'recording_id':source['recording_id'],'frame':index,'timestamp':index/fps,'image':str(image),'image_sha256':digest(image),'width':width,'height':height,'context':context,'proposals':proposals,'shot_type':'broadcast_gameplay','annotation_state':'unreviewed','existing_reference':None,'selection_reason':f'M27 source-time diversity ordinal {ordinal+1}/8; exact clip source; proposal success did not select this frame','original_match_group':public['match_group'],'match_identity_confirmed':False,'split':'unassigned','proposal_sources_allowed':['M22 temporal whole-frame proposal','Gemini 3.1 Pro full-frame proposal']})
                cap.release()
    finally:service.close();credential.close()
    manifest={'schema_version':'cv-m27-youtube-review-v1','batch_id':'m27_youtube_48','sources':sources,'frames':rows,'new_human_labels':0,'training_performed':False,
              'summary':{'selected':len(rows),'verified_reused':0,'m22_proposal_frames':sum(bool(row['proposals']) for row in rows),'gemini_frames':0,'gemini_valid_boxes':0,'proposal_sources':'M22 temporal whole-frame proposal; Gemini 3.1 Pro full-frame proposal pending','review_ready':True,'max_cost_usd':None},
              'policy':{'human_labels_only':True,'match_identity_confirmed':False,'no_training_or_promotion':True}}
    write(root/'m27_youtube_48.json',manifest);return manifest


def gemini(max_cost=None, root=ROOT):
    """Add cached Gemini Pro suggestions without changing reviewed frames.

    The manifest has an append-only human review log.  A proposal set that a
    reviewer already resolved is historical evidence, so it is deliberately
    skipped rather than retroactively changing its reviewed-proposal list.
    """
    if max_cost is not None and max_cost <= 0: raise ValueError('M27 Gemini Pro budget must be positive when supplied')
    load_dotenv('.env'); key=os.environ.get('GEMINI_API_KEY')
    if not key: raise ValueError('GEMINI_API_KEY is not configured')
    root=Path(root); path=root/'m27_youtube_48.json'; batch=json.loads(path.read_text())
    if batch.get('schema_version')!='cv-m27-youtube-review-v1': raise ValueError('Unexpected M27 review manifest')
    revisions=json.loads((root/'human_revisions.json').read_text()) if (root/'human_revisions.json').exists() else []
    reviewed={item['task_id'] for item in revisions}; cache_root=root/'gemini_pro'; cache_root.mkdir(exist_ok=True)
    cost=0.0; calls=0; skipped=0
    # The completed M25 Pro batch used 1,217 prompt tokens per full-frame call.
    # Reserve above that observed input plus the configured maximum output, so all
    # remaining frames can be prepared under the same $1 cap without pretending
    # that response metadata is known in advance.
    reserve=(1500*2+1024*12)/1e6
    for row in batch['frames']:
        if row['frame_id'] in reviewed:
            skipped+=1; continue
        if digest(row['image'])!=row['image_sha256']: raise ValueError('Source image changed')
        sig=signature([row['image_sha256'],MODEL,PROMPT,SCHEMA]); cache=cache_root/(sig+'.json')
        if cache.exists(): response=json.loads(cache.read_text())
        else:
            if max_cost is not None and cost+reserve>max_cost: raise ValueError('Gemini Pro maximum cost reservation reached before all remaining M27 frames')
            body={'contents':[{'parts':[{'text':PROMPT},{'inline_data':{'mime_type':'image/png','data':base64.b64encode(Path(row['image']).read_bytes()).decode()}}]}],
                  'generationConfig':{'temperature':0,'maxOutputTokens':1024,'responseMimeType':'application/json','responseJsonSchema':SCHEMA}}
            raw=requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent',headers={'x-goog-api-key':key},json=body,timeout=(10,120),allow_redirects=False)
            response=raw.json(); calls+=1
            if raw.status_code!=200:
                write(cache_root/(sig+'.http_error.json'),response)
                raise RuntimeError('Gemini Pro HTTP '+str(raw.status_code)+'; no automatic retries')
            write(cache,response)
        usage=response.get('usageMetadata',{}); cost+=(usage.get('promptTokenCount',0)*2+(usage.get('candidatesTokenCount',0)+usage.get('thoughtsTokenCount',0))*12)/1e6
        row['proposals']=[item for item in row['proposals'] if not item['source_pipeline'].startswith('Gemini')]
        item={'model':MODEL,'model_version':response.get('modelVersion','unreported'),'cache_key':sig,'raw_response_sha256':digest(cache),'usage':usage,'valid':False,'proposal_not_truth':True}
        try:
            text=''.join(part.get('text','') for part in response['candidates'][0]['content']['parts'] if not part.get('thought'))
            parsed=json.loads(text); box=convert(parsed,row['width'],row['height']); item.update(parsed=parsed,valid=True)
            if box: row['proposals'].append({'proposal_id':'gemini-pro:'+row['frame_id'][:12],'bbox':box,'confidence':None,'source_pipeline':'Gemini 3.1 Pro full-frame proposal','native_box':True,'coordinate_convention':'ymin,xmin,ymax,xmax normalized 1000','source_frame_id':row['frame_id'],'model_version':response.get('modelVersion','unreported'),'configuration':{'cache_key':sig,'temperature':0,'max_output_tokens':1024},'source':'GEMINI_RESPONSE','prediction_timestamp_utc':datetime.fromtimestamp(cache.stat().st_mtime,timezone.utc).isoformat(),'prediction_timestamp_semantics':'Local response recording time, not remote inference start','proposal_not_truth':True})
        except (ValueError,KeyError,TypeError,json.JSONDecodeError): item['diagnostic']='Invalid output preserved; human review required'
        row['gemini']=item; write(path,batch)
    prior_calls=batch.get('summary',{}).get('gemini_network_calls_recorded',batch.get('summary',{}).get('gemini_new_calls_this_run',0))
    batch['summary'].update(gemini_model=MODEL,gemini_frames=sum('usage' in row.get('gemini',{}) for row in batch['frames']),gemini_valid_boxes=sum(any(item['source_pipeline'].startswith('Gemini') for item in row['proposals']) for row in batch['frames']),gemini_new_calls_this_run=calls,gemini_network_calls_recorded=prior_calls+calls,gemini_reviewed_frames_preserved=skipped,estimated_standard_usd=cost,proposal_sources='M22 temporal whole-frame proposal; Gemini 3.1 Pro full-frame proposal',max_cost_usd=max_cost)
    write(path,batch); return batch

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=['prepare','gemini']); parser.add_argument('--max-cost-usd',type=float); args=parser.parse_args()
    value=run() if args.action=='prepare' else gemini(args.max_cost_usd)
    print(json.dumps({'frames':len(value['frames']),'summary':value['summary'],'root':str(ROOT)},indent=2))
