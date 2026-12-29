"""Optional M25 adapter for the existing human-review component; isolated revisions."""
import errno,json,math,threading,os
from pathlib import Path
from datetime import datetime,timezone
from typing import Literal
from pydantic import BaseModel,Field
from fastapi import APIRouter,Depends,HTTPException
from fastapi.responses import FileResponse
from src.serving.cv import digest
from src.vision.football22.review import DevelopmentLabel
from src.vision.intelligent23.inputs import write


class ShotReview(BaseModel):
    shot_type:Literal['broadcast_gameplay','close_up','replay','celebration','crowd_or_non_gameplay','transition','uncertain']
    reviewer_id:str=Field(min_length=2,max_length=80)
    reviewed_from_source:Literal[True]


def create_router(authorize,root='outputs/m25/dataset_v1'):
    root=Path(root);lock=threading.RLock();router=APIRouter(prefix='/cv/m25',dependencies=[Depends(authorize)])
    # Keep independently reviewed collections physically and logically separate.
    # A custom root is used by tests and intentionally exposes only its pilot.
    collections={'pilot':(root,'pilot_20.json','Initial Gemini Flash-Lite pilot')}
    if root == Path('outputs/m25/dataset_v1'):
        collections['pro']=(root.parent/'dataset_v2','pro_20.json','Gemini 3.1 Pro + M22 review batch')
        # M27 deliberately reuses this review contract and append-only store;
        # it is a separate collection, never a relabelled M25 batch.
        collections['m27']=(Path('outputs/m27/youtube_v1'),'m27_youtube_48.json','M27 six-clip human review')
        collections['m28']=(Path('outputs/m28/youtube_v1'),'m28_youtube_60.json','M28 M26 + Gemini temporal review')
        # M31 stores one thousand candidates but deliberately exposes only its
        # preselected representative human-review slice through this UI.
        collections['m31']=(Path('outputs/m31/large_v1'),'m31_large_1000.json','M31 representative Gemini calibration review')
    def selected(dataset):
        if dataset not in collections:raise HTTPException(404,'Unknown M25 dataset')
        return collections[dataset]
    def batch(dataset='pilot'):
        try:
            dataset_root,manifest,_=selected(dataset)
            value=json.loads((dataset_root/manifest).read_text())
            allowed={'cv-m25-pilot-v1','cv-m25-pro-v1','cv-m27-youtube-review-v1','cv-m28-youtube-review-v1','cv-m31-large-gemini-dataset-v1'}
            max_frames=1000 if dataset=='m31' else 60 if dataset=='m28' else 48 if dataset=='m27' else 20
            if value['schema_version'] not in allowed or not value['frames'] or len(value['frames'])>max_frames:raise ValueError()
            if dataset=='m31':
                review=[row for row in value['frames'] if row.get('review_batch')=='m31_representative_180']
                if not 150<=len(review)<=200:raise ValueError()
                value={**value,'frames':review}
            shot_file=dataset_root/'shot_revisions.json'
            if shot_file.exists():
                latest={r['frame_id']:r for r in json.loads(shot_file.read_text())}
                for row in value['frames']:
                    if row['frame_id'] in latest:row['shot_type']=latest[row['frame_id']]['shot_type']
            return value
        except (OSError,ValueError,KeyError):raise HTTPException(503,'M25 pilot is not prepared or valid') from None
    def durable(path,value):
        temp=path.with_suffix('.tmp')
        try:
            with temp.open('w') as stream:
                json.dump(value,stream,indent=2,allow_nan=False);stream.flush();os.fsync(stream.fileno())
            temp.chmod(0o600);os.replace(temp,path)
        except OSError as error:
            temp.unlink(missing_ok=True)
            if error.errno==errno.ENOSPC:raise HTTPException(507,'Insufficient local storage to save this review; your browser draft is retained') from None
            raise
    def labels(dataset):
        dataset_root,_,_=selected(dataset);p=dataset_root/'human_revisions.json';return json.loads(p.read_text()) if p.exists() else []
    def find(fid,dataset):
        dataset_root,_,_=selected(dataset);value=batch(dataset);row=next((r for r in value['frames'] if r['frame_id']==fid),None)
        if row is None:raise HTTPException(404,'Unknown dataset frame')
        image=Path(row['image'])
        if not image.resolve().is_relative_to(dataset_root.resolve()) or digest(image)!=row['image_sha256']:raise HTTPException(503,'Dataset source image changed')
        return dataset_root,value,row
    @router.get('/batches')
    def batches():
        result=[]
        for dataset,(dataset_root,manifest,label) in collections.items():
            try:
                value=batch(dataset);result.append({'id':dataset,'label':label,'ready':True,'frames':len(value['frames']),'summary':value.get('summary',{})})
            except HTTPException:
                result.append({'id':dataset,'label':label,'ready':False,'frames':0})
        return {'batches':result}
    @router.get('/batch')
    def public(dataset:str='pilot'):
        dataset_root,manifest,_=selected(dataset);value=batch(dataset);value['revisions']=labels(dataset);value['dataset_fingerprint']=digest(dataset_root/manifest);value['dataset']=dataset;return value
    @router.get('/frames/{fid}/frame.jpg')
    def image(fid:str,dataset:str='pilot'):
        _,_,row=find(fid,dataset);return FileResponse(row['image'],media_type='image/png')
    @router.post('/frames/{fid}/shot')
    def shot(fid:str,body:ShotReview,dataset:str='pilot'):
        dataset_root,_,row=find(fid,dataset)
        with lock:
            path=dataset_root/'shot_revisions.json';history=json.loads(path.read_text()) if path.exists() else []
            history.append({'frame_id':fid,'image_sha256':row['image_sha256'],'saved_at_utc':datetime.now(timezone.utc).isoformat(),'revision':len(history)+1,**body.model_dump()});durable(path,history)
        return {'saved':True,'shot_type':body.shot_type}

    @router.post('/frames/{fid}/labels')
    def save(fid:str,body:DevelopmentLabel,dataset:str='pilot'):
        dataset_root,value,row=find(fid,dataset)
        if value.get('summary',{}).get('review_ready') is False:raise HTTPException(503,'This batch is waiting for its required M22 proposal run')
        if row.get('shot_type','broadcast_gameplay')!='broadcast_gameplay':raise HTTPException(422,'Only eligible broadcast gameplay frames may receive dataset labels')
        if body.task_id!=fid:raise HTTPException(422,'Frame identity mismatch')
        if body.bbox:
            x,y,w,h=body.bbox
            if not all(math.isfinite(v) for v in body.bbox) or x+w>row['width'] or y+h>row['height']:raise HTTPException(422,'Box outside source image')
        proposals={p['proposal_id']:p for p in row['proposals']}
        if set(body.reviewed_proposals)!=set(proposals) or len(body.reviewed_proposals)!=len(proposals):raise HTTPException(422,'Review every proposal first')
        if not set(body.rejected_proposals)<=set(proposals) or body.accepted_proposal in body.rejected_proposals:raise HTTPException(422,'Invalid proposal rejection')
        if body.accepted_proposal and (body.accepted_proposal not in proposals or list(body.bbox or [])!=proposals[body.accepted_proposal]['bbox']):raise HTTPException(422,'Accepted proposal does not match source box')
        with lock:
            revisions=labels(dataset);submitted=body.model_dump(mode='json')
            # A browser can retry after the server has durably written but before
            # its response arrives. Treat the identical latest review as success.
            previous=next((item for item in reversed(revisions) if item.get('task_id')==fid and item.get('reviewer_id')==submitted['reviewer_id']),None)
            if previous is not None and all(previous.get(key)==value for key,value in submitted.items()):
                return {'saved':True,'task_id':fid,'revision':previous['revision'],'idempotent':True}
            _,manifest,_=selected(dataset);revision={'revision':len(revisions)+1,'saved_at_utc':datetime.now(timezone.utc).isoformat(),'image_sha256':row['image_sha256'],'source_frame_id':fid,'original_reference':row.get('existing_reference'),'batch_sha256':digest(dataset_root/manifest),**submitted};revisions.append(revision)
            durable(dataset_root/'human_revisions.json',revisions)
        return {'saved':True,'task_id':fid,'revision':revision['revision']}
    return router
