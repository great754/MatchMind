"""Import the six user-permitted M28 YouTube intervals as verified Azure clips."""
from __future__ import annotations
import argparse, hashlib, json, os, shlex, shutil, subprocess, tempfile
from datetime import datetime, timezone
from pathlib import Path
from azure.core import MatchConditions
from azure.core.exceptions import ResourceExistsError
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContentSettings

ACCOUNT_URL='https://tactiqaistorage.blob.core.windows.net'; CONTAINER='soccertrack-v2'; VIDEO_ID='ZOlPfrLRV4A'
CLIPS=(('01_05_01_21',65,81),('02_03_02_16',123,136),('02_51_03_05',171,185),('03_33_03_55',213,235),('04_24_04_43',264,283),('05_23_05_36',323,336))

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def call(command): subprocess.run(command,check=True)

def probe(path):
    value=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration:stream=codec_type,width,height,r_frame_rate','-of','json',str(path)],text=True)); duration=float(value['format']['duration'])
    if duration<=0:raise ValueError('Clip has no finite duration')
    return value

def readback(blob,size,sha):
    props=blob.get_blob_properties()
    if props.size!=size:raise ValueError('Azure size differs from local clip')
    h=hashlib.sha256(); total=0
    for part in blob.download_blob(etag=props.etag,match_condition=MatchConditions.IfNotModified).chunks():h.update(part);total+=len(part)
    if total!=size or h.hexdigest()!=sha:raise ValueError('Azure full-content SHA-256 verification failed')
    return {'etag':props.etag,'bytes':total,'sha256':sha}

def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--url',required=True);parser.add_argument('--receipt',default='outputs/m28/youtube_zolpfrlrv4a_clip_upload.json');parser.add_argument('--registry',default='configs/training/cv_m28_youtube_sources.json');args=parser.parse_args(argv)
    if VIDEO_ID not in args.url:raise ValueError('Importer is pinned to the explicitly permitted video ID')
    receipt=Path(args.receipt); registry=Path(args.registry)
    if receipt.exists() or registry.exists():raise ValueError('Choose fresh receipt and registry paths; never overwrite a source record')
    downloader=shlex.split(os.environ.get('TACTIQ_YTDLP_COMMAND','')) or [shutil.which('yt-dlp')]
    if not downloader[0]:raise ValueError('yt-dlp is unavailable')
    credential=DefaultAzureCredential();service=BlobServiceClient(ACCOUNT_URL,credential=credential);entries=[]
    try:
        with tempfile.TemporaryDirectory(prefix='tactiq-m28-youtube-') as raw:
            work=Path(raw);template=work/'source.%(ext)s'
            call([*downloader,'--no-playlist','--no-progress','--merge-output-format','mp4','--format','bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b','--output',str(template),args.url])
            found=list(work.glob('source.*'))
            if len(found)!=1 or found[0].suffix.lower()!='.mp4':raise ValueError('Expected one MP4 from permitted source')
            source=found[0];source_sha=digest(source);source_probe=probe(source)
            for ordinal,(clip_id,start,end) in enumerate(CLIPS,1):
                local=work/(f'{ordinal:02d}_{clip_id}.mp4')
                call(['ffmpeg','-y','-v','error','-i',str(source),'-ss',str(start),'-t',str(end-start),'-map','0:v:0?','-map','0:a:0?','-c:v','libx264','-preset','veryfast','-crf','20','-c:a','aac','-movflags','+faststart',str(local)])
                info=probe(local)
                if abs(float(info['format']['duration'])-(end-start))>.35:raise ValueError('Exact clip duration verification failed')
                sha=digest(local);size=local.stat().st_size;name=f'cv/m28/youtube_{VIDEO_ID}/clips/{ordinal:02d}_{clip_id}/{sha}.mp4';blob=service.get_blob_client(CONTAINER,name)
                try:
                    with local.open('rb') as stream:blob.upload_blob(stream,overwrite=False,content_settings=ContentSettings(content_type='video/mp4'),metadata={'sha256':sha,'recording_id':f'm28_youtube_{clip_id}','source_video_id':VIDEO_ID,'clip_start_seconds':str(start),'clip_end_seconds':str(end),'m28_role':'human_review_only'})
                    action='uploaded'
                except ResourceExistsError:action='existing'
                verified=readback(blob,size,sha);video=next(stream for stream in info['streams'] if stream['codec_type']=='video');fps=eval(video['r_frame_rate'],{'__builtins__':{}},{})
                entries.append({'ordinal':ordinal,'id':clip_id,'recording_id':f'm28_youtube_{clip_id}','start_seconds':start,'end_seconds':end,'duration_seconds':end-start,'source_video_id':VIDEO_ID,'source_sha256':source_sha,'blob':name,'action':action,'probe':info,'metadata':verified,'fps':fps,'frames':round(fps*(end-start)),'width':video['width'],'height':video['height']})
    finally:service.close();credential.close()
    receipt.parent.mkdir(parents=True,exist_ok=True);receipt.write_text(json.dumps({'schema_version':'cv-m28-youtube-clip-upload-v1','created_at_utc':datetime.now(timezone.utc).isoformat(),'account_url':ACCOUNT_URL,'container':CONTAINER,'source_video_id':VIDEO_ID,'source_url_sha256':hashlib.sha256(args.url.encode()).hexdigest(),'source_probe':source_probe,'clips':entries,'role':'human-review-only; not labels, training, serving registration, or promotion'},indent=2)+'\n')
    public={'schema_version':'cv-m28-youtube-source-registry-v1','role':'six distinct permitted CV recording units for M28 human review; not independent matches, labels, fitting, serving, or promotion','source_video_id':VIDEO_ID,'match_group':f'youtube_{VIDEO_ID.lower()}_unverified','match_identity_confirmed':False,'recordings':[{key:row[key] for key in ('recording_id','start_seconds','end_seconds','frames','fps','width','height')} for row in entries]}
    registry.parent.mkdir(parents=True,exist_ok=True);registry.write_text(json.dumps(public,indent=2)+'\n');print(json.dumps({'receipt':str(receipt),'registry':str(registry),'clips':len(entries),'bytes':sum(row['metadata']['bytes'] for row in entries)},indent=2))

if __name__=='__main__':main()
