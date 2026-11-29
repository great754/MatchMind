"""Create exact, content-addressed M26 YouTube evaluation clips in Azure.

The source is downloaded once into a temporary directory.  Only the explicitly
requested clips are re-encoded and uploaded, create-only, to soccertrack-v2.
Every completed upload receives an ETag-pinned full SHA-256 readback check.
This is an evaluation-source importer, not a training-label or serving registry.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from azure.core import MatchConditions
from azure.core.exceptions import ResourceExistsError
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContentSettings

ACCOUNT_URL = 'https://tactiqaistorage.blob.core.windows.net'
CONTAINER = 'soccertrack-v2'
VIDEO_ID = 'VzpDt1JsASw'
CLIPS = (
    ('01_22_01_35', 82, 95), ('02_10_02_20', 130, 140), ('02_34_02_46', 154, 166),
    ('04_06_04_15', 246, 255), ('07_00_07_10', 420, 430), ('04_56_05_10', 296, 310),
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''): value.update(block)
    return value.hexdigest()


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def probe(path: Path) -> dict:
    output = subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration:stream=codec_type,width,height,r_frame_rate','-of','json',str(path)], text=True)
    value = json.loads(output); duration=float(value['format']['duration'])
    if duration <= 0: raise ValueError('Clip has no finite duration')
    return value


def source_download(url: str, work: Path) -> Path:
    template = work/'source.%(ext)s'
    # Use the project's pinned interpreter so a fresh extractor update is not
    # accidentally bypassed by an older globally installed executable.
    run([sys.executable,'-m','yt_dlp','--no-playlist','--no-progress','--merge-output-format','mp4','--format','bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b', '--output',str(template),url])
    found = list(work.glob('source.*'))
    if len(found) != 1 or found[0].suffix.lower() != '.mp4': raise ValueError('Expected one MP4 from the permitted source')
    return found[0]


def exact_clip(source: Path, target: Path, start: int, end: int) -> dict:
    # Put -ss after input so boundaries are decoded accurately. Re-encoding is
    # intentional: stream-copy keyframes could shift a one-second clip.
    run(['ffmpeg','-y','-v','error','-i',str(source),'-ss',str(start),'-t',str(end-start),'-map','0:v:0?','-map','0:a:0?',
         '-c:v','libx264','-preset','veryfast','-crf','20','-c:a','aac','-movflags','+faststart',str(target)])
    info=probe(target)
    if abs(float(info['format']['duration'])-(end-start)) > .35: raise ValueError('Exact clip duration verification failed')
    return info


def readback(blob, expected_bytes: int, expected_sha: str) -> dict:
    props=blob.get_blob_properties()
    if props.size != expected_bytes: raise ValueError('Azure size differs from local clip')
    value=hashlib.sha256(); total=0
    for chunk in blob.download_blob(etag=props.etag,match_condition=MatchConditions.IfNotModified).chunks(): value.update(chunk); total+=len(chunk)
    if total != expected_bytes or value.hexdigest() != expected_sha: raise ValueError('Azure full-content SHA-256 verification failed')
    return {'etag':props.etag,'bytes':total,'sha256':expected_sha}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',required=True,help='Permitted YouTube source URL')
    parser.add_argument('--output',default='outputs/m26/youtube_vzpdt1jsasw_clip_upload.json')
    args=parser.parse_args(argv)
    if VIDEO_ID not in args.url: raise ValueError('This importer is pinned to the approved video ID')
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists(): raise ValueError('Preserve the existing M26 upload receipt; choose a fresh path only after investigation')
    credential=DefaultAzureCredential(); service=BlobServiceClient(ACCOUNT_URL,credential=credential)
    entries=[]
    try:
        with tempfile.TemporaryDirectory(prefix='tactiq-m26-youtube-') as temp:
            work=Path(temp); source=source_download(args.url,work); source_sha=digest(source); source_info=probe(source)
            for ordinal,(name,start,end) in enumerate(CLIPS,1):
                local=work/f'{ordinal:02d}_{name}.mp4'; info=exact_clip(source,local,start,end); sha=digest(local); size=local.stat().st_size
                blob_name=f'cv/m26/youtube_{VIDEO_ID}/clips/{ordinal:02d}_{name}/{sha}.mp4'; blob=service.get_blob_client(CONTAINER,blob_name)
                try:
                    with local.open('rb') as stream:
                        blob.upload_blob(stream,overwrite=False,content_settings=ContentSettings(content_type='video/mp4'),metadata={'sha256':sha,'source_video_id':VIDEO_ID,'clip_start_seconds':str(start),'clip_end_seconds':str(end),'m26_role':'evaluation_only'})
                    action='uploaded'
                except ResourceExistsError: action='existing'
                verified=readback(blob,size,sha)
                entries.append({'ordinal':ordinal,'id':name,'start_seconds':start,'end_seconds':end,'duration_seconds':end-start,'source_video_id':VIDEO_ID,
                                'source_sha256':source_sha,'blob':blob_name,'action':action,'probe':info,'metadata':verified})
    finally:
        service.close(); credential.close()
    receipt={'schema_version':'cv-m26-youtube-clip-upload-v1','created_at_utc':datetime.now(timezone.utc).isoformat(),'account_url':ACCOUNT_URL,'container':CONTAINER,
             'source_video_id':VIDEO_ID,'source_url_sha256':hashlib.sha256(args.url.encode()).hexdigest(),'source_probe':source_info,'clips':entries,
             'role':'evaluation_only; no human labels, training, serving registration, or production promotion'}
    output.write_text(json.dumps(receipt,indent=2)+'\n'); print(json.dumps({'receipt':str(output),'clips':len(entries),'bytes':sum(row['metadata']['bytes'] for row in entries)},indent=2))


if __name__ == '__main__': main()
