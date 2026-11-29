"""Read-only M26 operational evaluation for a verified YouTube clip receipt.

This is deliberately not an accuracy report: it samples Azure-pinned clips,
checks byte hashes, decodes real frames, runs the frozen M25/M22 development
candidate as a proposal source, and verifies the M26 temporal input/model path.
Human labels are required before reporting precision, recall, events or passes.
"""
from __future__ import annotations
import argparse, hashlib, json, tempfile
from pathlib import Path
import cv2
import numpy as np
from azure.core import MatchConditions
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
from src.serving.cv import digest
from src.vision.football22.inference import FootballDetector
from src.vision.temporal26.model import ARCHITECTURE, build_model
from src.vision.temporal26.sampling import temporal_stack


def checked_download(blob, local: Path, expected: dict) -> str:
    props=blob.get_blob_properties()
    if props.size != expected['bytes'] or props.etag != expected['etag']: raise ValueError('Azure clip revision changed')
    value=hashlib.sha256(); total=0
    with local.open('wb') as output:
        for block in blob.download_blob(etag=props.etag,match_condition=MatchConditions.IfNotModified).chunks(): output.write(block); value.update(block); total+=len(block)
    if total != props.size or value.hexdigest() != expected['sha256']: raise ValueError('Azure clip SHA-256 mismatch')
    return props.etag


def contexts(video: Path) -> tuple[dict,list[tuple[int,list[np.ndarray]]]]:
    cap=cv2.VideoCapture(str(video)); fps=float(cap.get(cv2.CAP_PROP_FPS)); frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps > 0 or frames < 3: raise ValueError('Clip source clock unavailable')
    targets={max(2,min(frames-1,round(frames*fraction))) for fraction in (.25,.5,.75)}; history=[];result=[];index=0
    while True:
        ok,image=cap.read()
        if not ok: break
        history.append(image)
        if index in targets: result.append((index,list(history[-3:]) if len(history)>=3 else [image,image,image]))
        index+=1
    cap.release()
    if len(result) != len(targets): raise ValueError('Could not decode requested probe frames')
    return {'fps':fps,'frames':frames,'decoded_frames':index,'width':int(result[0][1][-1].shape[1]),'height':int(result[0][1][-1].shape[0])},result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--receipt',default='outputs/m26/youtube_vzpdt1jsasw_clip_upload.json');parser.add_argument('--output',default='outputs/m26/youtube_vzpdt1jsasw_operational_evaluation.json');args=parser.parse_args(argv)
    receipt=json.loads(Path(args.receipt).read_text()); checkpoint=Path('outputs/m25/training_v1/best.pt')
    if not checkpoint.exists(): raise ValueError('Local development-only M25 candidate is unavailable; do not substitute another model')
    checkpoint_sha=digest(checkpoint); config=json.loads(Path('configs/vision/cv_m22.json').read_text())
    detector=FootballDetector(checkpoint,checkpoint_sha,config); m26=build_model().to(detector.device).eval()
    credential=DefaultAzureCredential(); service=BlobServiceClient(receipt['account_url'],credential=credential); results=[]
    try:
        with tempfile.TemporaryDirectory(prefix='tactiq-m26-evaluate-') as temp:
            root=Path(temp)
            for clip in receipt['clips']:
                local=root/f"{clip['ordinal']:02d}.mp4"; blob=service.get_blob_client(receipt['container'],clip['blob']); etag=checked_download(blob,local,clip['metadata'])
                clock,samples=contexts(local); probes=[]
                for frame,images in samples:
                    baseline=detector.infer(images,frame)
                    import torch
                    with torch.inference_mode(): output=m26(torch.from_numpy(temporal_stack(images)).unsqueeze(0).to(detector.device))
                    probes.append({'frame':frame,'timestamp_seconds':frame/clock['fps'],'m22_development_candidate_raw_candidates':len(baseline['candidates']),
                        'm22_development_candidate_observation_eligible':sum(bool(x['observation_eligible']) for x in baseline['candidates']),
                        'm26_input_shape':[1,15,*images[-1].shape[:2]],'m26_output_shapes':{key:list(value.shape) for key,value in output.items()}})
                results.append({'id':clip['id'],'blob':clip['blob'],'etag':etag,'clock':clock,'probes':probes})
    finally:
        service.close();credential.close()
    report={'schema_version':'cv-m26-youtube-operational-evaluation-v1','receipt_sha256':digest(args.receipt),'clips':results,
            'proposal_model':{'name':'M25 M22-style development-only candidate','checkpoint_sha256':checkpoint_sha,'not_promoted':True},
            'm26_model':{'architecture':ARCHITECTURE,'weights':'untrained architecture smoke only; no M26 cross-match fit exists'},
            'interpretation':'Azure integrity/decode/model-path check only. No human labels: no precision, recall, localization, tracking, pass, goal, or soccer-statistics claim.'}
    Path(args.output).parent.mkdir(parents=True,exist_ok=True);Path(args.output).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'clips':len(results),'probes':sum(len(x['probes']) for x in results),'output':args.output},indent=2))


if __name__ == '__main__':main()
