"""Run the untrained M26 architecture over all frames of six Azure CV clips.

This validates six separate recording units, media integrity and full temporal
execution. Its output is operational diagnostics only: untrained activations
are never converted into labels, events, football statistics or training data.
"""
from __future__ import annotations
import hashlib, json, tempfile
from pathlib import Path
import cv2
import numpy as np
from azure.core import MatchConditions
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
from src.vision.temporal26.model import ARCHITECTURE, build_model
from src.vision.temporal26.sampling import temporal_stack

REGISTRY=Path('configs/training/cv_m26_youtube_sources.json')
PRIVATE_RECEIPT=Path('outputs/m26/youtube_vzpdt1jsasw_clip_upload.json')


def download(blob, entry, local):
    props=blob.get_blob_properties()
    if props.size <= 0 or props.etag != entry['etag']: raise ValueError('Pinned Azure source changed')
    h=hashlib.sha256(); total=0
    with local.open('wb') as stream:
        for block in blob.download_blob(etag=props.etag,match_condition=MatchConditions.IfNotModified).chunks(): stream.write(block);h.update(block);total+=len(block)
    if total != props.size or h.hexdigest()!=entry['sha256']: raise ValueError('Azure source SHA-256 mismatch')


def run_one(path, model, device):
    cap=cv2.VideoCapture(str(path));fps=float(cap.get(cv2.CAP_PROP_FPS));frames=0;history=[];peaks=[];above=0
    import torch
    with torch.inference_mode():
        while True:
            ok,image=cap.read()
            if not ok: break
            small=cv2.resize(image,(640,360),interpolation=cv2.INTER_AREA);history.append(small)
            if len(history)<3: history=[small]*3
            elif len(history)>3: history.pop(0)
            heat=model(torch.from_numpy(temporal_stack(history)).unsqueeze(0).to(device))['heatmap'].sigmoid()
            peak=float(heat.max().cpu());peaks.append(peak);above+=int(peak>=.05);frames+=1
    cap.release()
    if frames < 3 or not fps>0: raise ValueError('Unable to decode full clip')
    return {'frames':frames,'fps':fps,'input_geometry':[640,360],'heatmap_peak_min':float(min(peaks)),'heatmap_peak_mean':float(np.mean(peaks)),'heatmap_peak_max':float(max(peaks)),'frames_with_peak_at_or_above_0_05':above}


def main():
    registry=json.loads(REGISTRY.read_text());receipt=json.loads(PRIVATE_RECEIPT.read_text())
    if len(registry['recordings']) != len(receipt['clips']): raise ValueError('Public six-recording registry and private Azure receipt disagree')
    private={f"m26_youtube_{row['id']}":row for row in receipt['clips']}
    if set(private) != {row['recording_id'] for row in registry['recordings']}: raise ValueError('Public recording IDs do not match verified private receipt')
    credential=DefaultAzureCredential();service=BlobServiceClient(receipt['account_url'],credential=credential)
    import torch
    device='mps' if torch.backends.mps.is_available() else 'cpu';model=build_model().to(device).eval();results=[]
    try:
        with tempfile.TemporaryDirectory(prefix='tactiq-m26-full-') as temp:
            root=Path(temp)
            for entry in registry['recordings']:
                source=private[entry['recording_id']]; local=root/(entry['recording_id']+'.mp4');download(service.get_blob_client(receipt['container'],source['blob']),source['metadata'],local)
                results.append({'recording_id':entry['recording_id'],**run_one(local,model,device)})
    finally: service.close();credential.close()
    output=Path('outputs/m26/youtube_vzpdt1jsasw_full_m26_untrained.json');output.parent.mkdir(parents=True,exist_ok=True)
    report={'schema_version':'cv-m26-full-untrained-operational-v1','architecture':ARCHITECTURE,'device':device,'recordings':results,
            'total_frames':sum(row['frames'] for row in results),'interpretation':'Untrained architecture operational run. No decoded heatmap value is a ball detection; no labels, training, events, stats, tracking or model promotion result.'}
    output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'recordings':len(results),'frames':report['total_frames'],'output':str(output)},indent=2))


if __name__=='__main__':main()
