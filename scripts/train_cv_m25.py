"""Train one development-only M22 candidate from completed M25 human reviews.

This deliberately refuses model proposals, protected clips, and unreviewed
frames.  Its validation split is time-separated within one match, not an
independent generalization test or a production-promotion gate.
"""
import json,os,random,time
from pathlib import Path

import numpy as np

from src.serving.cv import digest
from src.vision.football22.data import write

ROOT=Path('outputs/m25/training_v1')
SOURCES=((Path('outputs/m25/dataset_v1'),'pilot_20.json'),(Path('outputs/m25/dataset_v2'),'pro_20.json'))

def rows():
    result=[];sources={}
    for root,manifest in SOURCES:
        batch=json.loads((root/manifest).read_text());frame_by_id={r['frame_id']:r for r in batch['frames']}
        history=json.loads((root/'human_revisions.json').read_text()) if (root/'human_revisions.json').exists() else []
        latest={item['task_id']:item for item in history}
        for fid,label in latest.items():
            item=frame_by_id[fid]
            if item['recording_id']!='tottenham_arsenal_long' or item.get('split')!='unassigned':continue
            # Proposals are only review aids; human decisions are the sole labels.
            if label['state'] not in {'visible','not_visible','uncertain'}:raise ValueError('Unexpected human state')
            if label['state']=='visible' and not label['bbox']:raise ValueError('Visible review has no box')
            step=2;context=[]
            for previous in [item['frame']-2*step,item['frame']-step]:
                paths=list(root.glob(f'**/{fid}_{previous}.png'))
                if len(paths)!=1:raise ValueError('Missing unique verified temporal context for '+fid)
                context.append({'frame':previous,'path':str(paths[0]),'sha256':digest(paths[0])})
            image=Path(item['image'])
            if digest(image)!=item['image_sha256']:raise ValueError('Reviewed source image changed')
            context.append({'frame':item['frame'],'path':str(image),'sha256':item['image_sha256']})
            rejected={p['proposal_id']:p['bbox'] for p in item['proposals']}
            result.append({'recording_id':'tottenham_arsenal_long','frame':item['frame'],'timestamp':item['timestamp'],
                'state':label['state'],'bbox':label['bbox'],'context':context,'weight':1.,
                'negative_regions':[rejected[p] for p in label.get('rejected_proposals',[]) if p in rejected],
                'origin':'M25 completed human review only','review_revision':label['revision'],'reference_role':'development_only'})
        sources[str(root)]=digest(root/manifest)
    result.sort(key=lambda r:r['frame'])
    if len({r['frame'] for r in result})!=len(result):raise ValueError('Duplicate reviewed source frame across M25 batches')
    known=[r for r in result if r['state']!='uncertain']
    if len(result)<24 or sum(r['state']=='visible' for r in result)<20 or len(known)<20:raise ValueError('Too few completed human M25 labels')
    return result,sources

def split(all_rows):
    # Predetermined broad temporal holdout: no neighbouring review frames share
    # source time, but it remains the same original match and thus development-only.
    known=[r for r in all_rows if r['state']!='uncertain'];val=[r for i,r in enumerate(known) if i%5==2]
    train=[r for r in all_rows if r not in val]
    if not val or not any(r['state']=='visible' for r in val):raise ValueError('Temporal validation lacks visible ball')
    return train,val,{'layout':'every_fifth_known_reviewed_frame_after_source_time_sort','original_match_groups':['external_vibuxer_z4ny0atm95s8'],
        'independent_final_test':False,'warning':'All fitting and validation rows originate from one match; metrics do not establish cross-match generalization.',
        'training_frames':[r['frame'] for r in train],'validation_frames':[r['frame'] for r in val]}

def run(epochs=8):
    if not 1<=epochs<=12:raise ValueError('M25 bounded development training permits 1–12 epochs')
    import torch
    from torch.utils.data import DataLoader
    from src.vision.football22.model import ARCHITECTURE,TemporalFootballNet,detection_loss
    from src.vision.football22.training import TemporalSamples,matched_validation
    from src.vision.football22.inference import FootballDetector
    torch.set_num_threads(4);torch.manual_seed(20261128);random.seed(20261128);np.random.seed(20261128)
    root=ROOT;all_rows,source_snapshot=rows();train_rows,val_rows,split_meta=split(all_rows)
    initial=Path('outputs/m22/pretrained/resnet18-f37072fd.pth')
    if digest(initial)!='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec':raise ValueError('ImageNet initialization changed')
    config=json.loads(Path('configs/vision/cv_m22.json').read_text());dataset={'schema_version':'cv-m25-human-only-training-v1','sources':source_snapshot,'rows':all_rows,'split':split_meta,
        'proposal_training_policy':'M22/Gemini proposals are excluded from targets; only completed human revisions are used.',
        'reference_role':'development_only','independent_final_test_available':False}
    if root.exists():raise ValueError('Use a fresh M25 training root; do not overwrite a completed candidate')
    root.mkdir(parents=True);write(root/'dataset.json',dataset)
    manifest={'schema_version':'cv-m25-m22-candidate-v1','dataset_sha256':digest(root/'dataset.json'),'initial_checkpoint_sha256':digest(initial),'maximum_epochs':epochs,
        'device':'mps' if torch.backends.mps.is_available() else 'cpu','architecture':ARCHITECTURE,'split':split_meta,'reference_role':'development_only',
        'promotion':'forbidden_without_new_cross-match independent evaluation'.replace(' independent',' independent')}
    write(root/'manifest.json',manifest);device=manifest['device'];train=TemporalSamples(train_rows,True,repeats=6,seed=20261128);val=TemporalSamples(val_rows,False)
    loader=DataLoader(train,batch_size=2,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(20261128));validation=DataLoader(val,batch_size=1,num_workers=0)
    model=TemporalFootballNet(initial).to(device);model.freeze_early_backbone();heads=[];backbone=[]
    for name,param in model.named_parameters():
        if param.requires_grad:(backbone if name.startswith('backbone.') else heads).append(param)
    optimizer=torch.optim.AdamW([{'params':backbone,'lr':.0001},{'params':heads,'lr':.001}],weight_decay=.0005);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs)
    best_key=(-1.,0.,-float('inf'));history=[];best_path=root/'best.pt';started=time.perf_counter()
    for epoch in range(epochs):
        train.epoch=epoch;model.train();model.freeze_early_backbone();losses=[]
        for x,target in loader:
            x=x.to(device);target={key:value.to(device) for key,value in target.items()};optimizer.zero_grad(set_to_none=True);loss,_=detection_loss(model(x),target)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();losses.append(float(loss.detach().cpu()))
        model.eval();values=[]
        with torch.inference_mode():
            for x,target in validation:values.append(float(detection_loss(model(x.to(device)),{key:value.to(device) for key,value in target.items()})[0].cpu()))
        detection=matched_validation(model,val_rows,config,device);value=float(np.mean(values));key=(detection['f1'] or 0.,detection['precision'] or 0.,-value)
        history.append({'epoch':epoch+1,'training_loss':float(np.mean(losses)),'validation_loss':value,'validation_detection':detection})
        state={'architecture':ARCHITECTURE,'model':{key:value.detach().cpu() for key,value in model.state_dict().items()},'epoch':epoch,
            'split':{'target_labels_used_for_fitting_or_early_stopping':False,**split_meta},'training_manifest_sha256':digest(root/'manifest.json'),'dataset_sha256':digest(root/'dataset.json'),
            'original_annotations_sha256':digest(root/'dataset.json'),'m22_annotation_snapshot_sha256':None,'weak_training':None,'history':history}
        if key>best_key:best_key=key;torch.save(state,best_path)
        scheduler.step();write(root/'history.json',history);print('M25 TRAIN',history[-1],flush=True)
    if not best_path.exists():raise ValueError('No candidate checkpoint')
    candidate=FootballDetector(best_path,digest(best_path),config,device=device);candidate_score=matched_validation(candidate.model,val_rows,config,device)
    baseline_path=Path('outputs/m24/inputs_v1/model/m22_giroud.pth');baseline=FootballDetector(baseline_path,digest(baseline_path),config,device=device)
    baseline_score=matched_validation(baseline.model,val_rows,config,device)
    result={'checkpoint':str(best_path),'checkpoint_sha256':digest(best_path),'epochs':len(history),'seconds':time.perf_counter()-started,'train_rows':len(train_rows),'validation_rows':len(val_rows),'visible_train_rows':sum(r['state']=='visible' for r in train_rows),'visible_validation_rows':sum(r['state']=='visible' for r in val_rows),'candidate_validation':candidate_score,'frozen_m22_baseline_validation':baseline_score,
        'interpretation':'Same-match temporal development holdout only. No promotion, production integration, or generalization claim.'}
    write(root/'result.json',result);print(result,flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=8);args=parser.parse_args();run(args.epochs)
