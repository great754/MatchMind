"""Audit and export existing human football-ball labels for M27.

M22's consolidated development dataset is the authoritative representation of
its original and completed-review labels. M25 contributes only latest human
revisions. Proposal boxes, weak labels and unreviewed M26 clips remain outside
the authoritative target set.
"""
from __future__ import annotations
import collections
import json
import math
from pathlib import Path
from src.serving.cv import digest

M22 = Path('outputs/m22/data_review_v1/dataset.json')
M22_TEMPORAL = Path('outputs/m22/temporal_data_review_v1/dataset.json')
M25 = ((Path('outputs/m25/dataset_v1'), 'pilot_20.json'), (Path('outputs/m25/dataset_v2'), 'pro_20.json'))
M27_REVIEW = (Path('outputs/m27/youtube_v1'), 'm27_youtube_48.json')
M26_REGISTRY = Path('configs/training/cv_m26_youtube_sources.json')
PROTECTED = frozenset({'giroud'})


def _read(path: Path): return json.loads(path.read_text())


def _box_ok(box, width, height):
    return isinstance(box, (list, tuple)) and len(box) == 4 and all(math.isfinite(float(v)) for v in box) and box[0] >= 0 and box[1] >= 0 and box[2] > 0 and box[3] > 0 and box[0] + box[2] <= width and box[1] + box[3] <= height


def _m22_rows(m22=M22, temporal=M22_TEMPORAL):
    base = _read(Path(m22)); context = _read(Path(temporal))
    indexed = {(row['recording_id'], row['frame']): row for row in context['rows'] if not row.get('weak_supervision')}
    rows = []
    for row in base['rows']:
        source = base['sources'][row['recording_id']]; key = (row['recording_id'], row['frame'])
        if key not in indexed: raise ValueError('M22 human row has no temporal context')
        item = dict(row)
        item.update(dataset='m22_consolidated_human', review_status='human_reviewed', source_match_identity=None,
                    match_group='unknown:'+row['recording_id'], match_identity_status='unknown', temporal_context=indexed[key]['context'],
                    width=source['width'], height=source['height'], eligible_for_training=row['state'] != 'uncertain')
        rows.append(item)
    return rows


def _m25_rows(sources=M25):
    rows=[]
    for root, manifest in sources:
        batch=_read(root/manifest); by_id={row['frame_id']:row for row in batch['frames']}
        history=_read(root/'human_revisions.json') if (root/'human_revisions.json').exists() else []
        latest={row['task_id']:row for row in history}
        for task_id, human in latest.items():
            item=by_id.get(task_id)
            if item is None: raise ValueError('M25 revision references unknown frame')
            state=human['state']; source=batch['sources'][item['recording_id']]
            if state=='visible' and not _box_ok(human.get('bbox'),item['width'],item['height']): raise ValueError('Invalid visible M25 box')
            if state!='visible' and human.get('bbox') is not None: raise ValueError('Non-visible M25 row carries a box')
            step=max(1,round(float(source['fps'])/25))
            context=[]
            for frame in (max(0,item['frame']-2*step),max(0,item['frame']-step),item['frame']):
                paths=[p for p in root.glob(f'**/{task_id}_{frame}.png')]
                if frame==item['frame']: paths=[Path(item['image'])]
                if len(paths)!=1: raise ValueError('M25 temporal context is missing or ambiguous')
                context.append({'frame':frame,'path':str(paths[0])})
            rows.append({'dataset':'m25_latest_human_revision','recording_id':item['recording_id'],'frame':item['frame'],'timestamp':item['timestamp'],
                         'source_video_sha256':source['sha256'],'path':item['image'],'image_sha256':item['image_sha256'],'state':state,'bbox':human.get('bbox'),
                         'origin':'completed_human_m25_revision','model_assisted':True,'review_status':'human_reviewed','review_revision':human['revision'],
                         'revision_history_count':sum(r.get('task_id')==task_id for r in history),'source_match_identity':'Tottenham–Arsenal','match_group':item.get('original_match_group','unknown'),
                         'match_identity_status':'identified','temporal_context':context,'width':item['width'],'height':item['height'],'eligible_for_training':state!='uncertain'})
    return rows


def _m27_rows(source=M27_REVIEW):
    """Read only completed M27 human decisions; proposals never enter targets."""
    root, manifest = source; root=Path(root); path=root/manifest
    if not path.exists(): return []
    batch=_read(path)
    if batch.get('schema_version')!='cv-m27-youtube-review-v1': raise ValueError('Unexpected M27 review manifest')
    history=_read(root/'human_revisions.json') if (root/'human_revisions.json').exists() else []
    by_id={row['frame_id']:row for row in batch['frames']}; latest={row['task_id']:row for row in history}; rows=[]
    for task_id,human in latest.items():
        item=by_id.get(task_id)
        if item is None: raise ValueError('M27 revision references unknown frame')
        state=human['state']
        if state=='visible' and not _box_ok(human.get('bbox'),item['width'],item['height']): raise ValueError('Invalid visible M27 box')
        if state!='visible' and human.get('bbox') is not None: raise ValueError('Non-visible M27 row carries a box')
        image=Path(item['image'])
        if not image.resolve().is_relative_to(root.resolve()) or digest(image)!=item['image_sha256']: raise ValueError('M27 source image changed')
        context=item.get('context',[])
        if len(context)!=3 or [entry.get('frame') for entry in context] != [item['frame']-2,item['frame']-1,item['frame']]: raise ValueError('M27 temporal context is not past-only t-2,t-1,t')
        for entry in context:
            context_path=Path(entry['path'])
            if not context_path.resolve().is_relative_to(root.resolve()) or digest(context_path)!=entry.get('sha256'): raise ValueError('M27 temporal context changed')
        source_info=batch['sources'][item['recording_id']]
        rows.append({'dataset':'m27_latest_human_revision','recording_id':item['recording_id'],'frame':item['frame'],'timestamp':item['timestamp'],
                     'source_video_sha256':source_info['sha256'],'path':item['image'],'image_sha256':item['image_sha256'],'state':state,'bbox':human.get('bbox'),
                     'origin':'completed_human_m27_revision','model_assisted':True,'review_status':'human_reviewed','review_revision':human['revision'],
                     'revision_history_count':sum(record.get('task_id')==task_id for record in history),'source_match_identity':None,'match_group':'unknown:'+item['original_match_group'],
                     'match_identity_status':'unknown','temporal_context':context,'width':item['width'],'height':item['height'],'eligible_for_training':state!='uncertain'})
    return rows


def _m26_unreviewed(registry=M26_REGISTRY):
    value=_read(Path(registry)); return [{'recording_id':r['recording_id'],'frames':r['frames'],'fps':r['fps'],'source_video_id':value['source_video_id'],
        'match_group':value['match_group'],'match_identity_status':'unknown','review_status':'unreviewed','eligible_for_training':False} for r in value['recordings']]


def assemble(*, m22=M22, temporal=M22_TEMPORAL, m25=M25, m27_review=M27_REVIEW, m26_registry=M26_REGISTRY):
    rows=_m22_rows(m22,temporal)+_m25_rows(m25)+_m27_rows(m27_review)
    keys=[(row['source_video_sha256'],row['frame']) for row in rows]
    if len(keys)!=len(set(keys)): raise ValueError('Duplicate human source frame across M27 inputs')
    review_root,review_manifest=m27_review; prepared=_read(Path(review_root)/review_manifest) if (Path(review_root)/review_manifest).exists() else {'frames':[]}; reviewed={row['task_id'] for row in (_read(Path(review_root)/'human_revisions.json') if (Path(review_root)/'human_revisions.json').exists() else [])}
    return {'human_rows':sorted(rows,key=lambda r:(r['match_group'],r['recording_id'],r['frame'])),'unreviewed_recordings':_m26_unreviewed(m26_registry),'unreviewed_m27_review_frames':sum(row['frame_id'] not in reviewed for row in prepared['frames']),
            'protected_recordings':sorted(PROTECTED),'policy':{'proposals_are_targets':False,'weak_labels_are_targets':False,'uncertain_negative_supervision':False,'giroud_fitting_forbidden':True}}


def audit(dataset):
    rows=dataset['human_rows']; by_state=collections.Counter(row['state'] for row in rows); by_recording=collections.Counter(row['recording_id'] for row in rows)
    by_group=collections.defaultdict(lambda: {'reviewed_frames':0,'recording_units':set(),'identified':None})
    for row in rows:
        group=by_group[row['match_group']];group['reviewed_frames']+=1;group['recording_units'].add(row['recording_id']);group['identified']=row['match_identity_status']=='identified'
    exact_images=len({row['image_sha256'] for row in rows}); near=[]
    for recording in sorted(by_recording):
        frames=sorted(row['frame'] for row in rows if row['recording_id']==recording)
        near.extend({'recording_id':recording,'left':a,'right':b} for a,b in zip(frames,frames[1:]) if b-a<=2)
    invalid=[row['recording_id']+':'+str(row['frame']) for row in rows if row['state']=='visible' and not _box_ok(row['bbox'],row['width'],row['height'])]
    invalid_context=[row['recording_id']+':'+str(row['frame']) for row in rows if row.get('dataset')=='m27_latest_human_revision' and (len(row.get('temporal_context',[]))!=3 or [entry.get('frame') for entry in row['temporal_context']]!=[row['frame']-2,row['frame']-1,row['frame']])]
    groups={key:{**value,'recording_units':sorted(value['recording_units'])} for key,value in by_group.items()}
    known=[key for key,value in groups.items() if value['identified']]
    return {'schema_version':'cv-m27-audit-v1','unique_source_frames':len(rows),'human_reviewed_frames':len(rows),'visible_ball_frames':by_state['visible'],
            'confirmed_not_visible_frames':by_state['not_visible'],'uncertain_frames':by_state['uncertain'],'unreviewed_m26_recording_units':len(dataset['unreviewed_recordings']),
            'unreviewed_m26_frames':sum(row['frames'] for row in dataset['unreviewed_recordings']),'unreviewed_m27_review_frames':dataset.get('unreviewed_m27_review_frames',0),'duplicate_source_frames':0,'duplicate_images':len(rows)-exact_images,
            'nearby_frame_pairs_within_two_frames':len(near),'nearby_frame_pairs_sample':near[:20],'invalid_boxes':invalid,'by_recording':dict(sorted(by_recording.items())),
            'by_match_group':groups,'independently_identified_match_groups':known,'independently_identified_match_count':len(known),
            'training_eligible_human_frames':sum(bool(row['eligible_for_training']) for row in rows),'policy':dataset['policy'],
            'invalid_temporal_context':invalid_context,'quality_passed':not invalid and not invalid_context and len(keys := {(row['source_video_sha256'],row['frame']) for row in rows})==len(rows),
            'limitations':['M22 short-source original-match identities are unknown and cannot be treated as independent match groups.','Six M26 YouTube clips are unreviewed and one source video; they are not labels or independent matches.','Consecutive M22 review frames require later diversity-aware selection, not random splitting.']}


def split_manifest(dataset):
    groups=collections.defaultdict(list)
    for row in dataset['human_rows']:
        if row['recording_id'] not in PROTECTED: groups[row['match_group']].append(row)
    identified=[group for group,rows in groups.items() if all(row['match_identity_status']=='identified' for row in rows)]
    if len(identified)<3:
        return {'status':'blocked','reason':'Need at least three independently identified original matches for train/development/sealed-test; unknown recording names cannot substitute.',
                'identified_match_groups':identified,'all_groups':{group:len(rows) for group,rows in groups.items()},'protected_recordings':sorted(PROTECTED)}
    ordered=sorted(identified); return {'status':'eligible','train_match_groups':ordered[:-2],'development_match_group':ordered[-2],'sealed_test_match_group':ordered[-1],
                                       'protected_recordings':sorted(PROTECTED)}
