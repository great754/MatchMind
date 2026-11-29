"""M26 label audit and match-level split gate.

Only completed human M25 revisions are accepted.  M22/Gemini proposal boxes are
review aids, never targets; uncertain human frames are retained but never used
as negative supervision.  Protected recordings are excluded before splitting.
"""
from __future__ import annotations
import json
from pathlib import Path

PROTECTED_RECORDINGS = frozenset({'giroud'})


def latest_human_rows(sources=((Path('outputs/m25/dataset_v1'),'pilot_20.json'),(Path('outputs/m25/dataset_v2'),'pro_20.json'))) -> list[dict]:
    rows=[]
    for root, manifest in sources:
        batch=json.loads((root/manifest).read_text()); by_id={row['frame_id']:row for row in batch['frames']}
        history=json.loads((root/'human_revisions.json').read_text()) if (root/'human_revisions.json').exists() else []
        latest={row['task_id']:row for row in history}
        for task_id, human in latest.items():
            item=by_id[task_id]
            if human.get('state') not in {'visible','not_visible','uncertain'}: raise ValueError('M26 accepts only completed human visibility decisions')
            if human['state']=='visible' and not human.get('bbox'): raise ValueError('Visible human decision lacks box')
            rows.append({'recording_id':item['recording_id'],'match_group':item.get('match_id') or item.get('original_match_group') or 'unknown',
                         'frame':item['frame'],'state':human['state'],'bbox':human.get('bbox'),'image':item['image'],
                         'source':'completed_human_m25_revision','review_revision':human.get('revision')})
    return sorted(rows,key=lambda row:(row['match_group'],row['recording_id'],row['frame']))


def audit(rows: list[dict]) -> dict:
    groups=sorted({row['match_group'] for row in rows}); protected=[row for row in rows if row['recording_id'] in PROTECTED_RECORDINGS]
    return {'rows':len(rows),'visible':sum(row['state']=='visible' for row in rows),'not_visible':sum(row['state']=='not_visible' for row in rows),
            'uncertain':sum(row['state']=='uncertain' for row in rows),'original_match_groups':groups,'groups_count':len(groups),
            'protected_rows_excluded':len(protected),'proposal_targets_used':False,
            'uncertain_negative_supervision':False}


def split_by_match(rows: list[dict], *, minimum_groups: int = 3) -> dict:
    usable=[row for row in rows if row['recording_id'] not in PROTECTED_RECORDINGS]
    groups=sorted({row['match_group'] for row in usable})
    if len(groups) < minimum_groups:
        raise ValueError(f'M26 cross-match split blocked: need {minimum_groups} independently original-match groups, found {len(groups)} ({groups})')
    test, validation = groups[-1], groups[-2]
    train_groups=set(groups[:-2])
    return {'train':[row for row in usable if row['match_group'] in train_groups], 'validation':[row for row in usable if row['match_group']==validation],
            'test':[row for row in usable if row['match_group']==test], 'metadata':{'split':'whole-original-match','train_groups':sorted(train_groups),'validation_group':validation,'test_group':test,'protected_recordings':sorted(PROTECTED_RECORDINGS)}}
