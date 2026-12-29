"""M27 audit guards: human-only rows, deduplication and match-split safety."""
import unittest
from src.vision.dataset27.audit import audit, split_manifest


def row(recording, group, state='visible', identified=True, frame=1):
    return {'recording_id':recording,'match_group':group,'state':state,'frame':frame,'source_video_sha256':recording,
            'image_sha256':recording+str(frame),'width':100,'height':50,'bbox':[1,2,3,4] if state=='visible' else None,
            'eligible_for_training':state!='uncertain','match_identity_status':'identified' if identified else 'unknown'}


class M27AuditTests(unittest.TestCase):
 def dataset(self, rows):return {'human_rows':rows,'unreviewed_recordings':[{'frames':12}],'protected_recordings':['giroud'],'policy':{'proposals_are_targets':False}}
 def test_counts_latest_human_frames_not_revisions(self):
  value=audit(self.dataset([row('a','known'),row('b','known','not_visible',frame=2),row('c','unknown','uncertain',False,3)]))
  self.assertEqual((value['unique_source_frames'],value['visible_ball_frames'],value['confirmed_not_visible_frames'],value['uncertain_frames']),(3,1,1,1));self.assertEqual(value['training_eligible_human_frames'],2)
 def test_unknown_names_cannot_satisfy_match_split(self):
  result=split_manifest(self.dataset([row('a','unknown-a',identified=False),row('b','unknown-b',identified=False)]));self.assertEqual(result['status'],'blocked')
 def test_whole_match_split_requires_three_identified_groups(self):
  rows=[row('a','match-a'),row('b','match-b'),row('c','match-c')];result=split_manifest(self.dataset(rows));self.assertEqual(result['status'],'eligible');self.assertEqual(result['sealed_test_match_group'],'match-c')
 def test_invalid_visible_box_fails_quality(self):
  item=row('a','known');item['bbox']=[99,0,5,2];self.assertFalse(audit(self.dataset([item]))['quality_passed'])
 def test_future_temporal_context_fails_quality(self):
  item=row('a','known',frame=3);item['dataset']='m27_latest_human_revision';item['temporal_context']=[{'frame':1},{'frame':2},{'frame':4}]
  self.assertFalse(audit(self.dataset([item]))['quality_passed'])
