"""M26 temporal/tracking behavior, independent of optional torch runtime."""
import unittest
import numpy as np
from src.vision.temporal26.sampling import context_indices, history_spacing, temporal_stack
from src.vision.temporal26.tracking import BallTrack
from src.vision.temporal26.linking import link_candidates, camera_translation
from src.vision.temporal26.evaluation import frame_metrics, tracking_metrics
from src.vision.temporal26.dataset import audit, split_by_match
from src.vision.temporal26.supervision import targets
from src.vision.temporal26.visualize import comparison_panel


class TestSampling(unittest.TestCase):
 def test_past_only_boundary_and_spacing(self):
  self.assertEqual(history_spacing(50),2);self.assertEqual(context_indices(0,50,[0,0,0]),(0,0,0));self.assertEqual(context_indices(4,50,[0]*5),(0,2,4));self.assertEqual(context_indices(3,50,[0,0,1,1]),(2,2,3))
 def test_rgb_motion_stack(self):
  a=np.zeros((2,3,3),np.uint8);b=np.full_like(a,100);c=np.full_like(a,200);stack=temporal_stack([a,b,c]);self.assertEqual(stack.shape,(15,2,3));self.assertTrue(np.allclose(stack[9],(100/255+1)/2));self.assertTrue(np.allclose(stack[12],(100/255+1)/2))
 def test_rejects_future_unsafe_input(self):
  with self.assertRaises(ValueError):context_indices(3,25,[0,0])


class TestTracking(unittest.TestCase):
 def test_gate_prediction_and_interpolation_are_distinct(self):
  track=BallTrack(maximum_missing=3);self.assertEqual(track.step(0,[{'id':'a','center':[10,10],'confidence':.9}]).state,'OBSERVED');self.assertEqual(track.step(1,[]).state,'PREDICTED');self.assertEqual(track.step(2,[{'id':'b','center':[14,10],'confidence':.9}]).state,'OBSERVED');points=track.interpolate_short_gaps();self.assertEqual(points[1].state,'INTERPOLATED');self.assertEqual(points[1].support_frames,(0,2))
 def test_occlusion_allows_bounded_extra_prediction(self):
  track=BallTrack(maximum_missing=1,occlusion_missing=3);track.step(0,[{'center':[10,10],'confidence':.9}]);self.assertEqual(track.step(1,[],player_boxes=[(0,0,20,20)]).state,'PREDICTED');self.assertEqual(track.step(2,[],player_boxes=[(0,0,20,20)]).state,'PREDICTED')
 def test_reacquisition_needs_strong_visual_candidate(self):
  track=BallTrack(maximum_missing=1);track.step(0,[{'center':[10,10],'confidence':.9}]);track.step(1,[]);track.step(2,[]);self.assertEqual(track.step(3,[{'center':[300,300],'confidence':.4}]).state,'LOST');self.assertEqual(track.step(4,[{'center':[300,300],'confidence':.9}]).state,'OBSERVED')


class TestOfflineAndMetrics(unittest.TestCase):
 def test_camera_compensated_link(self):
  linked=link_candidates([[{'center':[10,5],'confidence':.9}],[{'center':[20,5],'confidence':.9}]],translations=[(10,0)],gate_px=2);self.assertIsNotNone(linked[0]);self.assertIsNotNone(linked[1]);self.assertEqual(camera_translation(np.array([[1,1]]),np.array([[3,4]])),(2.,3.))
 def test_metrics_exclude_predicted_points(self):
  score=frame_metrics([{'state':'visible','center':[0,0]},{'state':'not_visible'}],[{'state':'PREDICTED','center':[0,0]},{'state':'OBSERVED','center':[1,1]}],tolerance_px=5);self.assertEqual((score['tp'],score['fp'],score['fn']),(0,1,1));self.assertEqual(score['metric_policy'],'observed visual candidates only; predicted/interpolated points excluded')
 def test_tracking_metrics(self):
  track=BallTrack();track.step(0,[{'center':[0,0],'confidence':.9}]);track.step(1,[]);self.assertEqual(tracking_metrics(track.points,{0,1})['observed_frames'],1)
 def test_targets_respect_uncertainty_and_panel_is_provenance_coloured(self):
  self.assertEqual(float(targets('uncertain',None,(40,80))['valid'].sum()),0.);self.assertEqual(float(targets('not_visible',None,(40,80))['valid'].sum()),200.)
  panel=comparison_panel(np.zeros((40,80,3),np.uint8),[{'bbox':[1,2,3,4]}],[{'bbox':[2,3,4,5]}]);self.assertEqual(panel.shape,(40,240,3))


class TestDatasetGate(unittest.TestCase):
 def test_one_group_is_blocked(self):
  rows=[{'recording_id':'tottenham','match_group':'match_a','state':'visible'}]
  self.assertEqual(audit(rows)['groups_count'],1)
  with self.assertRaisesRegex(ValueError,'cross-match split blocked'):split_by_match(rows)
 def test_match_split_and_protected_exclusion(self):
  rows=[{'recording_id':'a','match_group':g,'state':'visible'} for g in ('a','b','c')]+[{'recording_id':'giroud','match_group':'z','state':'visible'}]
  split=split_by_match(rows);self.assertEqual(split['metadata']['test_group'],'c');self.assertFalse(any(r['recording_id']=='giroud' for rows in split.values() if isinstance(rows,list) for r in rows))
