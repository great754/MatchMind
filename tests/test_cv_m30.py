import unittest
import numpy as np
from scripts.train_cv_m30_highres import letterbox,map_box,unmap_box,parse_resolution
from scripts.train_cv_m29_preliminary import split_rows

class M30GeometryTests(unittest.TestCase):
 def test_square_frame_round_trips_without_stretching(self):
  image=np.zeros((1080,1080,3),np.uint8);_,m=letterbox(image,640,360);box=[100.,300.,30.,24.]
  self.assertEqual(m['left'],140);self.assertEqual(m['top'],0)
  self.assertTrue(np.allclose(box,unmap_box(map_box(box,m),m)))
 def test_supported_resolutions_are_explicit(self):
  self.assertEqual(parse_resolution('960x540'),(960,540))
  with self.assertRaises(ValueError):parse_resolution('160x96')
 def test_clip_split_has_no_window_overlap(self):
  def row(name,frame):return {'recording_id':name,'frame':frame,'temporal_context':[{'frame':frame-2},{'frame':frame-1},{'frame':frame}]}
  train,val,meta=split_rows([row('other',10),row('m28_youtube_02_03_02_16',10),row('m28_youtube_04_24_04_43',10)])
  self.assertFalse({(x['recording_id'],c['frame']) for x in train for c in x['temporal_context']} & {(x['recording_id'],c['frame']) for x in val for c in x['temporal_context']})
