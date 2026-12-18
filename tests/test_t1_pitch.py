import unittest

import cv2
import numpy as np

from src.vision.t1_pitch import FIELD, camera, fit, footprint, link, mapping


class T1PitchTests(unittest.TestCase):
    def test_camera_fit_from_known_painted_lines(self):
        p = camera([86, 34, 1.1, 52.5, 94, 22, 0])
        groups = {}
        for name, (a, b) in FIELD.segments.items():
            pixels = cv2.perspectiveTransform(np.linspace(a, b, 400)[None], p)[0]
            inside = pixels[((pixels >= 0) & (pixels <= 1)).all(axis=1)]
            if len(inside) >= 12:
                groups[name] = inside
        h = fit(groups)
        self.assertIsNotNone(h)
        points = np.array([[[88.5, 34.], [99.5, 24.84], [90., 48.]]])
        image = cv2.perspectiveTransform(points, p)
        np.testing.assert_allclose(cv2.perspectiveTransform(image, h), points, atol=.1)

    def test_reject_underdetermined_and_singular(self):
        self.assertIsNone(fit({"Side line top": [[.25, .25]] * 32}))
        self.assertIsNone(footprint(np.zeros((3, 3)), 640, 360))
        self.assertIsNone(mapping(None, 640, 360))
        self.assertIsNone(mapping((np.diag([-1., 1., 1.]), "motion"), 640, 360))

    def test_frustum_crosses_horizon(self):
        p = camera([91, 37, .9, 52.5, 92, 21, 0])
        self.assertLess((p @ [0, 68, 1])[2], 0)
        region = np.array(footprint(np.linalg.inv(p), 1, 1))
        self.assertGreaterEqual(len(region), 3)
        xy = cv2.perspectiveTransform(region[None], p)[0]
        self.assertTrue(((xy >= -.001) & (xy <= 1.001)).all())

    def test_motion_direction_cut_and_expiry(self):
        pan = [[1, 0, 2], [0, 1, 0], [0, 0, 1]]
        steps = [None, pan, pan, pan, pan, None, pan]
        anchor = np.diag([105., 68., 1.])
        rows = list(link({1: anchor}, steps, 105, 68, 2))
        for i in range(4):
            h, _ = rows[i]
            np.testing.assert_allclose(h @ [30+2*i, 20, 1], [32, 20, 1])
        self.assertEqual(rows[4:], [None, None, None])
        self.assertIsNone(list(link({4: anchor}, steps, 105, 68, 25))[5])

    def test_inconsistent_anchors_leave_gap(self):
        anchor = np.diag([105., 68., 1.])
        other = anchor.copy()
        other[0, 2] = 20
        result = list(link({0: anchor, 2: other}, [None, np.eye(3), np.eye(3)], 105, 68, 25))
        self.assertIsNone(result[1])
