import unittest
import numpy as np
import cv2
import pycalib


class TestStereoPair(unittest.TestCase):

    def make_pair(self, *, d=None, scale=2):
        K = np.array([[800., 0, 320], [0, 800, 240], [0, 0, 1]])
        R1 = np.eye(3)
        t1 = np.zeros((3, 1))
        R2 = cv2.Rodrigues(np.array([0.02, -0.1, 0.01]))[0]
        t2 = np.array([[-0.3], [0.01], [0.02]])
        self.K, self.R1, self.t1, self.R2, self.t2 = K, R1, t1, R2, t2
        self.baseline = np.linalg.norm(-R2.T @ t2)
        return pycalib.stereo.StereoPair(K, d, (640, 480), R1, t1, K, d, (640, 480), R2, t2, scale=scale)

    def make_points(self, d):
        rng = np.random.default_rng(0)
        X = np.c_[rng.uniform(-1, 1, (50, 2)), rng.uniform(3, 6, 50)]
        x1 = cv2.projectPoints(X, cv2.Rodrigues(self.R1)[0], self.t1, self.K, d)[0].reshape((-1, 2))
        x2 = cv2.projectPoints(X, cv2.Rodrigues(self.R2)[0], self.t2, self.K, d)[0].reshape((-1, 2))
        return X, x1, x2

    def test_rectified_P2_is_scaled(self):
        for scale in (1, 2):
            sp = self.make_pair(scale=scale)
            P2 = sp.rectified_P2
            # baseline from the rectified P2 (horizontal stereo: P2[0,3] = -f * B)
            self.assertAlmostEqual(-P2[0, 3] / P2[0, 0], self.baseline, places=6)
            # rectified_P2 (in rectified cam1 coords) must agree with P2r (in WCS)
            X, _, _ = self.make_points(None)
            Xh = np.c_[X, np.ones(len(X))]
            X1r = (sp.rectified_R1 @ (self.R1 @ X.T + self.t1)).T
            a = (P2 @ np.c_[X1r, np.ones(len(X))].T).T
            b = (sp.P2r @ Xh.T).T
            np.testing.assert_allclose(a[:, :2] / a[:, 2:], b[:, :2] / b[:, 2:], atol=1e-8)

    def test_distortion(self):
        d = np.array([-0.3, 0.1, 0.001, -0.002, 0.0])
        sp = self.make_pair(d=d)
        X, x1, x2 = self.make_points(d)

        r1 = sp.rectify_pts2d_1(x1)
        r2 = sp.rectify_pts2d_2(x2)
        # epipolar lines are horizontal after the rectification
        np.testing.assert_allclose(r1[:, 1], r2[:, 1], atol=1e-4)
        # triangulation in the rectified pair
        np.testing.assert_allclose(sp.triangulate_pts(r1, r2), X, atol=1e-5)
        # unrectify goes back to the distorted pixels
        np.testing.assert_allclose(sp.unrectify_pts2d_1(r1), x1, atol=1e-4)
        np.testing.assert_allclose(sp.unrectify_pts2d_2(r2), x2, atol=1e-4)

        # the rectification map is consistent with rectify_pts2d_1
        u, v = np.round(r1[0]).astype(int)
        np.testing.assert_allclose([sp.map1_x[v, u], sp.map1_y[v, u]], sp.unrectify_pts2d_1(np.array([[u, v]], dtype=float))[0], atol=1e-2)

    def test_triangulate_dmap_mask(self):
        sp = self.make_pair()
        w, h = sp.rectified_imgsz
        dmap = np.full((h, w), 100, np.float32)
        dmap[:, w // 2:] = 120
        dmap[0, 0] = np.nan
        X, mask = sp.triangulate_dmap(dmap)
        self.assertEqual(X.shape, (h, w, 3))
        self.assertFalse(mask[0, 0])
        # pixels of the minimum disparity are valid
        self.assertTrue(mask[1:, :w // 2].all())
        self.assertTrue(mask[:, w // 2:].all())
        self.assertTrue(np.isfinite(X[mask]).all())

        # without NaN, the minimum disparity must not be treated as missing
        dmap[0, 0] = 100
        _, mask = sp.triangulate_dmap(dmap)
        self.assertTrue(mask.all())


if __name__ == '__main__':
    unittest.main()
