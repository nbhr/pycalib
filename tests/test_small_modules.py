import unittest
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.spatial.transform
import pycalib


def random_rotations(n, seed=0):
    return scipy.spatial.transform.Rotation.random(n, random_state=seed).as_matrix()


class TestRotation6D(unittest.TestCase):

    def test_roundtrip_single(self):
        for R in random_rotations(10):
            o = pycalib.rotation.rmat2o6d(R)
            self.assertEqual(o.shape, (6,))
            # Eq. (5): the first two columns
            np.testing.assert_allclose(o, np.r_[R[:, 0], R[:, 1]])
            np.testing.assert_allclose(pycalib.rotation.o6d2rmat(o), R, atol=1e-12)

    def test_roundtrip_batch(self):
        R = random_rotations(10)
        o = pycalib.rotation.rmat2o6d(R)
        self.assertEqual(o.shape, (10, 6))
        np.testing.assert_allclose(pycalib.rotation.o6d2rmat(o), R, atol=1e-12)
        # batch and single versions are consistent
        for i in range(10):
            np.testing.assert_allclose(o[i], pycalib.rotation.rmat2o6d(R[i]))

    def test_gram_schmidt(self):
        """Eq. (6): any non-degenerate 6D vector gives a rotation matrix"""
        rng = np.random.default_rng(0)
        o = rng.normal(size=(20, 6))
        R = pycalib.rotation.o6d2rmat(o)
        for i in range(20):
            np.testing.assert_allclose(R[i].T @ R[i], np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(R[i]), 1.0)
            # the first column is the normalized a1, and the second is in the a1-a2 plane
            np.testing.assert_allclose(R[i][:, 0], o[i, :3] / np.linalg.norm(o[i, :3]))
            self.assertAlmostEqual(R[i][:, 2] @ o[i, 3:], 0)
            self.assertGreater(R[i][:, 1] @ o[i, 3:], 0)
            np.testing.assert_allclose(pycalib.rotation.o6d2rmat(o[i]), R[i], atol=1e-12)


class TestSpherePipeline(unittest.TestCase):

    def setUp(self):
        self.K = np.array([[600., 0, 320], [0, 600, 240], [0, 0, 1]])
        self.R = 0.3

    def test_fit_ellipse_and_center(self):
        for c3d in ([0, 0, 5], [1.5, -1, 6], [-2, 1.2, 7]):
            c3d = np.array(c3d, dtype=float)
            img = pycalib.sphere.render_sphere(c3d, self.R, self.K, 640, 480)
            found = list(pycalib.sphere.fit_ellipse(img))
            self.assertEqual(len(found), 1)
            ellipse, cnt = found[0]

            # 2D projection of the center
            c = pycalib.sphere.calc_sphere_center_from_ellipse(ellipse, self.K)
            c_gt = self.K @ c3d
            np.testing.assert_allclose(np.asarray(c).flatten()[:2], c_gt[:2] / c_gt[2], atol=0.5)

            # 3D center from the known radius
            X = pycalib.sphere.fit_sphere_center_3d_to_ellipse(cnt, self.K, r=self.R).flatten()
            np.testing.assert_allclose(X, c3d, rtol=0.02, atol=0.02)

    def test_min_max_size(self):
        img = pycalib.sphere.render_sphere(np.array([0, 0, 5.]), self.R, self.K, 640, 480)
        area = np.count_nonzero(img)
        self.assertEqual(len(list(pycalib.sphere.fit_ellipse(img, min_sz=area * 2))), 0)
        self.assertEqual(len(list(pycalib.sphere.fit_ellipse(img, max_sz=area // 2))), 0)

    def test_resample_ellipse(self):
        ellipse = ((100.0, 50.0), (80.0, 40.0), 30.0)
        p = pycalib.sphere.resample_ellipse(ellipse, 100)
        self.assertEqual(p.shape, (100, 1, 2))
        # fitting an ellipse to the samples gives the original one
        e2 = cv2.fitEllipse(p.astype(np.float32))
        np.testing.assert_allclose(e2[0], ellipse[0], atol=1e-2)
        np.testing.assert_allclose(sorted(e2[1]), sorted(ellipse[1]), atol=1e-2)
        # all the points satisfy the ellipse equation
        th = np.radians(ellipse[2])
        Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        q = (p.reshape((-1, 2)) - ellipse[0]) @ Rm
        np.testing.assert_allclose((q[:, 0] / 40)**2 + (q[:, 1] / 20)**2, 1, atol=1e-9)


class TestCharucoDiamond(unittest.TestCase):

    def setUp(self):
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        self.ids = (45, 68, 28, 74)
        self.square_length = 0.04
        self.marker_length = 0.025
        board = cv2.aruco.CharucoBoard((3, 3), self.square_length, self.marker_length, self.aruco_dict, np.array(self.ids))
        img = board.generateImage((600, 600))
        self.img = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)

    def test_detect(self):
        corners, ids = pycalib.diamond.detect_charuco_diamond(self.img, self.aruco_dict, self.square_length, self.marker_length, [self.ids])
        self.assertIsNotNone(ids)
        np.testing.assert_array_equal(ids.reshape(-1), self.ids)
        # inner corners at 60 + 200 * {1, 2} (-0.5 for the pixel center convention)
        corners = corners.reshape((-1, 2))
        self.assertEqual(corners.shape, (4, 2))
        expected = np.array([[260, 260], [460, 260], [460, 460], [260, 460]]) - 0.5
        np.testing.assert_allclose(corners, expected, atol=1.0)

    def test_not_found(self):
        r = pycalib.diamond.detect_charuco_diamond(self.img, self.aruco_dict, self.square_length, self.marker_length, [(1, 2, 3, 4)])
        self.assertEqual(r, (None, None))
        blank = np.full((300, 300), 255, np.uint8)
        r = pycalib.diamond.detect_charuco_diamond(blank, self.aruco_dict, self.square_length, self.marker_length, [self.ids])
        self.assertEqual(r, (None, None))


class TestUtilChecks(unittest.TestCase):

    def test_check_observations(self):
        ci = np.array([0, 1, 0, 1, 2])
        pi = np.array([0, 0, 1, 1, 1])
        x = np.zeros((5, 2))
        pycalib.util.check_observations(ci, pi, x)
        # a point observed only once
        with self.assertRaises(AssertionError):
            pycalib.util.check_observations(np.array([0, 1, 0]), np.array([0, 0, 1]), np.zeros((3, 2)))
        # non-contiguous point IDs
        with self.assertRaises(AssertionError):
            pycalib.util.check_observations(ci, np.array([0, 0, 2, 2, 2]), x)
        # unused camera
        ci2 = np.array([0, 2, 0, 2, 2])
        with self.assertRaises(AssertionError):
            pycalib.util.check_observations(ci2, pi, x)
        pycalib.util.check_observations(ci2, pi, x, allow_unused_camera=True)
        # wrong shape of points_2d
        with self.assertRaises(AssertionError):
            pycalib.util.check_observations(ci, pi, np.zeros((5, 3)))

    def test_check_calib(self):
        n = 3
        pycalib.util.check_calib(np.zeros((n, 3, 3)), np.zeros((n, 8)), np.zeros((n, 3, 3)), np.zeros((n, 3, 1)))
        pycalib.util.check_calib(None, None, None, None)
        for args in [(np.zeros((3, 3)), None, None, None),
                     (None, np.zeros((n, 5)), None, None),
                     (None, None, np.zeros((n, 3, 1)), None),
                     (None, None, None, np.zeros((n, 3)))]:
            with self.assertRaises(AssertionError):
                pycalib.util.check_calib(*args)

    def test_is_shape(self):
        a = np.zeros((4, 3))
        self.assertTrue(pycalib.util.is_shape(a, (4, 3)))
        self.assertTrue(pycalib.util.is_shape(a, (-1, 3)))
        self.assertFalse(pycalib.util.is_shape(a, (-1, 2)))
        self.assertFalse(pycalib.util.is_shape(a, (4, 3, 1)))

    def test_is_yaml(self):
        for fn in ('a.yaml', 'a.YML', 'a.yaml.gz', 'a.yml.bz2'):
            self.assertTrue(pycalib.util.is_yaml(fn))
        for fn in ('a.json', 'a.yaml.zip', 'yaml'):
            self.assertFalse(pycalib.util.is_yaml(fn))

    def test_transpose_to_col(self):
        a = np.arange(10).reshape((5, 2))
        self.assertIs(pycalib.util.transpose_to_col(a, 2), a)
        np.testing.assert_array_equal(pycalib.util.transpose_to_col(a.T, 2), a)
        self.assertEqual(pycalib.util.transpose_to_col(np.arange(3), 3).shape, (3, 1))
        with self.assertRaises(AssertionError):
            pycalib.util.transpose_to_col(np.zeros((4, 5)), 2)


class TestPlotSmoke(unittest.TestCase):

    def tearDown(self):
        plt.close('all')

    def test_plot_camera_and_poly(self):
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        R, t = pycalib.calib.lookat(np.array([3., 0, 0]), np.zeros(3), np.array([0, 1., 0]))
        pycalib.plot.plotCamera(ax, R, t, is_w2c=True, label='cam0', color='r')
        pycalib.plot.plotCamera(ax, R.T, -R.T @ t.reshape((3, 1)), scale=0.5)
        pycalib.plot.plotPoly(ax, np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.]]), color='b')
        pycalib.plot.axisEqual3D(ax)
        # axisEqual3D gives the same range to all axes
        r = [np.diff(getattr(ax, f'get_{a}lim')())[0] for a in 'xyz']
        np.testing.assert_allclose(r, r[0])
        self.assertGreater(len(ax.lines) + len(ax.collections), 0)

    def test_plot_cameras(self):
        rng = np.random.default_rng(0)
        cams = np.zeros((3, 17))
        for c in range(3):
            R, t = pycalib.calib.lookat(np.array([3 * np.cos(c), 0.5, 3 * np.sin(c)]), np.zeros(3), np.array([0, 1., 0]))
            cams[c, :3] = cv2.Rodrigues(R)[0].flatten()
            cams[c, 3:6] = t.flatten()
            cams[c, 6] = 500
        ret = pycalib.plot.plotCameras(cams, rng.uniform(-1, 1, (20, 3)), title='test', draw_zplane=True)
        self.assertGreater(len(plt.get_fignums()), 0)
        del ret


if __name__ == '__main__':
    unittest.main()
