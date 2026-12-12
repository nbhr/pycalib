import unittest
import os
import tempfile
import bz2
import warnings
import numpy as np
import cv2
import pycalib


class TestSampsonError(unittest.TestCase):

    def test_sampson(self):
        rng = np.random.default_rng(0)
        K1 = np.array([[500., 0, 300], [0, 520, 250], [0, 0, 1]])
        K2 = np.array([[800., 0, 330], [0, 790, 230], [0, 0, 1]])
        R = cv2.Rodrigues(np.array([0.1, 0.3, -0.05]))[0]
        t = np.array([1, 0.2, 0.1])
        F = np.linalg.inv(K2).T @ pycalib.calib.skew(t) @ R @ np.linalg.inv(K1)
        X = rng.uniform(-1, 1, (20, 3)) + [0, 0, 5]
        x1 = (K1 @ X.T).T
        x1 /= x1[:, 2:]
        x2 = (K2 @ (R @ X.T + t[:, None])).T
        x2 /= x2[:, 2:]
        x1[:, :2] += rng.normal(0, 1, (20, 2))
        x2[:, :2] += rng.normal(0, 1, (20, 2))

        # Hartley & Zisserman (11.9)
        Fx1 = F @ x1.T
        Ftx2 = F.T @ x2.T
        gt = np.einsum('ni,in->n', x2, Fx1) / np.sqrt(Fx1[0]**2 + Fx1[1]**2 + Ftx2[0]**2 + Ftx2[1]**2)

        s = pycalib.calib.signed_sampson_error(x1, x2, F)
        np.testing.assert_allclose(s, gt, rtol=1e-10)
        # symmetric w.r.t. swapping the images
        np.testing.assert_allclose(pycalib.calib.signed_sampson_error(x2, x1, F.T), s, rtol=1e-10)


class TestCameraDistortPoints(unittest.TestCase):

    def test_distort_points(self):
        K = np.array([[800., 0, 320], [0, 800, 240], [0, 0, 1]])
        d = np.array([-0.2, 0.05, 0.001, -0.001, 0.0])
        cam = pycalib.calib.Camera()
        cam.set_A(A=K)
        cam.set_d(dist_coeffs=d)
        p = np.array([[100., 200.], [500., 400.]]).reshape((-1, 1, 2))
        q = cam.distort_points(p)
        self.assertIsInstance(q, np.ndarray)
        np.testing.assert_allclose(q, pycalib.calib.distort_points(p, K, d))


class TestTimestamp(unittest.TestCase):

    def make_data(self):
        rng = np.random.default_rng(0)
        fps = 30
        beta_gt = np.array([1.7e9, 1.7e9 - 0.5, 1.7e9 + 0.2])
        X = [np.arange(100, 200) + rng.integers(0, 50) for _ in beta_gt]
        Y = [x / fps + b for x, b in zip(X, beta_gt)]
        return X, Y, fps, beta_gt

    def test_fixed_fps(self):
        X, Y, fps, beta_gt = self.make_data()
        for f in (fps, 0):
            offset, alpha, beta, rmse = pycalib.timestamp.estimate_offset(X, Y, fps=f)
            # timestamps ~1.7e9 make the least-squares (fps=0) slightly less accurate
            np.testing.assert_allclose(alpha, 1 / fps, rtol=1e-4)
            np.testing.assert_allclose(beta - beta_gt, 0, atol=1e-3)
            np.testing.assert_allclose(rmse, 0, atol=1e-3)
            # x_c = x_0 + offset[c] at the same timestamp
            np.testing.assert_allclose(offset, (beta_gt[0] - beta_gt) * fps, atol=1e-2)
            y = 1.7e9 + 5.0
            x = [(y - b) * fps for b in beta_gt]
            np.testing.assert_allclose([x[c] - x[0] for c in range(3)], offset, atol=1e-2)


BAL_FILENAME = 'problem-49-7776-pre.txt.bz2'
BAL_URL = 'https://grail.cs.washington.edu/projects/bal/data/ladybug/problem-49-7776-pre.txt.bz2'


def bal_file():
    """Returns the path to the BAL sample.  Downloads it to tests/ if not found (test_ba.py uses the CWD)."""
    for fn in (os.path.join(os.path.dirname(__file__), BAL_FILENAME), BAL_FILENAME):
        if os.path.isfile(fn):
            return fn
    import urllib.request
    fn = os.path.join(os.path.dirname(__file__), BAL_FILENAME)
    urllib.request.urlretrieve(BAL_URL, fn)
    return fn


class TestBal(unittest.TestCase):

    def test_cam9(self):
        with bz2.open(bal_file()) as fp:
            cam9, X, ci, pi, x = pycalib.bal.bal_read(fp)
        x = pycalib.bal.bal_flip_uv(x)
        cam17, _ = pycalib.bal.bal_cam9_to_cam17(cam9)
        # 9-param cameras are accepted and give the same result as 17-param cameras
        Y9 = pycalib.bal.bal_triangulate(cam9, ci, pi, x)
        Y17 = pycalib.bal.bal_triangulate(cam17, ci, pi, x)
        np.testing.assert_allclose(Y9, Y17)

    def test_conversion_to_opencv(self):
        with bz2.open(bal_file()) as fp:
            cam9, X, ci, pi, x = pycalib.bal.bal_read(fp)
        # projection by the BAL definition: P = R X + t, p = -P / P.z, f * r(p) * p
        P = pycalib.ba.rotate(X[pi], cam9[ci, :3]) + cam9[ci, 3:6]
        p = -P[:, :2] / P[:, 2:]
        n = np.sum(p**2, axis=1)
        proj_bal = cam9[ci, 6:7] * (1 + cam9[ci, 7] * n + cam9[ci, 8] * n**2)[:, None] * p

        cam17, _ = pycalib.bal.bal_cam9_to_cam17(cam9)
        proj = pycalib.ba.project(X[pi], cam17[ci])
        np.testing.assert_allclose(proj, pycalib.bal.bal_flip_uv(proj_bal), atol=1e-6)

        # the points in front of the BAL cameras (P.z < 0) are in front of the OpenCV cameras (z > 0)
        Pc = pycalib.ba.rotate(X[pi], cam17[ci, :3]) + cam17[ci, 3:6]
        np.testing.assert_array_equal(Pc[:, 2] > 0, P[:, 2] < 0)
        self.assertGreater(np.mean(Pc[:, 2] > 0), 0.99)


class TestOpenZ(unittest.TestCase):

    def test_save_load_compressed(self):
        K = np.array([[[800., 0, 320], [0, 800, 240], [0, 0, 1]]])
        d = np.array([[-0.2, 0.05, 0.001, -0.001, 0.01, 0.0, 0.0, 0.0]])
        R = cv2.Rodrigues(np.array([0.1, 0.2, 0.3]))[0][None]
        t = np.array([[[1.], [2.], [3.]]])
        with tempfile.TemporaryDirectory() as tmp:
            for ext in ('json', 'json.gz', 'yaml.bz2'):
                fn = os.path.join(tmp, f'calib.{ext}')
                pycalib.util.save_calib(fn, camera_matrix=K, dist_coeffs=d, rmat=R, tvec=t)
                K2, d2, R2, t2, _ = pycalib.util.load_calib(fn)
                np.testing.assert_allclose(K2, K)
                np.testing.assert_allclose(d2, d)
                np.testing.assert_allclose(R2, R)
                np.testing.assert_allclose(t2, t)


class TestDrawEllipseQuadric(unittest.TestCase):

    def test_outline(self):
        u0, v0 = 320, 240
        ellipse = ((300, 250), (200, 120), 30)  # cv2.fitEllipse format (full axes)
        A, B, C, D, E, F = pycalib.circle.ellipse_to_quadric(ellipse, u0, v0)
        ref = cv2.ellipse(np.zeros((480, 640), np.uint8), ellipse, 255, 1)

        img = np.zeros((480, 640, 3), np.uint8)
        pycalib.circle.draw_ellipse_quadric(img, u0, v0, A, B, C, D, E, F, color=(255, 255, 255), thickness=1)
        mask = img[:, :, 0] > 0
        # roughly the same number of pixels as the perimeter
        perimeter = np.pi * (3 * (100 + 60) - np.sqrt((3 * 100 + 60) * (100 + 3 * 60)))
        self.assertGreater(mask.sum(), 0.7 * perimeter)
        self.assertLess(mask.sum(), 1.5 * perimeter)
        # the drawn pixels are close to the cv2.ellipse outline
        dt = cv2.distanceTransform((ref == 0).astype(np.uint8), cv2.DIST_L2, 3)
        self.assertLess(dt[mask].max(), 1.5)


class TestPlotMirror(unittest.TestCase):

    def test_plane(self):
        class Ax:
            def plot(self, x, y, z, label=None):
                self.p = np.c_[x, y, z]
        n = np.array([0.1, -0.2, 1.0])
        n /= np.linalg.norm(n)
        d = -5.0
        X = np.array([[1., 2., 0.], [3., -1., 1.], [-2., 0.5, 8.]])
        ax = Ax()
        pycalib.plot.plotMirror(ax, X, n, d, 'mirror')
        # points are on the plane n^T X + d = 0
        np.testing.assert_allclose(ax.p @ n + d, 0, atol=1e-12)
        # and they are the feet of the perpendiculars
        np.testing.assert_allclose(np.cross(X - ax.p, n), 0, atol=1e-12)


class TestQuat2Mat(unittest.TestCase):

    def test_quat2mat(self):
        from scipy.spatial.transform import Rotation
        for rv in ([0.3, -0.5, 0.7], [0, 0, 0], [2.0, 1.0, -0.5]):
            r = Rotation.from_rotvec(rv)
            np.testing.assert_allclose(pycalib.calib.quat2mat(r.as_quat()), r.as_matrix(), atol=1e-12)


class TestHomography(unittest.TestCase):

    def test_plane_convention(self):
        """The plane is n^T X + d = 0."""
        rng = np.random.default_rng(0)
        K = np.array([[800., 0, 320], [0, 800, 240], [0, 0, 1]])
        R1, t1 = pycalib.calib.lookat(np.array([0, 0, -5.]), np.zeros(3), np.array([0, 1, 0]))
        R2, t2 = pycalib.calib.lookat(np.array([1, 0.5, -5.]), np.zeros(3), np.array([0, 1, 0]))
        n = np.array([0.1, 0.2, 1.0])
        n /= np.linalg.norm(n)
        X0 = np.array([0.1, -0.2, 0.3])
        d = -n @ X0
        # random points on the plane
        u = np.cross(n, [1, 0, 0]); u /= np.linalg.norm(u)
        v = np.cross(n, u)
        X = X0 + rng.uniform(-1, 1, (20, 1)) * u + rng.uniform(-1, 1, (20, 1)) * v
        x1 = (K @ (R1 @ X.T + t1)).T
        x2 = (K @ (R2 @ X.T + t2)).T
        H = pycalib.homography.calc_homography_wcs(K, R1, t1, K, R2, t2, n, d)
        y2 = (H @ x1.T).T
        np.testing.assert_allclose(y2[:, :2] / y2[:, 2:], x2[:, :2] / x2[:, 2:], atol=1e-8)


class TestSquarePixelWarnings(unittest.TestCase):
    K_ok = np.array([[800., 0, 320], [0, 800, 240], [0, 0, 1]])
    K_fy = np.array([[800., 0, 320], [0, 900, 240], [0, 0, 1]])
    K_skew = np.array([[800., 5, 320], [0, 800, 240], [0, 0, 1]])

    def check(self, func):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            func(self.K_ok)
        for K in (self.K_fy, self.K_skew):
            with self.assertWarns(UserWarning):
                func(K)

    def test_encode_camera_param(self):
        self.check(lambda K: pycalib.ba.encode_camera_param(np.eye(3), np.zeros(3), K, np.zeros(5)))

    def test_solve_circle_3d(self):
        self.check(lambda K: pycalib.circle.solve_circle_3d(K, ((300, 250), (200, 120), 30), radius=1))

    def test_calc_sphere_center_from_ellipse(self):
        self.check(lambda K: pycalib.sphere.calc_sphere_center_from_ellipse(((300, 250), (200, 120), 30), K))


class TestMirrorPlanarWarning(unittest.TestCase):

    def test_tnm_warns_non_planar(self):
        K = np.array([[1000., 0, 320], [0, 1000, 240], [0, 0, 1]])
        R = cv2.Rodrigues(np.array([0.1, 2.9, 0.05]))[0]
        T = np.array([0.05, 0.1, -0.2])
        rng = np.random.default_rng(0)
        unit = lambda v: v / np.linalg.norm(v)
        ns = np.array([unit(np.r_[rng.uniform(-0.4, 0.4, 2), -1]) for _ in range(3)])
        ds = rng.uniform(0.4, 0.7, 3)

        def run(Xp):
            q = []
            for n, d in zip(ns, ds):
                H = pycalib.mirror.householder(n, d)
                C = H[:3, :3] @ (R @ Xp.T + T.reshape((3, 1))) + H[:3, 3:]
                x = K @ C
                q.append((x[:2] / x[2]).T)
            return pycalib.mirror.tnm(Xp, np.array(q), K)

        Xp = np.c_[rng.uniform(0, 0.2, (6, 2)), np.zeros(6)]
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            run(Xp)
        Xp[:, 2] = 0.1
        with self.assertWarns(UserWarning):
            run(Xp)


class TestSqrtSymmetric(unittest.TestCase):

    def test_semi_definite(self):
        rng = np.random.default_rng(0)
        v = rng.normal(size=(1000, 2, 1))
        m = v @ v.transpose((0, 2, 1))  # rank 1
        m = np.concatenate([m, np.zeros((1, 2, 2))])
        sq = pycalib.ba.sqrt_symmetric_2x2_mat(m)
        self.assertTrue(np.all(np.isfinite(sq)))
        np.testing.assert_allclose(sq @ sq, m, atol=1e-6)

    def test_ba_rejects_singular_cov(self):
        K = np.array([[800., 0, 320], [0, 800, 240], [0, 0, 1]])
        cams = np.array([pycalib.ba.encode_camera_param(np.eye(3), np.array([c, 0, 5.]), K, np.zeros(5)) for c in (0, 1)])
        X = np.random.default_rng(0).uniform(-1, 1, (5, 3))
        ci = np.repeat([0, 1], 5)
        pi = np.tile(np.arange(5), 2)
        x = pycalib.ba.project(X[pi], cams[ci])
        cov = np.tile(np.eye(2), (10, 1, 1))
        cov[0] = [[1, 1], [1, 1]]
        with self.assertRaises(AssertionError):
            pycalib.ba.bundle_adjustment(cams, X, ci, pi, x, mask=pycalib.ba.make_mask(False, False), cov=cov)


class TestPoseRegistrationC2W(unittest.TestCase):

    def test_get_c2w(self):
        rng = np.random.default_rng(0)
        N = 4
        R_all, t_all = [], []
        for _ in range(N):
            eye = rng.normal(size=3)
            R, t = pycalib.calib.lookat(eye / np.linalg.norm(eye) * 3, np.zeros(3), np.array([0, 1, 0]))
            R_all.append(R)
            t_all.append(t.reshape(3))
        pairs = {}
        for i in range(N):
            for j in range(i + 1, N):
                Rij = R_all[j] @ R_all[i].T
                tij = t_all[j] - Rij @ t_all[i]
                Rt = np.eye(4)
                Rt[:3, :3] = Rij
                Rt[:3, 3] = tij / np.linalg.norm(tij)
                pairs[i, j] = Rt
        R_w2c, T_w2c, _, _ = pycalib.calib.pose_registration(N, pairs)
        R_c2w, T_c2w, _, _ = pycalib.calib.pose_registration(N, pairs, get_c2w=True)
        for i in range(N):
            Ri, ti = R_w2c[3*i:3*i+3], T_w2c[3*i:3*i+3]
            np.testing.assert_allclose(R_c2w[3*i:3*i+3], Ri.T)
            np.testing.assert_allclose(T_c2w[3*i:3*i+3], -Ri.T @ ti)


class TestRecoverPose2(unittest.TestCase):

    def test_mask(self):
        rng = np.random.default_rng(0)
        K = np.array([[800., 0, 320], [0, 800, 240], [0, 0, 1]])
        R = cv2.Rodrigues(np.array([0.05, -0.2, 0.02]))[0]
        t = np.array([[-1.], [0.1], [0.05]])
        X = np.c_[rng.uniform(-1, 1, (100, 2)), rng.uniform(4, 8, 100)]
        x1 = (K @ X.T).T
        x2 = (K @ (R @ X.T + t)).T
        x1 = x1[:, :2] / x1[:, 2:]
        x2 = x2[:, :2] / x2[:, 2:]
        # 60 outliers that are consistent with the wrong (twisted) solution in the cheirality test
        Xo = X[:60].copy()
        Xo[:, 2] *= -1
        o1 = (K @ Xo.T).T
        o2 = (K @ (R @ Xo.T + t)).T
        x1[:60] = o1[:, :2] / o1[:, 2:]
        x2[:60] = o2[:, :2] / o2[:, 2:]
        mask = np.r_[np.zeros(60), np.ones(40)].astype(np.uint8).reshape((-1, 1))
        E = pycalib.calib.skew(t.flatten()) @ R
        R_est, t_est, X_est = pycalib.calib.recoverPose2(E, x1, x2, K, K, mask)
        np.testing.assert_allclose(R_est, R, atol=1e-8)
        np.testing.assert_allclose(t_est.flatten(), t.flatten() / np.linalg.norm(t), atol=1e-8)
        self.assertEqual(X_est.shape, (3, 100))


class TestRebaseLookat(unittest.TestCase):

    def test_rebase(self):
        rng = np.random.default_rng(0)
        R0 = cv2.Rodrigues(rng.normal(size=3))[0]
        R1 = cv2.Rodrigues(rng.normal(size=3))[0]
        t0 = rng.normal(size=(3, 1))
        t1 = rng.normal(size=(3, 1))
        R, t = pycalib.calib.rebase(R0, t0, R1, t1)
        X = rng.normal(size=(3, 1))
        c0 = R0 @ X + t0
        c1 = R1 @ X + t1
        np.testing.assert_allclose(c1, R @ c0 + t)

    def test_lookat_inputs(self):
        R, t = pycalib.calib.lookat(np.array([0, 0, -5.]), np.zeros(3), np.array([0, 1., 0]))
        for f in (lambda v: v.reshape((3, 1)), lambda v: v.reshape((1, 3)), list):
            R2, t2 = pycalib.calib.lookat(f(np.array([0, 0, -5.])), f(np.zeros(3)), f(np.array([0, 1., 0])))
            np.testing.assert_allclose(R2, R)
            np.testing.assert_allclose(t2, t)
        with self.assertRaises(AssertionError):
            pycalib.calib.lookat(np.array([0, 0, -5.]), np.zeros(3), np.array([0, 0, 1.]))


class TestEncodeManyDistCoeffs(unittest.TestCase):

    def test_14_coeffs(self):
        K = np.array([[800., 0, 320], [0, 800, 240], [0, 0, 1]])
        d = np.arange(1, 15) * 0.01
        with self.assertWarns(UserWarning):
            x = pycalib.ba.encode_camera_param(np.eye(3), np.zeros(3), K, d)
        np.testing.assert_allclose(x[9:17], d[:8])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            pycalib.ba.encode_camera_param(np.eye(3), np.zeros(3), K, d[:8])


class TestBalWrite(unittest.TestCase):

    def test_non_contiguous_ids(self):
        import io
        rng = np.random.default_rng(0)
        cams = rng.normal(size=(2, 9))
        points_3d = rng.normal(size=(6, 3))
        # IDs 1, 3, 4 are used, 0, 2, 5 are not
        ci = np.array([0, 1, 0, 1, 0, 1])
        pi = np.array([3, 3, 1, 1, 4, 4])
        x = rng.normal(size=(6, 2))
        for p3d in (points_3d, None):
            buf = io.BytesIO()
            with self.assertWarns(UserWarning):
                pid_map = pycalib.bal.bal_write(buf, 2, camera_params=cams, points_3d=p3d, camera_indices=ci, point_indices=pi, points_2d=x)
            np.testing.assert_array_equal(pid_map, [1, 3, 4])
            buf.seek(0)
            cams2, X2, ci2, pi2, x2 = pycalib.bal.bal_read(io.TextIOWrapper(buf))
            np.testing.assert_array_equal(ci2, ci)
            np.testing.assert_array_equal(pid_map[pi2], pi)
            np.testing.assert_allclose(x2, x)
            if p3d is not None:
                np.testing.assert_allclose(X2, points_3d[pid_map])
            self.assertEqual(len(X2), 3)

    def test_contiguous_ids(self):
        import io
        rng = np.random.default_rng(0)
        ci = np.array([0, 1, 0, 1])
        pi = np.array([0, 0, 1, 1])
        buf = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            pycalib.bal.bal_write(buf, 2, camera_params=rng.normal(size=(2, 9)), points_3d=rng.normal(size=(2, 3)), camera_indices=ci, point_indices=pi, points_2d=rng.normal(size=(4, 2)))


class TestHomographyShapes(unittest.TestCase):

    def test_n1_shapes(self):
        K = np.array([[800., 0, 320], [0, 800, 240], [0, 0, 1]])
        R = cv2.Rodrigues(np.array([0.1, -0.2, 0.05]))[0]
        t = np.array([[0.3], [0.1], [-0.2]])
        n = np.array([0.1, 0.2, 1.0])
        n /= np.linalg.norm(n)
        H = pycalib.homography.calc_homography_ccs(K, K, R, t, n.reshape((3, 1)), -3.0)
        for nn in (n, n.reshape((1, 3))):
            np.testing.assert_allclose(pycalib.homography.calc_homography_ccs(K, K, R, t, nn, -3.0), H)
        np.testing.assert_allclose(pycalib.homography.calc_homography_ccs(K, K, R, t.flatten(), n, np.array([-3.0])), H)


class TestMirrorNormalParameterization(unittest.TestCase):

    def test_exp_log_map(self):
        rng = np.random.default_rng(0)
        n0 = np.array([[0, 0, -1.], [0, 0, 1.], [1, 0, 0.], [0.3, -0.4, -0.866]])
        n0 /= np.linalg.norm(n0, axis=1, keepdims=True)
        e1, e2 = pycalib.mirror.tangent_basis(n0)
        np.testing.assert_allclose(np.sum(e1 * n0, axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(np.sum(e2 * n0, axis=1), 0, atol=1e-12)
        for _ in range(10):
            ab = rng.uniform(-1, 1, (4, 2))
            n = pycalib.mirror.exp_map_sphere(n0, ab[:, :1] * e1 + ab[:, 1:] * e2)
            np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-12)
            np.testing.assert_allclose(pycalib.mirror.log_map_sphere(n0, n, e1, e2), ab, atol=1e-10)
        # identity at v = 0
        np.testing.assert_allclose(pycalib.mirror.exp_map_sphere(n0, np.zeros((4, 3))), n0)

    def test_tnm_ba_at_pole(self):
        """tnm_ba() must work with mirror normals exactly at (0, 0, -1)."""
        rng = np.random.default_rng(1)
        K = np.array([[1000., 0, 320], [0, 1000, 240], [0, 0, 1]])
        R = cv2.Rodrigues(np.array([0.1, 2.9, 0.05]))[0]
        T = np.array([0.05, 0.1, -0.2])
        Xp = np.c_[rng.uniform(0, 0.2, (20, 2)), np.zeros(20)]
        ns = np.array([[0, 0, -1.], [0.05, 0, -1], [0, -0.05, -1]])
        ns /= np.linalg.norm(ns, axis=1, keepdims=True)
        ds = np.array([0.5, 0.55, 0.6])
        q = []
        for n, d in zip(ns, ds):
            H = pycalib.mirror.householder(n, d)
            C = H[:3, :3] @ (R @ Xp.T + T[:, None]) + H[:3, 3:]
            x = K @ C
            q.append((x[:2] / x[2]).T)
        q = np.array(q)
        # initial guess: GT poses with all normals exactly at the pole
        n_init = np.tile([0, 0, -1.], (3, 1))
        R1, T1, n1, d1, rep = pycalib.mirror.tnm_ba(Xp, q, K, R, T, n_init, ds)
        self.assertLess(rep, 1e-3)
        np.testing.assert_allclose(n1, ns, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
