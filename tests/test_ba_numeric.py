import unittest
import numpy as np
import cv2
import pycalib


def make_scene(*, n_cameras=5, n_points=60, noise_px=0.0, seed=0):
    """N cameras with shared intrinsics and lens distortion observing random 3D points."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n_points, 3))
    K = np.array([[800., 0, 330], [0, 800, 235], [0, 0, 1]])
    D = np.array([-0.15, 0.05, 0, 0, 0, 0, 0, 0])
    R_all, t_all = [], []
    for c in range(n_cameras):
        th = 2 * np.pi * c / n_cameras
        eye = np.array([4 * np.cos(th), rng.uniform(-1, 1), 4 * np.sin(th)])
        R, t = pycalib.calib.lookat(eye, np.zeros(3), np.array([0, 1., 0]))
        R_all.append(R)
        t_all.append(t.reshape((3, 1)))
    cams = pycalib.ba.encode_camera_params(np.array(R_all), np.array(t_all), np.tile(K, (n_cameras, 1, 1)), np.tile(D, (n_cameras, 1)))
    ci = np.repeat(np.arange(n_cameras), n_points)
    pi = np.tile(np.arange(n_points), n_cameras)
    x = pycalib.ba.project(X[pi], cams[ci]) + rng.normal(0, noise_px, (len(ci), 2))
    return dict(cams=cams, X=X, ci=ci, pi=pi, x=x, K=K, D=D, rng=rng)


def perturb(s, rng):
    cams = s['cams'].copy()
    cams[:, :3] += rng.normal(0, 0.01, (len(cams), 3))
    cams[:, 3:6] += rng.normal(0, 0.02, (len(cams), 3))
    cams[:, 6] *= 1.05
    cams[:, 9:] = 0
    X = s['X'] + rng.normal(0, 0.02, s['X'].shape)
    return cams, X


def shared_intrinsics_mask(n_cameras, *, fix_cam0_pose=False):
    m = pycalib.ba.make_mask(True, True, f=True, u0=True, v0=True, k1=True, k2=True)
    m = np.tile(m, (n_cameras, 1))
    if fix_cam0_pose:
        m[0, :6] = False
    mi = np.arange(m.size).reshape(m.shape) + 1
    mi[~m] = 0
    mi[:, 6:] = mi[0, 6:]  # share the intrinsics
    return mi


class TestBaJacobianSparsity(unittest.TestCase):

    def test_sparsity_matches_finite_difference(self):
        s = make_scene(n_cameras=4, n_points=15, noise_px=0.5, seed=0)
        Nc, Np = len(s['cams']), len(s['X'])
        rng = s['rng']
        cams = s['cams'].copy()
        cams[:, 9:13] = rng.normal(0, 0.01, (Nc, 4))  # non-zero distortion for non-trivial derivatives

        mask = shared_intrinsics_mask(Nc, fix_cam0_pose=True)
        mask[:, 11:13] = mask[0, 11:13] + 0  # p1, p2 are free and shared as well
        mask[:, 11] = mask.max() + 1
        mask[:, 12] = mask.max() + 1
        # points: some fixed, some partially fixed, two tied
        pm = np.arange(Np * 3).reshape((Np, 3)) + 1
        pm[0, :] = 0
        pm[1, 2] = 0
        pm[3, :] = pm[2, :]

        weights = rng.uniform(0.5, 1.5, len(s['ci']))
        cov = np.tile(np.diag([1.0, 2.0]), (len(s['ci']), 1, 1))
        inv_stdev = np.linalg.inv(pycalib.ba.sqrt_symmetric_2x2_mat(cov))

        x0 = np.hstack([pycalib.ba.c2x(cams, mask), pycalib.ba.c2x(s['X'], pm)])
        args = (Nc, Np, s['ci'], s['pi'], s['x'], mask, pm, weights, inv_stdev, cams, s['X'])
        f = lambda x: pycalib.ba.reprojection_error(x, *args)

        # central finite differences
        J = np.zeros((len(f(x0)), len(x0)))
        for k in range(len(x0)):
            h = 1e-6 * max(1, abs(x0[k]))
            e = np.zeros_like(x0)
            e[k] = h
            J[:, k] = (f(x0 + e) - f(x0 - e)) / (2 * h)

        A = pycalib.ba.bundle_adjustment_sparsity(Nc, Np, s['ci'], s['pi'], mask, pm).toarray()
        self.assertEqual(A.shape, J.shape)
        nz = np.abs(J) > 1e-9
        # no dependency is missing in the sparsity pattern
        self.assertFalse(np.any(nz & (A == 0)), np.argwhere(nz & (A == 0))[:5])
        # no extra entry per observation.  (The u and v rows of an observation share the same
        # pattern in A, so structural zeros such as du/dv0 = 0 are allowed.)
        np.testing.assert_array_equal(A[0::2] != 0, A[1::2] != 0)
        np.testing.assert_array_equal(A[0::2] != 0, nz[0::2] | nz[1::2])


class TestBaRecovery(unittest.TestCase):

    def run_ba(self, cams, X, s, **kwargs):
        return pycalib.ba.bundle_adjustment(cams, X, s['ci'], s['pi'], s['x'], verbose=0,
                                            mask=shared_intrinsics_mask(len(cams)), **kwargs)

    def test_recover_intrinsics(self):
        s = make_scene(noise_px=0.3, seed=1)
        cams0, X0 = perturb(s, np.random.default_rng(10))
        cam, X, e, res = self.run_ba(cams0, X0, s)

        # the GT is a feasible solution, so the RMSE must be <= the RMSE at GT
        r_gt = pycalib.ba.project(s['X'][s['pi']], s['cams'][s['ci']]) - s['x']
        e_gt = np.sqrt(np.mean(np.sum(r_gt**2, axis=1)))
        self.assertLessEqual(e, e_gt)
        self.assertLess(e, 0.35)

        # intrinsics are gauge-free, so they can be compared with GT directly.
        # (u0, v0 and k2 are weakly constrained in this scene, so only f and k1 are checked)
        np.testing.assert_allclose(cam[:, 6], s['K'][0, 0], rtol=5e-3)
        np.testing.assert_allclose(cam[:, 9], s['D'][0], atol=0.05)
        # shared
        np.testing.assert_allclose(cam[:, 6:], np.tile(cam[0, 6:], (len(cam), 1)))

    def test_cov_scale_invariance(self):
        """A constant isotropic cov does not change the optimum."""
        s = make_scene(noise_px=0.3, seed=2)
        cams0, X0 = perturb(s, np.random.default_rng(11))
        cam1, X1, e1, _ = self.run_ba(cams0, X0, s)
        cov = np.tile(4.0 * np.eye(2), (len(s['ci']), 1, 1))
        cam2, X2, e2, _ = self.run_ba(cams0, X0, s, cov=cov)
        np.testing.assert_allclose(cam2[:, 6:], cam1[:, 6:], rtol=1e-4, atol=1e-4)
        self.assertAlmostEqual(e1, e2, places=4)

    def test_zero_weight_equals_removal(self):
        """An observation of weight 0 has no effect, i.e., same as removing it."""
        s = make_scene(noise_px=0.3, seed=3)
        cams0, X0 = perturb(s, np.random.default_rng(12))
        k = 7
        s['x'][k] += 50  # outlier
        w = np.ones(len(s['ci']))
        w[k] = 0
        cam1, X1, e1, _ = self.run_ba(cams0, X0, s, weights=w)

        keep = np.arange(len(s['ci'])) != k
        s2 = dict(s, ci=s['ci'][keep], pi=s['pi'][keep], x=s['x'][keep])
        cam2, X2, e2, _ = self.run_ba(cams0, X0, s2)
        np.testing.assert_allclose(cam1[:, 6:], cam2[:, 6:], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(X1, X2, atol=1e-4)
        self.assertAlmostEqual(e1, e2, places=4)

    def test_robust_loss(self):
        """With gross outliers, a robust loss recovers the intrinsics, unlike the linear loss.

        Note: 'huber' and 'cauchy' tend to get stuck at the initial value when the initial
        residuals are much larger than f_scale (= 1 px, fixed in bundle_adjustment()).
        """
        s = make_scene(noise_px=0.3, seed=4)
        rng = np.random.default_rng(13)
        out = rng.choice(len(s['x']), len(s['x']) // 20, replace=False)
        s['x'][out] += rng.uniform(20, 50, (len(out), 2)) * rng.choice([-1, 1], (len(out), 2))
        cams0, X0 = perturb(s, rng)
        cam_l, _, _, _ = self.run_ba(cams0, X0, s, loss='linear')
        cam_r, _, _, _ = self.run_ba(cams0, X0, s, loss='soft_l1')
        err_l = abs(cam_l[0, 6] - s['K'][0, 0])
        err_r = abs(cam_r[0, 6] - s['K'][0, 0])
        self.assertLess(err_r, err_l)
        self.assertLess(err_r / s['K'][0, 0], 2e-3)
        self.assertLess(abs(cam_r[0, 9] - s['D'][0]), 0.05)


if __name__ == '__main__':
    unittest.main()
