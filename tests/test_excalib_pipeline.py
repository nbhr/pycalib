import unittest
import numpy as np
import cv2
import pycalib


def make_scene(*, n_cameras=5, n_points=150, noise_px=0.0, seed=0, distortion=True):
    """N cameras around the origin looking at random 3D points (with lens distortion)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n_points, 3))

    K_all, D_all, R_all, t_all = [], [], [], []
    for c in range(n_cameras):
        th = 2 * np.pi * c / n_cameras + rng.uniform(-0.2, 0.2)
        eye = np.array([5 * np.cos(th), rng.uniform(-1, 1), 5 * np.sin(th)])
        R, t = pycalib.calib.lookat(eye, rng.uniform(-0.1, 0.1, 3), np.array([0, 1., 0]))
        f = 800 + rng.uniform(-50, 50)
        K = np.array([[f, 0, 320 + rng.uniform(-10, 10)], [0, f, 240 + rng.uniform(-10, 10)], [0, 0, 1]])
        D = np.r_[rng.uniform(-0.1, 0.1, 2), rng.uniform(-1e-3, 1e-3, 2), 0.0] if distortion else np.zeros(5)
        K_all.append(K)
        D_all.append(D)
        R_all.append(R)
        t_all.append(t.reshape((3, 1)))
    K_all, D_all, R_all, t_all = map(np.array, (K_all, D_all, R_all, t_all))

    camera_indices = np.repeat(np.arange(n_cameras), n_points)
    point_indices = np.tile(np.arange(n_points), n_cameras)
    x = []
    for K, D, R, t in zip(K_all, D_all, R_all, t_all):
        x.append(cv2.projectPoints(X, cv2.Rodrigues(R)[0], t, K, D)[0].reshape((-1, 2)))
    x = np.vstack(x) + rng.normal(0, noise_px, (n_cameras * n_points, 2))

    return dict(X=X, K=K_all, D=D_all, R=R_all, t=t_all,
                camera_indices=camera_indices, point_indices=point_indices, points_2d=x, rng=rng)


def gt_in_cam0(s):
    """GT poses and points in the gauge of excalibN(): camera 0 = WCS, |t_1| = 1."""
    R, t = pycalib.calib.rebase_all(s['R'], s['t'])
    scale = np.linalg.norm(t[1])
    X0 = (s['R'][0] @ s['X'].T + s['t'][0]).T / scale
    return R, t / scale, X0


def rot_err_deg(R1, R2):
    return np.degrees(np.arccos(np.clip((np.trace(R1 @ R2.T) - 1) / 2, -1, 1)))


class TestExcalibPipeline(unittest.TestCase):

    def test_undistortN(self):
        s = make_scene()
        p = pycalib.calib.undistortN(s['K'], s['D'], s['camera_indices'], s['points_2d'])
        # undistorted points = projection without distortion
        for c in range(len(s['K'])):
            q = cv2.projectPoints(s['X'], cv2.Rodrigues(s['R'][c])[0], s['t'][c], s['K'][c], None)[0].reshape((-1, 2))
            np.testing.assert_allclose(p[s['camera_indices'] == c], q, atol=1e-6)

    def test_triangulateN(self):
        s = make_scene()
        P = np.array([K @ np.hstack([R, t]) for K, R, t in zip(s['K'], s['R'], s['t'])])
        # drop some observations, but keep >= 2 per point
        keep = np.ones(len(s['points_2d']), dtype=bool)
        keep[s['rng'].choice(np.where(s['camera_indices'] >= 2)[0], 200, replace=False)] = False
        Y, pids = pycalib.calib.triangulateN(s['K'], s['D'], P, s['camera_indices'][keep], s['point_indices'][keep], s['points_2d'][keep])
        np.testing.assert_array_equal(pids, np.arange(len(s['X'])))
        np.testing.assert_allclose(Y.T, s['X'], atol=1e-6)

    def test_excalib(self):
        s = make_scene(distortion=False)
        # cameras 0 and 1 with the same intrinsics
        K = s['K'][0]
        x0 = cv2.projectPoints(s['X'], cv2.Rodrigues(s['R'][0])[0], s['t'][0], K, None)[0].reshape((-1, 2))
        x1 = cv2.projectPoints(s['X'], cv2.Rodrigues(s['R'][1])[0], s['t'][1], K, None)[0].reshape((-1, 2))
        R, t, E, status = pycalib.calib.excalib(x0, x1, K, np.zeros(5))
        R_gt, t_gt = pycalib.calib.rebase(s['R'][0], s['t'][0], s['R'][1], s['t'][1])
        self.assertLess(rot_err_deg(R, R_gt), 1e-3)
        np.testing.assert_allclose(t.flatten(), (t_gt / np.linalg.norm(t_gt)).flatten(), atol=1e-4)

    def test_excalib2_with_outliers(self):
        s = make_scene()
        idx0 = s['camera_indices'] == 0
        idx1 = s['camera_indices'] == 1
        x0 = s['points_2d'][idx0].copy()
        x1 = s['points_2d'][idx1].copy()
        # 20% outliers
        out = s['rng'].choice(len(x1), len(x1) // 5, replace=False)
        x1[out] += s['rng'].uniform(30, 100, (len(out), 2)) * s['rng'].choice([-1, 1], (len(out), 2))
        R, t, E, status, X = pycalib.calib.excalib2(x0, x1, s['K'][0], s['D'][0], s['K'][1], s['D'][1])
        R_gt, t_gt = pycalib.calib.rebase(s['R'][0], s['t'][0], s['R'][1], s['t'][1])
        self.assertLess(rot_err_deg(R, R_gt), 1e-2)
        np.testing.assert_allclose(t.flatten(), (t_gt / np.linalg.norm(t_gt)).flatten(), atol=1e-3)
        # most of the outliers are rejected, and most of the inliers are kept
        status = status.flatten() > 0
        self.assertLess(np.sum(status[out]), 0.1 * len(out))
        inl = np.setdiff1d(np.arange(len(x1)), out)
        self.assertGreater(np.mean(status[inl]), 0.9)
        # 3D points of the inliers up to scale
        X_gt = (s['R'][0] @ s['X'].T + s['t'][0]) / np.linalg.norm(t_gt)
        np.testing.assert_allclose(X[:, inl], X_gt[:, inl], atol=1e-3)

    def test_excalibN_noise_free(self):
        s = make_scene()
        R, t, Y, pids = pycalib.calib.excalibN(s['K'], s['D'], s['camera_indices'], s['point_indices'], s['points_2d'])
        R_gt, t_gt, X_gt = gt_in_cam0(s)
        for c in range(len(R)):
            self.assertLess(rot_err_deg(R[c], R_gt[c]), 1e-3)
        np.testing.assert_allclose(t, t_gt, atol=1e-4)
        np.testing.assert_allclose(Y, X_gt, atol=1e-4)

    def test_excalibN_noisy(self):
        s = make_scene(noise_px=0.5, seed=1)
        R, t, Y, pids = pycalib.calib.excalibN(s['K'], s['D'], s['camera_indices'], s['point_indices'], s['points_2d'])
        R_gt, t_gt, X_gt = gt_in_cam0(s)
        # excalibN() is a linear initializer (8-point F per pair + registration), and this scene
        # (points in a 2x2x2 box seen from ~5) is weakly conditioned.  Errors of 1-3 deg are expected.
        for c in range(len(R)):
            self.assertLess(rot_err_deg(R[c], R_gt[c]), 5.0)
        self.assertLess(np.max(np.linalg.norm(t - t_gt, axis=1)), 0.15)
        self.assertLess(np.median(np.linalg.norm(Y - X_gt, axis=1)), 0.05 * np.max(np.abs(X_gt)))

    def test_pose_registration_noisy_pairs(self):
        """pose_registration() with noisy pairwise R and t recovers the global poses."""
        s = make_scene()
        rng = np.random.default_rng(2)
        Nc = len(s['R'])
        pairs = {}
        for i in range(Nc):
            for j in range(i + 1, Nc):
                Rij, tij = pycalib.calib.rebase(s['R'][i], s['t'][i], s['R'][j], s['t'][j])
                Rij = cv2.Rodrigues(cv2.Rodrigues(Rij)[0] + rng.normal(0, 1e-3, (3, 1)))[0]
                tij = tij.flatten() / np.linalg.norm(tij) + rng.normal(0, 1e-3, 3)
                pairs[i, j] = np.hstack([Rij, (tij / np.linalg.norm(tij)).reshape((3, 1))])
        R, T, Rerr, Terr = pycalib.calib.pose_registration(Nc, pairs)
        R, T = pycalib.calib.rebase_all(R.reshape((Nc, 3, 3)), T.reshape((Nc, 3, 1)), normalize_scaling=True)
        R_gt, t_gt, _ = gt_in_cam0(s)
        for c in range(Nc):
            self.assertLess(rot_err_deg(R[c], R_gt[c]), 0.5)
        self.assertLess(np.max(np.linalg.norm(T - t_gt, axis=1)), 0.02)

    def test_bal_recalib(self):
        s = make_scene()
        cams = pycalib.ba.encode_camera_params(s['R'], s['t'], s['K'], np.c_[s['D'], np.zeros((len(s['D']), 3))])
        # recalib from 2D observations only (the poses in `cams` are ignored)
        cams_noisy = cams.copy()
        cams_noisy[:, :6] = 0
        new_cams, X = pycalib.bal.bal_recalib(cams_noisy, s['camera_indices'], s['point_indices'], s['points_2d'])
        R_gt, t_gt, X_gt = gt_in_cam0(s)
        R, t, K, D = pycalib.ba.decode_camera_params(new_cams)
        for c in range(len(R)):
            self.assertLess(rot_err_deg(R[c], R_gt[c]), 1e-3)
        np.testing.assert_allclose(t, t_gt, atol=1e-4)
        np.testing.assert_allclose(X, X_gt, atol=1e-4)
        # intrinsics are kept
        np.testing.assert_allclose(new_cams[:, 6:], cams[:, 6:])


if __name__ == '__main__':
    unittest.main()
