import unittest
import numpy as np
import cv2
import pycalib

class TestPyCalibMirror(unittest.TestCase):
    def prepare(self):
        DATA_DIR = './data/mirror/chess/'
        model = np.loadtxt(f'{DATA_DIR}/model.txt')
        #print(f'3D points (#_of_reference_points x 3): {model.shape}')

        input1 = np.loadtxt(f'{DATA_DIR}/input1.txt')
        input2 = np.loadtxt(f'{DATA_DIR}/input2.txt')
        input3 = np.loadtxt(f'{DATA_DIR}/input3.txt')
        input4 = np.loadtxt(f'{DATA_DIR}/input4.txt')
        input5 = np.loadtxt(f'{DATA_DIR}/input5.txt')
        input = np.array([input1, input2, input3, input4, input5])
        #print(f'2D points (#_of_mirrors x #_of_reference_points x 2)): {input.shape}')

        K = np.loadtxt(f'{DATA_DIR}/camera.txt')
        #print(f'K = {K}')

        return model, input, K

    def test_mirror_5(self):
        model, input, K = self.prepare()

        # linear solution
        R0, T0, n0, d0, rep0 = pycalib.mirror.tnm(model, input, K)
        #print(f'Reprojection error (linear) = {rep0:.3} px')
        self.assertLess(rep0, 6.284721)

        # non-linear refinement
        R, T, n, d, rep = pycalib.mirror.tnm_ba(model, input, K, R0, T0, n0, d0)
        #print(f'Reprojection error (BA) = {rep:.3} px')
        self.assertLess(rep, 0.640135)

    def test_mirror_3(self):
        model, input, K = self.prepare()
        input = input[:3]

        # linear solution
        R0, T0, n0, d0, rep0 = pycalib.mirror.tnm(model, input, K)
        #print(f'Reprojection error (linear) = {rep0:.3} px')
        self.assertLess(rep0, 1.51)

        # non-linear refinement
        R, T, n, d, rep = pycalib.mirror.tnm_ba(model, input, K, R0, T0, n0, d0)
        #print(f'Reprojection error (BA) = {rep:.3} px')
        self.assertLess(rep, 0.689)

    def test_mirror_mask(self):
        model, input, K = self.prepare()

        TH = 25
        rng = np.random.default_rng(0)
        for x in input:
            sign = rng.integers(0, 100, len(x))
            x[sign < TH, :] = np.nan
        # print(x)

        # print(f'{TH}% of observations are randomly masked')

        # linear solution
        R0, T0, n0, d0, rep0 = pycalib.mirror.tnm(model, input, K)
        #print(f'Reprojection error (linear) = {rep0:.3} px')
        self.assertLess(rep0, 6.493917)

        # non-linear refinement
        R, T, n, d, rep = pycalib.mirror.tnm_ba(model, input, K, R0, T0, n0, d0)
        #print(f'Reprojection error (BA) = {rep:.3} px')
        self.assertLess(rep, 0.653886)


class TestPyCalibMirrorSynthetic(unittest.TestCase):
    K = np.array([[1000., 0, 320], [0, 1000, 240], [0, 0, 1]])

    def make(self, Xp, R, T, ns, ds):
        q = []
        for n, d in zip(ns, ds):
            H = pycalib.mirror.householder(n, d)
            C = H[:3, :3] @ (R @ Xp.T + T.reshape((3, 1))) + H[:3, 3:]
            x = self.K @ C
            q.append((x[:2] / x[2]).T)
        return np.array(q)

    def test_p3p_with_different_number_of_solutions(self):
        """tnm() with 3 points (P3P) must work even if the number of P3P
        solutions differs between the mirrors."""
        rng = np.random.default_rng(0)
        unit = lambda v: v / np.linalg.norm(v)
        R = cv2.Rodrigues(np.array([0.1, 2.9, 0.05]))[0]
        T = np.array([0.05, 0.1, -0.2])
        n_cases = 0
        for trial in range(100):
            ns = np.array([unit(np.r_[rng.uniform(-0.4, 0.4, 2), -1]) for _ in range(3)])
            ds = rng.uniform(0.4, 0.7, 3)
            Xp = np.c_[rng.uniform(0, 0.2, (3, 2)), np.zeros(3)]
            q = self.make(Xp, R, T, ns, ds)
            counts = {len(cv2.solveP3P(Xp, q[i].reshape((3, 1, 2)), self.K, None, flags=cv2.SOLVEPNP_P3P)[1]) for i in range(3)}
            if len(counts) > 1:
                n_cases += 1
            pycalib.mirror.tnm(Xp, q, self.K)
        self.assertGreater(n_cases, 0)

    def test_cart2sph(self):
        for n in [np.array([-0.287, 0, -0.958]), np.array([0., 0, -1]), np.array([0.3, -0.4, -0.866]), np.array([-0.6, -0.1, 0.79])]:
            n = n / np.linalg.norm(n)
            theta, phi = pycalib.mirror.cart2sph(n)
            np.testing.assert_allclose(pycalib.mirror.sph2cart(theta, phi).flatten(), n, atol=1e-12)
