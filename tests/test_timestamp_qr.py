import unittest
import os
from datetime import datetime, timezone, timedelta
import numpy as np
import pycalib

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'qrtimecode')


class TestStr2Datetime(unittest.TestCase):

    def test_gopro(self):
        # GoPro Labs QR format: oTyymmddHHMMSS.sss (local time, no timezone)
        ts = pycalib.timestamp.str2datetime_gopro('oT241129123456.789')
        self.assertEqual(ts, datetime(2024, 11, 29, 12, 34, 56, 789000))

    def test_iso(self):
        ts = pycalib.timestamp.str2datetime_iso('2024-11-29T12:34:56.789+09:00')
        self.assertEqual(ts, datetime(2024, 11, 29, 12, 34, 56, 789000, tzinfo=timezone(timedelta(hours=9))))


class TestDetectQRCode(unittest.TestCase):

    def check_sequence(self, X, Y, fps):
        X = np.asarray(X)
        Y = np.asarray(Y)
        self.assertGreater(len(X), 30)
        self.assertTrue(np.all(np.diff(X) >= 0))
        # the timestamps increase linearly with the frame index at the frame rate
        alpha, beta = np.polyfit(X, Y, 1)
        self.assertAlmostEqual(alpha * fps, 1.0, delta=0.01)
        # residuals are within a frame
        self.assertLess(np.sqrt(np.mean((Y - (alpha * X + beta))**2)), 1.0 / fps)

    def test_gopro(self):
        X, Y, fps = pycalib.timestamp.detect_qrcode_gopro(os.path.join(DATA_DIR, 'sample-gopro.mp4'))
        self.assertEqual(fps, 60)
        self.check_sequence(X, Y, fps)

    def test_iso(self):
        X, Y, fps = pycalib.timestamp.detect_qrcode_gopro(os.path.join(DATA_DIR, 'sample-iso.mp4'), fmt='iso')
        self.check_sequence(X, Y, fps)

    def test_begin_end(self):
        X, Y, fps = pycalib.timestamp.detect_qrcode_gopro(os.path.join(DATA_DIR, 'sample-gopro.mp4'), begin=10, end=40)
        self.assertGreater(len(X), 0)
        self.assertGreaterEqual(min(X), 10)
        self.assertLess(max(X), 40)


class TestEstimateOffsetFromVideos(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X, cls.Y, cls.fps = [], [], []
        for i in (1, 2, 3):
            X, Y, fps = pycalib.timestamp.detect_qrcode_gopro(os.path.join(DATA_DIR, f'sample-{i}.mp4'))
            cls.X.append(np.asarray(X))
            cls.Y.append(np.asarray(Y))
            cls.fps.append(fps)

    def test_offsets(self):
        fps = self.fps[0]
        o_ls, a_ls, b_ls, r_ls = pycalib.timestamp.estimate_offset(self.X, self.Y)
        o_f, a_f, b_f, r_f = pycalib.timestamp.estimate_offset(self.X, self.Y, fps=fps)

        # the least-squares frame rate is close to the nominal one
        self.assertAlmostEqual(a_ls * fps, 1.0, delta=0.01)
        self.assertEqual(a_f, 1.0 / fps)
        # residuals are within a frame
        self.assertTrue(np.all(r_ls < 1.0 / fps))
        self.assertTrue(np.all(r_f < 1.0 / fps))
        # the two estimates agree within ~1 frame
        np.testing.assert_allclose(o_ls, o_f, atol=1.5)
        self.assertEqual(o_ls[0], 0)

        # x_c = x_0 + offset[c] gives the same timestamp
        for c in range(3):
            x0 = self.X[0][len(self.X[0]) // 2]
            y0 = a_ls * x0 + b_ls[0]
            yc = a_ls * (x0 + o_ls[c]) + b_ls[c]
            self.assertAlmostEqual(y0, yc, delta=1e-6)


if __name__ == '__main__':
    unittest.main()
