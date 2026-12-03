import unittest

import numpy as np

from mii import JacobiError, eigh


class JacobiTests(unittest.TestCase):
    def check_decomposition(self, a):
        original = a.copy()
        w, v = eigh(a)
        scale = np.abs(a).max() or 1.
        np.testing.assert_array_equal(a, original)
        np.testing.assert_allclose(w / scale, np.linalg.eigvalsh(a / scale), atol=2e-11)
        np.testing.assert_allclose((a / scale) @ v, v * (w / scale), atol=2e-11)
        np.testing.assert_allclose(v.T @ v, np.eye(len(w)), atol=2e-12)

    def test_exact_cases(self):
        for a in ([[0]], [[0, 0], [0, 0]], np.diag([3., 1., 1.]), [[2, -3], [-3, 2]]):
            self.check_decomposition(np.asarray(a))

    def test_scales_and_indefinite_spectra(self):
        rng = np.random.default_rng(42)
        for n in (2, 5, 16):
            raw = rng.normal(size=(n, n))
            for scale in (1e-290, 1., 1e290):
                self.check_decomposition((raw + raw.T) * scale)

    def test_contracts_and_limits(self):
        for a in ([], [[]], [[1, 2]], [[1, 2], [3, 4]], [[np.inf]], [[np.nan]], [[1j]], [[1], [1, 3]]):
            with self.assertRaises(JacobiError):
                eigh(a)
        for options in (dict(rtol=0), dict(rtol=np.nan), dict(max_rotations=-1), dict(max_rotations=0)):
            with self.assertRaises(JacobiError):
                eigh([[1, 2], [2, 1]], **options)
        with self.assertRaises(JacobiError):
            eigh(np.full((2, 2), np.finfo(float).max))
