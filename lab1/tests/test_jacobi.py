import unittest
from fractions import Fraction

import numpy as np
from mii import JacobiError, eigh


class JacobiTests(unittest.TestCase):
    def check_decomposition(self, a):
        original = a.copy()
        w, v = eigh(a)
        scale = np.abs(a).max() or 1.0
        np.testing.assert_array_equal(a, original)
        np.testing.assert_allclose(w / scale, np.linalg.eigvalsh(a / scale), atol=2e-11)
        np.testing.assert_allclose((a / scale) @ v, v * (w / scale), atol=2e-11)
        np.testing.assert_allclose(v.T @ v, np.eye(len(w)), atol=2e-12)

    def test_exact_cases(self):
        for a in ([[0]], [[0, 0], [0, 0]], np.diag([3.0, 1.0, 1.0]), [[2, -3], [-3, 2]]):
            self.check_decomposition(np.asarray(a))

    def test_off_norm_history_includes_initial_and_final_states(self):
        norms = []
        eigh([[2, 3], [3, 2]], epsilon=1e-12, off_norm_history=norms)
        np.testing.assert_allclose(norms, [3 * np.sqrt(2), 0])
        diagonal = []
        eigh([[4]], off_norm_history=diagonal)
        self.assertEqual(diagonal, [0.0])

    def test_scales_and_indefinite_spectra(self):
        rng = np.random.default_rng(42)
        for n in (2, 5, 16):
            raw = rng.normal(size=(n, n))
            for scale in (1e-290, 1.0, 1e290):
                self.check_decomposition((raw + raw.T) * scale)

    def test_matrix_from_handout(self):
        i = np.arange(5)
        a = 1.0 + 3 * (i[:, None] + i[None, :])
        values, vectors = eigh(a, epsilon=1e-22)
        expected = [(65 - np.sqrt(6025)) / 2, 0, 0, 0, (65 + np.sqrt(6025)) / 2]
        np.testing.assert_allclose(values, expected, atol=1e-11, rtol=0)
        self.assertLess(np.linalg.norm(a @ vectors - vectors * values), 1.1e-11)

    def test_contracts_and_limits(self):
        for a in (
            [],
            [[]],
            [[1, 2]],
            [[1, 2], [3, 4]],
            [[np.inf]],
            [[np.nan]],
            [[1j]],
            [[1], [1, 3]],
        ):
            with self.assertRaises(JacobiError):
                eigh(a)
        with self.assertRaises(JacobiError):
            eigh(np.array([[0, 2**53], [2**53 + 1, 0]], dtype=np.int64))
        for options in (
            dict(rtol=0),
            dict(rtol=np.nan),
            dict(max_rotations=-1),
            dict(max_rotations=0),
        ):
            with self.assertRaises(JacobiError):
                eigh([[1, 2], [2, 1]], **options)
        with self.assertRaises(JacobiError):
            eigh(np.full((2, 2), np.finfo(float).max))

    def test_absolute_tolerance_counts_both_halves_and_is_strict(self):
        a = np.array([[0.0, 1.0], [1.0, 0.0]])
        values, _ = eigh(a, epsilon=3.0, max_rotations=0)
        np.testing.assert_array_equal(values, [0.0, 0.0])
        with self.assertRaises(JacobiError):
            eigh(a, epsilon=2.0, max_rotations=0)
        values, _ = eigh(a, epsilon=np.nextafter(2.0, np.inf), max_rotations=0)
        np.testing.assert_array_equal(values, [0.0, 0.0])
        values, _ = eigh(a, epsilon=2.0, max_rotations=1)
        np.testing.assert_allclose(values, [-1.0, 1.0])
        for options in (dict(epsilon=0), dict(epsilon=np.inf), dict(rtol=0.1, epsilon=0.1)):
            with self.assertRaises(JacobiError):
                eigh(a, **options)

    def test_tolerances_must_be_representable_in_float64(self):
        for name in ("epsilon", "rtol"):
            for value in (10**1000, Fraction(1, 10**1000)):
                with self.subTest(name=name, value=value), self.assertRaises(JacobiError):
                    eigh([[1.0, 2.0], [2.0, 1.0]], **{name: value})

    def test_scaling_cannot_falsely_satisfy_absolute_tolerance(self):
        scale = np.ldexp(1.0, 550)
        pivot = np.ldexp(1.02, -520)
        matrix = [[scale, pivot], [pivot, scale]]
        epsilon = float(2 * Fraction(float(np.ldexp(1.01, -520))) ** 2)
        self.assertGreater(2 * Fraction(float(pivot)) ** 2, Fraction(epsilon))
        with self.assertRaises(JacobiError):
            eigh(matrix, epsilon=epsilon, max_rotations=0)

    def test_many_small_entries_still_count_towards_tolerance(self):
        pivot = np.ldexp(1.0, -524)
        matrix = np.full((6, 6), pivot)
        np.fill_diagonal(matrix, np.ldexp(1.0, 550))
        # После масштабирования каждый из 30 элементов равен минимуму subnormal.
        for coefficient in (18, 30):
            with self.subTest(coefficient=coefficient), self.assertRaises(JacobiError):
                eigh(matrix, epsilon=coefficient * pivot**2, max_rotations=0)
        norms = []
        eigh(matrix, epsilon=31 * pivot**2, max_rotations=0, off_norm_history=norms)
        self.assertAlmostEqual(norms[0] / pivot, np.sqrt(30))
        unit = np.nextafter(0.0, 1.0)
        with self.assertRaises(JacobiError):
            eigh(matrix, rtol=2 * unit, max_rotations=0)
        eigh(matrix, rtol=3 * unit, max_rotations=0)

    def test_history_in_original_units_and_invalid_recorder(self):
        norms = []
        eigh([[1e308, 1e-200], [1e-200, 1e308]], off_norm_history=norms)
        self.assertAlmostEqual(norms[0] / 1e-200, np.sqrt(2))
        with self.assertRaises(JacobiError):
            eigh([[1.0]], off_norm_history=())
        largest = np.finfo(float).max
        norms = []
        values, _ = eigh([[0.0, largest], [largest, 0.0]], off_norm_history=norms)
        np.testing.assert_array_equal(values, [-largest, largest])
        self.assertEqual(norms, [np.inf, 0.0])
