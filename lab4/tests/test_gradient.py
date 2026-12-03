import unittest
from unittest.mock import patch

import numpy as np

import main as mlp


class LectureGradientTests(unittest.TestCase):
    def test_sse_gradient_by_central_difference(self):
        x = np.array([[-.8, .2], [.4, .9], [1., -.3]])
        y = np.array([.5, .2, -.3])
        params = mlp.initialize(2, 3)
        _, gradients = mlp.sse_gradient(x, y, params)
        for value, grad in zip(params, gradients):
            for idx in np.ndindex(value.shape):
                initial = value[idx]
                value[idx] = initial + 1e-6
                right = np.sum((mlp.forward(x, params)[0] - y)**2)
                value[idx] = initial - 1e-6
                left = np.sum((mlp.forward(x, params)[0] - y)**2)
                value[idx] = initial
                self.assertAlmostEqual(grad[idx], (right-left)/2e-6, places=7)

    def test_heaviside_at_zero_from_slide_27(self):
        params = [np.zeros((1,1)), np.zeros(1), np.array([[3.]]), np.zeros(1)]
        _, (dw, db, dv, dc) = mlp.sse_gradient(np.array([[2.]]), np.ones(1), params)
        np.testing.assert_array_equal([dw.item(), db.item(), dv.item(), dc.item()], [-12., -6., 0., -2.])

    def test_small_loss_change_does_not_imply_stationarity(self):
        with patch.object(mlp, "ETA", 1e-30), patch.object(mlp, "LIMIT", 3):
            _, loss, norm = mlp.fit(np.array([[1.], [2.]]), np.array([2., 4.]), 2)
        self.assertEqual(loss[0], loss[-1])
        self.assertGreater(norm[-1], mlp.DELTA)
        self.assertEqual(len(loss)-1, 3)

    def test_continuation_matches_uninterrupted_fit(self):
        x = np.array([[-1.], [.25], [2.]])
        y = np.array([.5, 1., -.25])
        initial = mlp.initialize(1, 4)
        first, losses, _ = mlp.gradient_descent(x, y, initial, 0, 3)
        saved = [value.copy() for value in first]
        second, tail, _ = mlp.gradient_descent(x, y, first, 3, 8)
        reference, full, _ = mlp.gradient_descent(x, y, initial, 0, 8)
        np.testing.assert_array_equal(losses + tail[1:], full)
        for before, after, final, expected in zip(saved, first, second, reference):
            np.testing.assert_array_equal(before, after)
            np.testing.assert_array_equal(final, expected)

    def test_continuation_respects_gradient_tolerance(self):
        x = np.array([[1.], [2.]])
        params = mlp.initialize(1, 2)
        y = mlp.forward(x, params)[0]
        for limit in (3, 8):
            params, losses, norms = mlp.gradient_descent(x, y, params, 0, limit)
            self.assertEqual(losses, [0.])
            self.assertEqual(norms, [0.])
