import unittest

import numpy as np

from methods import _minimize, _update, gradient_descent, bfgs
from problem import generate_data, initial_point, loss_and_grad


class Tests(unittest.TestCase):
    def test_quadratic(self):
        A = np.array([[8., 2.], [2., 3.]])
        rhs = np.array([3., 1.])
        exact = np.linalg.solve(A, rhs)

        def fun(x):
            return 0.5 * x @ A @ x - rhs @ x, A @ x - rhs

        for use_bfgs in (False, True):
            x, h = _minimize(fun, np.array([3., -2.]), 1e-7, 1000, use_bfgs)
            self.assertEqual(h["status"], "converged")
            self.assertLess(h["alpha"][0], 1)
            np.testing.assert_allclose(x, exact, rtol=0, atol=1e-7)
            self.assertTrue(np.all(np.diff(h["loss"]) <= 0))

    def test_secant(self):
        H = np.diag([2., 3.])
        s, r = np.array([1., 2.]), np.array([3., 4.])
        B, ok = _update(H, s, r)
        self.assertTrue(ok)
        np.testing.assert_allclose(B @ r, s)
        np.testing.assert_allclose(B, B.T)
        self.assertGreater(np.linalg.eigvalsh(B).min(), 0)
        self.assertFalse(_update(H, s, -r)[1])

    def test_stops(self):
        def blocked(x):
            if x[0] != 0:
                return np.inf, np.array([np.nan])
            return 1., np.ones(1)

        for flag in (False, True):
            _, h = _minimize(blocked, [0.], 1e-6, 3, flag)
            self.assertEqual(h["status"], "line_search_failed")
            self.assertEqual(h["n_eval"], 51)
            _, h = _minimize(blocked, [0.], 1e-6, 0, flag)
            self.assertEqual(h["status"], "max_iter")
            _, h = _minimize(lambda x: (0., x), [0.], 1e-6, 0, flag)
            self.assertEqual(h["status"], "converged")

    def test_path(self):
        y, b, _ = generate_data()
        start = initial_point(y, b)
        for method in (gradient_descent, bfgs):
            z, h = method(start, y, b, max_iter=10, save_path=True)
            self.assertEqual(len(h["path"]), 11)
            np.testing.assert_array_equal(h["path"][0], start)
            np.testing.assert_array_equal(h["path"][-1], z)

    def test_model(self):
        y, b, _ = generate_data()
        z = initial_point(y, b)
        before = z.copy()
        for method in (gradient_descent, bfgs):
            x, h = method(z, y, b, max_iter=500)
            np.testing.assert_array_equal(z, before)
            f, g = loss_and_grad(x, y, b)
            self.assertAlmostEqual(f, h["loss"][-1])
            self.assertAlmostEqual(np.linalg.norm(g, np.inf), h["grad_norm"][-1])
            self.assertTrue(np.all(np.diff(h["time"]) >= 0))
            self.assertTrue(np.all(np.diff(h["loss"]) <= 0))
            self.assertEqual(len(h["alpha"]) + 1, len(h["loss"]))
            self.assertLess(f, h["loss"][0])
            self.assertEqual(h["status"] == "converged", np.linalg.norm(g, np.inf) <= 1e-6)


if __name__ == "__main__":
    unittest.main()
