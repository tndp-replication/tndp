"""CPU regression checks for the expanded-path DP solver."""
from dataclasses import asdict, replace
import unittest

import numpy as np

import environment
import double_projection as driver
from tndp.config import DPParameters
from tndp.costs import DoubleProjectionCosts, FixedFrequencyModel
from tndp.double_projection import DoubleProjectionProblem, SimplexProjector, grouped_argmin, solve_assignment


class DoubleProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = environment.construct_env(network='toy', device='cpu', float_dtype='float64')

    def test_defaults_and_driver_api(self):
        self.assertEqual(asdict(DPParameters()), dict(
            alpha=5.0, delta=0.9, xi=0.8, sigma_min=0.2, e_tol=1e-3,
            inner_iterations=20, max_iterations=10000, max_column_rounds=1000,
            time_limit_s=None, tol_u=None, tol_l=None, max_backtracks=60,
            min_alpha=1e-14, print_every=0))
        self.assertIs(driver.DPParameters, DPParameters)
        self.assertIs(driver.DoubleProjectionProblem, DoubleProjectionProblem)
        self.assertEqual(driver._DP_DEFAULTS, DPParameters())

    def test_grouped_min_and_projection(self):
        groups = np.array([1, 0, 1, 0])
        minimum, argmin = grouped_argmin(np.array([3., 2., 3., 2.]), groups, 2)
        np.testing.assert_array_equal(minimum, [2., 3.])
        np.testing.assert_array_equal(argmin, [1, 0])
        projected = SimplexProjector(groups, np.array([2., 4.]))(np.array([2., 3., 1., 1.]))
        np.testing.assert_allclose(projected, [2.5, 2., 1.5, 0.], rtol=0., atol=1e-14)

    def test_sparse_backends_agree(self):
        f = np.full(self.env.n_line, 1/300.)
        chi = np.arange(1, self.env.n_strategy+1) * 0.01
        model = DoubleProjectionCosts(self.env, f)
        psi, vb, vo = model.evaluate(chi)
        potential, psi_ref, vb_ref, vo_ref = FixedFrequencyModel(self.env, f).evaluate(chi)
        for a, b in ((psi, psi_ref), (vb, vb_ref), (vo, vo_ref)):
            np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(model.potential(chi, vb, vo), potential, rtol=1e-13)

    def test_reference_toy_solutions(self):
        problem = DoubleProjectionProblem(self.env)
        # Reference objectives and iteration counts for the toy scenarios.
        for headway, objective, updates in [(3,1770.9826722047071,149),
                                            (9,5080.709820518139,48),
                                            (15,10006.68914538834,42)]:
            with self.subTest(headway=headway):
                f = np.full(self.env.n_line, 1/(60*headway))
                result = solve_assignment(self.env, f, problem=problem, store_history=True)
                info = result['info']
                self.assertTrue(info['converged'])
                self.assertEqual(info['stop_reason'], 'converged')
                self.assertEqual(info['dp_iterations'], updates)
                np.testing.assert_allclose(info['objective_per_hour'], objective, rtol=1e-10)
                np.testing.assert_allclose(self.env.Sigma @ result['v'], self.env.d, rtol=0., atol=1e-12)
                np.testing.assert_allclose(self.env.Gamma @ result['chi'], self.env.Lambda @ result['v'], rtol=0., atol=1e-12)

    def test_iteration_limit_and_invalid_parameters(self):
        problem = DoubleProjectionProblem(self.env)
        result = problem.solve(self.env.f0, replace(DPParameters(), max_iterations=1), store_history=True)
        self.assertEqual(result['info']['stop_reason'], 'max_iterations')
        self.assertEqual(result['info']['dp_iterations'], 1)
        self.assertFalse(result['info']['converged'])
        with self.assertRaises(ValueError):
            problem.solve(self.env.f0, replace(DPParameters(), alpha=0.))


if __name__ == '__main__':
    unittest.main()
