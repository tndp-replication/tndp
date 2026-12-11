"""CPU regression checks for the SO-DP benchmark; no saved numerical results required."""
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import csv
import unittest

import numpy as np

import environment
import surrogate_optimization as driver
from tndp import surrogate_optimization as so
from tndp.config import DPParameters, SurrogateParameters


class SurrogateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = environment.construct_env(network='toy', device='cpu', float_dtype='float64')

    def test_surrogate_configuration(self):
        self.assertEqual(asdict(SurrogateParameters()), dict(
            search_seed=42, n_initial=None, n_candidates=512, n_local_starts=6,
            local_maxiter=80, perturb_scales=(0.02, 0.10, 0.25),
            value_weights=(0.3, 0.5, 0.8, 0.95), min_sample_distance=1e-6))
        self.assertEqual(asdict(so.default_dp_parameters()), asdict(DPParameters()))
        self.assertEqual(asdict(driver.default_dp_parameters()), asdict(DPParameters()))
        self.assertIs(driver.SurrogateOptimizer, so.SurrogateOptimizer)
        self.assertIs(driver.SurrogateParameters, SurrogateParameters)

    def test_lhs_and_rbf(self):
        x0 = np.array([0.1, 0.5, 0.8])
        X = so.anchored_lhs(5, x0, np.random.default_rng(42))
        np.testing.assert_array_equal(X[0], x0)
        for j in range(X.shape[1]):
            np.testing.assert_array_equal(np.sort(np.floor(X[:, j]*5)), np.arange(5))
        y = np.array([2., 1., 3., 5., 4.])
        model = so.CubicRBF(X, y)
        np.testing.assert_allclose(model.predict(X), y, rtol=0., atol=1e-12)
        z = np.array([0.4, 0.3, 0.6])
        _, grad = model.value_grad(z)
        h = 1e-6
        fd = np.array([(model.value_grad(z+h*e)[0]-model.value_grad(z-h*e)[0])/(2*h)
                       for e in np.eye(3)])
        np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-8)

    def test_toy_search_and_output(self):
        # Reference trajectory for a fixed seed and evaluation cap.
        expected = [2669.9149297720232, 1301.2056966405585, 1376.6909121961858,
                    1338.607569697546, 1233.0415831163195, 1251.4098785246463,
                    1284.5631573255057, 1245.0458992934334]
        with TemporaryDirectory() as directory:
            result = driver.optimize(self.env, time_limit_s=180, max_evaluations=8,
                                     output_dir=directory, print_every=0, save_every=2)
            self.assertEqual(result['summary']['stop_reason'], 'max_evaluations')
            self.assertEqual([row['phase'] for row in result['evaluations']],
                             ['initial', 'lhs', 'lhs', 'lhs', 'rbf', 'rbf', 'rbf', 'rbf'])
            self.assertTrue(all(row['candidate_valid'] for row in result['evaluations']))
            np.testing.assert_allclose([row['objective_per_hour'] for row in result['evaluations']],
                                       expected, rtol=1e-9)
            np.testing.assert_allclose(result['f'], [1/60, 1/900, 1/60], rtol=1e-12)
            self.assertEqual(result['summary']['final_iteration'], 4)
            self.assertEqual({p.name for p in Path(directory).glob('*.csv')},
                             {f'{k}_toy.csv' for k in ('evaluations','optimization','summary','frequency','assignment')})
            for key in ('evaluations', 'optimization'):
                with (Path(directory)/f'{key}_toy.csv').open(newline='') as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 8)

    def test_failed_dp_sample_is_not_accepted(self):
        run = so.SurrogateOptimizer(self.env, dp_params=replace(DPParameters(), max_iterations=1))
        result = run.step(time_limit_s=60)
        self.assertFalse(result['evaluation']['candidate_valid'])
        self.assertFalse(result['history_row']['incumbent_valid'])
        self.assertIsNone(run.incumbent)
        self.assertEqual(len(run.samples), 0)
        self.assertEqual(len(run.evaluations), 1)
        self.assertIsNone(run.stop_reason)

    def test_out_of_budget_candidate_is_not_accepted(self):
        run = so.SurrogateOptimizer(self.env)
        fake = dict(info=dict(converged=True, objective_per_hour=1.,
                             max_OD_flow_error_pax_s=0., max_section_flow_error_pax_s=0.))
        # Calls: start, search completion, deadline check, remaining, DP start,
        # DP elapsed, completion timestamp. The DP result is valid but too late.
        with patch.object(run.problem, 'solve', return_value=fake), \
             patch.object(so, 'perf_counter', side_effect=[0., .1, .2, .3, .4, 1.1, 1.2]):
            result = run.step(time_limit_s=1.)
        self.assertFalse(result['evaluation']['within_budget'])
        self.assertFalse(result['evaluation']['candidate_valid'])
        self.assertIsNone(run.incumbent)
        self.assertEqual(run.stop_reason, 'time_limit')

    def test_interrupt_and_time_budget(self):
        run = so.SurrogateOptimizer(self.env)
        run.cumulative_time_s = 2.
        so.run_search(run, time_limit_s=1.)
        self.assertEqual(run.stop_reason, 'time_limit')
        run = so.SurrogateOptimizer(self.env)
        start = run.cumulative_time_s
        with patch.object(run, 'step', side_effect=KeyboardInterrupt), \
             patch.object(so, 'perf_counter', side_effect=[10., 10.5]):
            so.run_search(run, time_limit_s=100.)
        self.assertEqual(run.stop_reason, 'interrupted')
        self.assertAlmostEqual(run.cumulative_time_s, start+.5)


if __name__ == '__main__':
    unittest.main()
