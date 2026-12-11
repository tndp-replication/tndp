"""ID optimization checks (small real SLSQP solve plus controlled failure branches)."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import unittest
from unittest.mock import patch

import numpy as np
import environment
import main_optimization as ad
import implicit_optimization as driver
from tndp.config import ConvexSolverConfig
from tndp import implicit_optimization as core
from tndp.config import ImplicitGradientConfig


class ImplicitOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = environment.construct_env(network='toy', device='cpu', float_dtype='float64')
        cls.f0 = np.full(cls.env.n_line, 1/180.)
        cls.params = ad.resolve_parameters(cls.env, max_design_iterations=3)

    def candidate(self, *, valid=True, equilibrium_valid=True, gradient=None):
        if gradient is None:
            gradient = np.full(self.env.n_line, 1.)
        return dict(gradient=gradient, summary=dict(
            valid=valid, equilibrium_valid=equilibrium_valid,
            objective_per_s=2.0, objective_per_hour=7200.,
            delta_U=0., delta_L=0., equilibrium_time_s=.1, implicit_time_s=.1,
            passenger_cost_per_s=1., operating_cost_per_s=1.,
        ))

    def run_mock(self, outcomes, **kwargs):
        with patch.object(core.ig, 'evaluate_implicit_gradient', side_effect=outcomes) as evaluate:
            result = core.run_implicit_optimization(self.env, self.params, self.f0,
                                                       solver='SLSQP', print_every=0, **kwargs)
        for call in evaluate.call_args_list:
            self.assertFalse(call.kwargs['strict_validation'])
            self.assertFalse(call.kwargs['check_support'])
            self.assertEqual(call.kwargs['params'].mixed_null_rel_tol, 1e-3)
        return result

    def test_real_toy_output_and_no_global_mutation(self):
        previous_params = ImplicitGradientConfig()
        previous_solver = ConvexSolverConfig()
        with TemporaryDirectory() as tmp:
            result = driver.optimize(self.env, self.params, self.f0, solver='SLSQP',
                                     output_dir=tmp, print_every=0, save_every=1)
            self.assertTrue(result['history'][0]['valid'])
            self.assertEqual(result['summary']['evaluated_iterations'], 3)
            self.assertTrue(result['summary']['final_evaluation_valid'])
            self.assertEqual(sorted(p.name for p in Path(tmp).glob('*.csv')),
                             ['assignment_toy.csv', 'final_evaluation_toy.csv', 'frequency_toy.csv',
                              'optimization_toy.csv', 'summary_toy.csv'])
            contract = json.loads((Path(__file__).resolve().parents[1]/'output_contract.json').read_text())
            for name in ('summary', 'frequency'):
                with (Path(tmp)/f'{name}_toy.csv').open(newline='') as f:
                    self.assertEqual(next(csv.reader(f)), contract[f'runs/implicit_optimization/{name}_SiouxFalls.csv']['columns'])
            expected = np.array([result['history'][-1][f'f_{int(l)}_veh_h']/3600 for l in self.env.line_ids])
            np.testing.assert_allclose(result['f'], expected, atol=1e-18, rtol=1e-15)
        self.assertEqual(ImplicitGradientConfig(), previous_params)
        self.assertEqual(ConvexSolverConfig(), previous_solver)

    def test_failed_equilibrium_returns_previous_design(self):
        result = self.run_mock([self.candidate(), self.candidate(valid=False, equilibrium_valid=False)])
        self.assertEqual(result['summary']['stop_reason'], 'equilibrium_failed')
        self.assertEqual(result['summary']['final_iteration'], 0)
        np.testing.assert_array_equal(result['f'], self.f0)

    def test_invalid_gradient_keeps_evaluated_design(self):
        result = self.run_mock([self.candidate(), self.candidate(valid=False)])
        self.assertEqual(result['summary']['stop_reason'], 'implicit_gradient_failed')
        self.assertEqual(result['summary']['final_iteration'], 1)
        self.assertFalse(result['summary']['final_gradient_valid'])
        self.assertFalse(np.array_equal(result['f'], self.f0))

    def test_first_failure(self):
        result = self.run_mock([RuntimeError('mock solve failure')])
        self.assertIsNone(result['f'])
        self.assertEqual(result['summary']['stop_reason'], 'equilibrium_failed')
        self.assertIn('mock solve failure', result['summary']['error'])

    def test_converged_checkpoint(self):
        checkpoints = []
        result = self.run_mock([self.candidate(gradient=np.zeros(self.env.n_line))],
                               on_checkpoint=lambda rows: checkpoints.append(len(rows)))
        self.assertEqual(result['summary']['stop_reason'], 'converged')
        self.assertEqual(checkpoints, [1, 1])
        np.testing.assert_array_equal(result['f'], self.f0)

    def test_interrupted(self):
        result = self.run_mock([self.candidate(), KeyboardInterrupt()])
        self.assertEqual(result['summary']['stop_reason'], 'interrupted')
        self.assertEqual(result['summary']['evaluated_iterations'], 1)
        np.testing.assert_array_equal(result['f'], self.f0)

    def test_time_budget_is_cumulative_and_checked_between_steps(self):
        with patch.object(core, 'perf_counter', side_effect=[0., .2]):
            result = self.run_mock([self.candidate()], time_limit_s=.1)
        self.assertEqual(result['summary']['stop_reason'], 'time_limit')
        self.assertEqual(result['summary']['optimization_time_s'], .2)
        self.assertEqual(result['summary']['evaluated_iterations'], 1)
        np.testing.assert_array_equal(result['f'], self.f0)

    def test_optimization_profile_does_not_change_verification(self):
        base = ImplicitGradientConfig()
        self.assertEqual(core.optimization_gradient_config(base), replace(base, mixed_null_rel_tol=1e-3))
        self.assertEqual(base.mixed_null_rel_tol, 1e-5)


if __name__ == '__main__':
    unittest.main()
