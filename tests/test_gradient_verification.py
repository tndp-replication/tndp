"""FD profile, central differences, retry/acceptance and schema regressions."""
from dataclasses import asdict
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import environment
import gradient_verification as experiment
from tndp import finite_difference as fd
from tndp import gradients, implicit_gradient
from tndp.config import ConvexSolverConfig, reference_solver_config


class GradientVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = environment.construct_env(network='toy', device='cpu', float_dtype='float64')
        cls.f = np.full(cls.env.n_line, 1/180.)

    def test_shared_profile_and_ad(self):
        self.assertIs(experiment.evaluate_gradient, gradients.evaluate_gradient)
        self.assertIs(reference_solver_config, implicit_gradient.reference_solver_config)
        for solver in ('MOSEK', 'CLARABEL', 'SLSQP'):
            cfg = reference_solver_config(solver, 1e-8)
            for k, v in fd.RECOVERY_LIMITS.items():
                self.assertEqual(getattr(cfg, k.lower()), v)
            self.assertEqual(cfg.accuracy_mode, 'benchmark')
        self.assertEqual(ConvexSolverConfig().recovery_max_raw_feas_pax_s, 1e-6)

    def test_real_central_difference(self):
        config = reference_solver_config('SLSQP')
        for j in range(self.env.n_line):
            row = fd.fd_component(self.env, self.f, j, 1e-5, config=config)
            self.assertTrue(row['valid'])
            self.assertEqual(row['n_attempts_plus'], 1)
            self.assertEqual(row['n_attempts_minus'], 1)
            self.assertEqual(row['g_FD'], (row['J_plus'] - row['J_minus']) / (2e-5))

    def test_fallback_order_and_reset(self):
        cfg = reference_solver_config()
        snapshot = asdict(cfg)
        calls = []
        def solve(env, f, *, config):
            calls.append((config.power_formulation, config.mosek_params['MSK_IPAR_INTPNT_SOLVE_FORM']))
            ok = len(calls) % 4 == 0
            return dict(J=1., valid=ok, error='' if ok else 'rejected', time_s=0.1,
                        solver_status='optimal', recovery_status='not_needed')
        with patch.object(fd, 'objective_at_once', side_effect=solve):
            for _ in range(2):
                result = fd.objective_at(self.env, self.f, config=cfg)
                self.assertTrue(result['valid'])
                self.assertEqual(result['selected_attempt'], 4)
                self.assertEqual(result['n_attempts'], 4)
                self.assertTrue(result['fallback_used'])
                self.assertEqual(len(json.loads(result['attempt_history'])), 4)
        self.assertEqual(tuple(calls), fd.MOSEK_ATTEMPTS * 2)
        self.assertEqual(asdict(cfg), snapshot)

    def test_rejected_finite_candidate_is_not_valid_gradient(self):
        rejected = [dict(J=j, valid=False, error='rejected', time_s=0.1,
                         solver_status='optimal' if math.isfinite(j) else 'failed')
                    for j in (1., 2., float('nan'), float('nan'))]
        with patch.object(fd, 'objective_at_once', side_effect=[r.copy() for r in rejected] * 2):
            row = fd.fd_component(self.env, self.f, 0, 1e-5, config=reference_solver_config())
        self.assertFalse(row['valid'])
        self.assertTrue(math.isnan(row['g_FD']))
        self.assertEqual(row['g_FD_candidate'], 0.)
        self.assertEqual(row['selected_attempt_plus'], 2)
        self.assertEqual(row['n_attempts_plus'], 4)
        self.assertIsNone(json.loads(row['attempt_history_plus'])[-1]['J'])

    def test_fd_accuracy_and_metrics(self):
        info = dict(solver_status='optimal', benchmark_check_passed=True, objective_per_s=1.,
                    max_OD_flow_error_pax_s=0., max_section_flow_error_pax_s=0.,
                    raw_max_OD_flow_error_pax_s=1e-5, raw_max_section_flow_error_pax_s=0.,
                    delta_U_minimum=0., delta_L_active=0., fw_gap_relative=0.)
        self.assertFalse(fd.fd_accuracy_check(info)[0])
        self.assertTrue(fd.fd_accuracy_check(dict(info, recovery_applied=True))[0])
        self.assertEqual(gradients.gradient_metrics([1., 0.], [1., 0.]), (0., 1.))
        self.assertTrue(all(math.isnan(x) for x in gradients.gradient_metrics([1.], [float('nan')])))

    def test_perturbations_not_clipped_to_design_bounds(self):
        f = self.env.f_max.copy()
        calls = []
        def solve(env, trial, label='', *, config=None):
            calls.append(trial.copy())
            return dict(J=float(trial.sum()), valid=True)
        with patch.object(fd, 'objective_at', side_effect=solve):
            row = fd.fd_component(self.env, f, 0, 1e-5)
        self.assertTrue(row['perturbed_outside_design_bounds'])
        self.assertGreater(calls[0][0], f[0])
        self.assertLess(calls[1][0], f[0])
        with self.assertRaises(ValueError):
            fd.fd_component(self.env, f, 0, f[0])


if __name__ == '__main__':
    unittest.main()
