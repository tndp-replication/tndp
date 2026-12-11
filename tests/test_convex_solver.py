"""Small CPU smoke tests; no commercial solver or saved numerical results required.

Run from the project root: python -m unittest discover -s tests -p 'test_convex_solver.py'
"""
from dataclasses import replace
import unittest

import numpy as np

import environment
from tndp.config import ConvexSolverConfig
from tndp.convex_solver import (
    FixedFrequencyModel, postprocess, recover_numerical_flows, solve_equilibrium,
)


class ConvexSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = environment.construct_env(network='toy', device='cpu', float_dtype='float64')
        cls.f = np.full(cls.env.n_line, 1 / 300.)
        cls.cfg = replace(ConvexSolverConfig(), solver='SLSQP',
                          slsqp_options={'ftol': 1e-12, 'maxiter': 1000, 'disp': False})
        cls.model = FixedFrequencyModel(cls.env, cls.f)
        cls.result, cls.info = solve_equilibrium(cls.env, cls.f, config=cls.cfg)

    def test_toy_equilibrium(self):
        self.assertTrue(self.info['benchmark_check_passed'])
        self.assertLess(self.info['delta_U'], self.cfg.tol_u)
        self.assertLess(self.info['delta_L'], self.cfg.tol_l)
        self.assertLessEqual(self.info['max_OD_flow_error_pax_s'], self.cfg.benchmark_flow_feas_tol)
        self.assertLessEqual(self.info['max_section_flow_error_pax_s'], self.cfg.benchmark_flow_feas_tol)
        self.assertEqual(self.info['attempts'], 1)

    def test_recovery_restores_small_feasibility_error(self):
        v = self.result['v'] * (1 + 1e-8)
        chi = self.result['chi'] * (1 + 1e-8)
        raw, diag = postprocess(self.env, self.model, v, chi, config=self.cfg)
        corrected, checked, meta = recover_numerical_flows(
            self.env, self.model, v, chi, raw, diag, config=self.cfg)
        self.assertEqual(meta['recovery_status'], 'accepted')
        self.assertTrue(meta['recovery_applied'])
        np.testing.assert_allclose(self.env.Sigma @ corrected['v'], self.env.d,
                                   rtol=0., atol=1e-14)
        self.assertLessEqual(checked['max_section_flow_error_pax_s'], 1e-14)

    def test_recovery_rejects_large_error(self):
        v = self.result['v'] * 1.1
        chi = self.result['chi']
        raw, diag = postprocess(self.env, self.model, v, chi, config=self.cfg)
        corrected, _, meta = recover_numerical_flows(
            self.env, self.model, v, chi, raw, diag, config=self.cfg)
        self.assertEqual(meta['recovery_status'], 'rejected_raw_infeasible')
        self.assertFalse(meta['recovery_applied'])
        self.assertIs(corrected, raw)

    def test_solver_options_are_independent(self):
        cfg = ConvexSolverConfig()
        key = 'MSK_DPAR_INTPNT_CO_TOL_NEAR_REL'
        cfg.mosek_params[key] = 3.0
        other = ConvexSolverConfig()
        self.assertEqual(other.mosek_params[key], 1.0)
        changed = replace(cfg, mosek_params={**cfg.mosek_params, key: 4.0})
        self.assertEqual(cfg.mosek_params[key], 3.0)
        self.assertEqual(changed.mosek_params[key], 4.0)


if __name__ == '__main__':
    unittest.main()
