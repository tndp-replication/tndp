"""Implicit-gradient CPU checks; no MOSEK license or saved numerical results needed."""
from dataclasses import replace, asdict
import unittest
from unittest.mock import patch
import numpy as np
import environment
from tndp import implicit_gradient as ig
from tndp.config import ImplicitGradientConfig, ConvexSolverConfig


class ImplicitGradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = environment.construct_env(network='toy', device='cpu', float_dtype='float64')
        cls.f = np.full(cls.env.n_line, 1/180.)
        cls.config = ig.reference_solver_config('SLSQP')

    def test_reference_profile(self):
        cfg = ig.reference_solver_config()
        self.assertTrue(cfg.mosek_accept_unknown)
        self.assertEqual(cfg.recovery_max_raw_feas_pax_s, 1e-5)
        self.assertEqual(cfg.recovery_max_projection_rel_l1, 1e-4)
        self.assertEqual(cfg.recovery_max_wardrop_l1_pax_s, 1e-5)
        self.assertEqual(cfg.recovery_max_wardrop_rounds, 10)
        self.assertEqual(cfg.recovery_max_fw_rel_gap, 5e-6)
        self.assertEqual(cfg.recovery_max_rel_potential_change, 1e-5)
        self.assertEqual(ConvexSolverConfig().recovery_max_raw_feas_pax_s, 1e-6)

    def test_real_toy_gradient(self):
        result = ig.evaluate_implicit_gradient(self.env, self.f, solver_config=self.config)
        self.assertTrue(result['summary']['equilibrium_valid'])
        self.assertTrue(result['summary']['valid'])
        np.testing.assert_allclose(result['gradient'], result['direct']-result['correction'], rtol=0, atol=0)
        self.assertTrue(np.isfinite(result['gradient']).all())
        self.assertTrue(result['summary']['strict_checks_passed'])

    def test_four_mosek_attempts(self):
        cfg = ig.reference_solver_config()
        snapshot = asdict(cfg)
        actual = []
        valid_info = dict(solver_status='optimal', benchmark_check_passed=True,
                          max_OD_flow_error_pax_s=0., max_section_flow_error_pax_s=0.,
                          raw_max_OD_flow_error_pax_s=0., raw_max_section_flow_error_pax_s=0.,
                          delta_U_minimum=0., delta_L_active=0., fw_gap_relative=0., objective_per_s=1.)
        def solve(env, model, *, config):
            actual.append((config.power_formulation, config.mosek_params['MSK_IPAR_INTPNT_SOLVE_FORM']))
            if len(actual)<4:
                raise RuntimeError('simulated backend failure')
            return {'v':None}, valid_info
        with patch.object(ig.cs,'solve_convex',side_effect=solve):
            _, flows, info = ig.solve_equilibrium(self.env,self.f,solver_config=cfg)
        self.assertEqual(tuple(actual), ImplicitGradientConfig().mosek_attempts)
        self.assertEqual(info['selected_attempt'],4)
        self.assertTrue(info['equilibrium_valid'])
        self.assertEqual(asdict(cfg),snapshot)
        self.assertIsNotNone(flows)

    def test_strict_and_approximate_selection(self):
        g = np.arange(self.env.n_line,dtype=float)+1
        face = dict(valid=False, gradient=g, gradient_full_rhs=g, direct=g,
                    correction=np.zeros_like(g), diagnostics={'face_error':'mock rejected face'})
        with patch.object(ig,'solve_equilibrium',return_value=(None,{}, {'equilibrium_valid':True})), \
             patch.object(ig,'implicit_from_equilibrium',return_value=face):
            strict=ig.evaluate_implicit_gradient(self.env,self.f,check_support=False,strict_validation=True)
            approx=ig.evaluate_implicit_gradient(self.env,self.f,check_support=False,strict_validation=False)
        self.assertFalse(strict['summary']['valid'])
        self.assertTrue(np.isnan(strict['gradient']).all())
        self.assertEqual(strict['summary']['n_active_face_attempts'],3)
        self.assertTrue(approx['summary']['approximate_gradient_used'])
        self.assertFalse(approx['summary']['strict_checks_passed'])
        np.testing.assert_array_equal(approx['gradient'],g)

    def test_optimization_tolerance_is_local(self):
        verification = ImplicitGradientConfig()
        optimization = replace(verification, mixed_null_rel_tol=1e-3)
        self.assertEqual(optimization.mixed_null_rel_tol, 1e-3)
        self.assertEqual(verification.mixed_null_rel_tol, 1e-5)


if __name__=='__main__':
    unittest.main()
