"""Regression tests for cumulative-time robustness and common ex-post evaluation."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import unittest
from unittest.mock import patch
import numpy as np
import torch
import environment
import initial_robustness as driver
import algorithm_comparison as comparison
from tndp import optimization as opt, reference_evaluation as ref
from tndp.config import resolve_parameters, EquilibriumEvaluationConfig, ConvexSolverConfig, ImplicitGradientConfig
from tndp.design import environment_fingerprint
from tndp.assignment import initial_logp


class InitialRobustnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env=environment.construct_env(network='toy',device='cpu',float_dtype='float64')
        cls.f0=np.full(cls.env.n_line,1/180.)
        # Deliberately force convergence at the first step; experiment must continue.
        cls.params=resolve_parameters(cls.env,T_U=2,T_L=3,epsilon1=1e10,epsilon2=1e10,max_design_iterations=1)

    def test_cumulative_budget_ignores_convergence_and_iteration_cap(self):
        calls=[]; checkpoints=[]; original=opt.design_step
        def step(d,f,p,params):
            calls.append((f.clone(),p.clone()))
            r=original(d,f,p,params); r['iteration_time_s']=.25; return r
        with patch.object(opt,'design_step',side_effect=step):
            r=opt.run_cumulative_frequency_optimization(self.env,self.params,self.f0,.6,
                  device='cpu',dtype='float64',print_every=0,checkpoint=lambda rows:checkpoints.append(len(rows)))
        self.assertEqual(len(calls),3); self.assertEqual(checkpoints,[3])
        self.assertEqual([x['within_budget'] for x in r['history']],[True,True,False])
        self.assertEqual(r['summary']['optimization_time_s'],.75)
        d=self.env.to_torch(device='cpu',dtype='float64')
        for i in range(2):
            expected=original(d,*calls[i],self.params)
            self.assertTrue(torch.equal(expected['f_next'],calls[i+1][0]))
            self.assertTrue(torch.equal(expected['terminal']['logp'],calls[i+1][1]))
        rows=driver.standardize(self.env,r['history'],'Proposed',3.,.6)
        summary=driver.final_summary(self.env,rows,'Proposed',3.,.6,r['summary'],self.f0)
        self.assertEqual([x['first_convergence'] for x in rows],[True,False,False]); self.assertEqual(summary['final_iteration'],1)
        np.testing.assert_array_equal(driver.row_freq(self.env,summary),calls[1][0].numpy())

    def test_failure_and_interrupt_keep_checkpoints(self):
        for exc,reason in [(RuntimeError('failure'),'algorithm_error'),(KeyboardInterrupt(),'interrupted')]:
            out=[]
            with patch.object(opt,'design_step',side_effect=exc),patch.object(opt,'perf_counter',side_effect=[0.,.2]):
                r=opt.run_cumulative_frequency_optimization(self.env,self.params,self.f0,1.,device='cpu',dtype='float64',print_every=0,checkpoint=lambda rows:out.append(len(rows)))
            self.assertEqual(out,[0]);self.assertEqual(r['summary']['stop_reason'],reason)
            self.assertEqual(r['summary']['optimization_time_s'],.2 if reason=='algorithm_error' else 0.)

    def test_shared_reference_profiles_and_gates(self):
        policy=EquilibriumEvaluationConfig(); attempts=[]
        def rejected(env,f,*,params,solver_config):
            attempts.append((params,solver_config));return None,None,{'error':'rejected','n_solver_attempts':4}
        with patch.object(ref.cs,'require_conic_solver'),patch.object(ref.ig,'solve_equilibrium',side_effect=rejected):
            out=ref.evaluate_frequency(self.env,self.f0,policy)
        self.assertFalse(out['equilibrium_valid']);self.assertEqual(out['equilibrium_n_attempts'],24)
        self.assertEqual([(c.solver,c.power_formulation,c.recovery_max_raw_feas_pax_s) for _,c in attempts],
            [('MOSEK','power_cone',1e-5)] + [('MOSEK','power_cone',1e-4)]*3 + [('CLARABEL','power_cone',1e-4),('CLARABEL','atoms',1e-4)])
        self.assertEqual([c.mosek_params['MSK_DPAR_INTPNT_CO_TOL_NEAR_REL'] for _,c in attempts[:4]],[1.,10.,100.,100.])
        self.assertTrue(all(p.feas_tol==1e-8 and p.upper_gap_tol==5e-5 and p.active_lower_gap_tol==.25 and p.fw_rel_gap_tol==5e-6 for p,_ in attempts))
        self.assertEqual(comparison.eval_signature(policy.solver,policy.tol),ref.eval_signature(policy))

    def test_real_evaluation_and_cached_final_only(self):
        policy=replace(EquilibriumEvaluationConfig(),solver='SLSQP')
        with TemporaryDirectory() as t:
            folder=Path(t)
            meta=dict(network='toy',initial_headway_min=3.,seed=self.env.seed,data_dir='missing',fingerprint=environment_fingerprint(self.env),line_ids=self.env.line_ids.tolist())
            driver.write_json(folder/'metadata.json',meta)
            raw=dict(method='Proposed',**driver.freq_cols(self.env,self.f0))
            driver.write_csv(folder/'summary_raw.csv',[raw])
            previous=ConvexSolverConfig();params=ImplicitGradientConfig()
            self.assertTrue(driver.evaluate_case(folder,self.env,policy=policy))
            saved=(folder/'summary.csv').read_bytes()
            with patch.object(ref,'evaluate_frequency',side_effect=AssertionError('cache should be reused')):
                self.assertTrue(driver.evaluate_case(folder,self.env,policy=policy))
            self.assertEqual(saved,(folder/'summary.csv').read_bytes())
            self.assertTrue(driver.evaluate_case(folder,policy=policy)) # portable data path
            self.assertEqual(ConvexSolverConfig(),previous);self.assertEqual(ImplicitGradientConfig(),params)

    def test_default_settings(self):
        self.assertEqual(driver.INITIAL_HEADWAYS_MIN,(3.,5.,9.))
        self.assertEqual(driver.TIME_BUDGET,{'SiouxFalls':10.,'Singapore':100.,'toy':10.})
        self.assertFalse(driver.RUN_OPTIMIZATION);self.assertTrue(driver.RUN_PLOT)

if __name__=='__main__':
    unittest.main()
