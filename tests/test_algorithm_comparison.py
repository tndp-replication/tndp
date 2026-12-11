"""Regression tests for comparison scheduling and durable evaluation cache."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import itertools
import json
import unittest
import numpy as np
import torch
import environment
import algorithm_comparison as driver
from tndp import comparison as core, comparison_io as cio
from tndp.config import resolve_parameters, ConvexSolverConfig, ImplicitGradientConfig


class AlgorithmComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env=environment.construct_env(network='toy', device='cpu', float_dtype='float64')
        cls.f=np.full(cls.env.n_line,1/180.)
        cls.params=resolve_parameters(cls.env,T_U=2,T_L=3,epsilon1=1e10,epsilon2=1e10)

    def run_methods(self, pp, meta, *, continue_after=True):
        counter=itertools.count()
        with patch.object(core,'perf_counter',side_effect=lambda:float(next(counter))):
            return driver.optimize_methods(self.env,self.params,self.f,2.5,pp,meta,
                device='cpu',dtype='float64',solver='SLSQP',tol=1e-8,
                search_seed=42,continue_after=continue_after,print_every=0)

    def test_real_toy_budget_and_shared_configuration(self):
        previous=ConvexSolverConfig(); gp=ImplicitGradientConfig()
        with TemporaryDirectory() as folder:
            pp=cio.paths(Path(folder),'toy'); meta={'budget_s':2.5}
            runs=self.run_methods(pp,meta)
            rows=cio.read_csv(pp['raw']); candidates=cio.read_csv(pp['candidates_raw'])
            for method in cio.METHODS:
                r=[x for x in rows if x['method']==method]
                self.assertEqual(r[0]['record_type'],'initial')
                self.assertEqual(float(r[0]['cumulative_time_s']),0.)
                self.assertTrue(cio.truth(r[0]['design_available']))
                self.assertFalse(cio.truth(r[0]['internal_valid']))
                self.assertEqual([cio.truth(x['within_budget']) for x in r],[True,True,False])
                self.assertEqual(runs[method]['stop_reason'],'time_limit')
                self.assertEqual(runs[method]['optimization_time_s'],3.)
            self.assertEqual([cio.truth(x['within_budget']) for x in candidates],[True,False])
            self.assertFalse(cio.truth(candidates[-1]['candidate_valid']))
            self.assertTrue(cio.truth([x for x in rows if x['method']=='Proposed'][1]['first_convergence']))
            self.assertEqual(ConvexSolverConfig(),previous)
            self.assertEqual(ImplicitGradientConfig(),gp)
            self.assertEqual(json.loads(pp['meta'].read_text())['runs'],runs)

    def test_stop_on_convergence_and_failed_id_keeps_design(self):
        fake={'summary':{'equilibrium_valid':True,'valid':False,'objective_per_hour':42.,'error':'invalid face'},
              'gradient':np.full(self.env.n_line,np.nan)}
        with TemporaryDirectory() as folder,patch.object(core.ig,'evaluate_implicit_gradient',return_value=fake) as ig:
            pp=cio.paths(Path(folder),'toy'); runs=self.run_methods(pp,{'budget_s':2.5},continue_after=False)
            self.assertEqual(runs['Proposed']['stop_reason'],'converged')
            self.assertEqual(runs['Implicit']['stop_reason'],'implicit_gradient_failed')
            r=[x for x in cio.read_csv(pp['raw']) if x['method']=='Implicit'][-1]
            self.assertTrue(cio.truth(r['design_available'])); self.assertTrue(cio.truth(r['internal_valid']))
            self.assertFalse(cio.truth(r['gradient_valid'])); self.assertEqual(r['error'],'invalid face')
            kw=ig.call_args.kwargs
            self.assertFalse(kw['strict_validation']); self.assertFalse(kw['check_support'])
            self.assertEqual(kw['params'].mixed_null_rel_tol,1e-3)
            self.assertEqual(kw['solver_config'].slsqp_options['ftol'],1e-8)

    def test_interruption_preserves_initial_journal(self):
        with TemporaryDirectory() as folder,patch.object(core,'design_step',side_effect=KeyboardInterrupt):
            pp=cio.paths(Path(folder),'toy'); runs=self.run_methods(pp,{'budget_s':2.5})
            self.assertEqual(list(runs),['Proposed']); self.assertEqual(runs['Proposed']['stop_reason'],'interrupted')
            self.assertEqual(len(cio.read_csv(pp['raw'])),1)
            self.assertEqual(cio.read_csv(pp['candidates_raw']),[])

    def test_cache_deduplication_retry_and_budget_filter(self):
        with TemporaryDirectory() as folder:
            pp=cio.paths(Path(folder),'toy'); meta={'budget_s':2.,'runs':{'Proposed':dict(error='',first_convergence_time_s=None,n_recorded_iterations=2,optimization_time_s=3.,stop_reason='time_limit')}}
            f1=np.full(self.env.n_line,1/300.); f2=np.full(self.env.n_line,1/540.)
            base=[cio.common_row(self.env,m,-1,2.,0.,0.,self.f,kind='initial',valid=False) for m in cio.METHODS]
            base+=[cio.common_row(self.env,'Proposed',0,2.,1.,1.,f1),cio.common_row(self.env,'Proposed',1,2.,3.,2.,f2)]
            cand=[cio.common_row(self.env,'Surrogate',0,2.,1.,1.,f1,kind='candidate',valid=False,available=False),
                  cio.common_row(self.env,'Surrogate',1,2.,1.5,.5,f2,kind='candidate',valid=False,available=False)]
            fields=cio.BASE_FIELDS+cio.freq_fields(self.env)
            cio.write_csv(pp['raw'],base,fields); cio.write_csv(pp['candidates_raw'],cand,fields)
            calls=[]; fail=True
            def evaluator(env,f,solver,tol):
                calls.append(f.copy()); ok=not (fail and np.array_equal(f,f2))
                return dict(equilibrium_valid=ok,equilibrium_objective_per_hour=float(f.sum())*1e6,equilibrium_error='' if ok else 'retry')
            sig=lambda *_: {'test':1}
            def run(all_candidates=True):
                return cio.offline_evaluate(self.env,pp,meta,'SLSQP',1e-8,all_candidates,0,evaluate_frequency=evaluator,eval_signature=sig)
            self.assertFalse(run()); self.assertEqual(len(calls),3)
            fail=False; calls.clear(); self.assertTrue(run()); self.assertEqual(len(calls),1)
            np.testing.assert_array_equal(calls[0],f2)
            self.assertEqual(meta['evaluation']['cached'],2); self.assertEqual(meta['evaluation']['new'],1)
            rows=cio.read_csv(pp['history']); self.assertFalse(cio.truth(rows[-1]['equilibrium_valid']))
            self.assertIn('outside budget',rows[-1]['equilibrium_error'])
            summary=cio.read_csv(pp['summary']); r=next(r for r in summary if r['method']=='Proposed')
            self.assertEqual(list(r)[3:8],['stop_reason','error','first_convergence_time_s','optimization_time_s','n_recorded_iterations'])
            self.assertEqual(float(r['final_design_time_s']),1.)
            self.assertEqual(float(r['final_equilibrium_objective_per_hour']),float(f1.sum())*1e6)
            calls.clear(); self.assertTrue(run(False)); self.assertFalse(calls)
            self.assertTrue(all(not cio.truth(r['equilibrium_valid']) for r in cio.read_csv(pp['candidates'])))

    def test_offline_interruption_is_resumable(self):
        with TemporaryDirectory() as folder:
            pp=cio.paths(Path(folder),'toy'); meta={'budget_s':2.,'runs':{}}
            fields=cio.BASE_FIELDS+cio.freq_fields(self.env)
            rows=[cio.common_row(self.env,'Proposed',0,2.,1.,1.,self.f),
                  cio.common_row(self.env,'Proposed',1,2.,2.,1.,np.full(self.env.n_line,1/300.))]
            cio.write_csv(pp['raw'],rows,fields); cio.write_csv(pp['candidates_raw'],[],fields)
            calls=[]
            def solve(env,f,solver,tol):
                calls.append(f.copy())
                if len(calls)==2: raise KeyboardInterrupt
                return {'equilibrium_valid':True,'equilibrium_objective_per_hour':1.}
            def run():return cio.offline_evaluate(self.env,pp,meta,'SLSQP',1e-8,True,0,evaluate_frequency=solve,eval_signature=lambda *_:{'test':1})
            self.assertFalse(run());self.assertTrue(meta['evaluation']['interrupted']);self.assertEqual(meta['evaluation']['missing'],1)
            self.assertTrue(run());self.assertEqual(len(calls),3);self.assertEqual(meta['evaluation']['cached'],1)

if __name__=='__main__':unittest.main()
