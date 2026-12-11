"""Appendix B.2 regression checks: arithmetic profile, budget and output."""
import csv
import io
import itertools
import json
import contextlib
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import environment
import sensitivity as driver
from tndp import optimization as opt, assignment as ild
from tndp.config import DesignParameters
from tndp.costs import FrequencyCosts
from tndp.ops import group_log_normalize


class SensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = environment.construct_env(network='toy', device='cpu', float_dtype='float64')
        cls.d = cls.env.to_torch(device='cpu', dtype='float64')
        cls.p = DesignParameters(.005,.05,2,3,.05,1e-3,1e-5,3,.1)

    def initial(self):
        d=self.d
        return (d['f0'].clone(), ild.initial_logp(d),
                group_log_normalize(d['pi0'].log(),d['strategy_section'],d['n_section']))

    def rows(self, budget=1000, limit=3, warm=True, error=None):
        buf=io.StringIO(); writer=csv.DictWriter(buf,fieldnames=driver.FIELDS);writer.writeheader()
        clock=itertools.count()
        with contextlib.redirect_stdout(io.StringIO()), \
             patch.object(opt,'perf_counter',side_effect=lambda:next(clock)), \
             patch.object(driver,'UPPER_GAP_TOL',1e10), \
             patch.object(driver,'DESIGN_CHANGE_TOL',1e10), \
             patch.object(opt,'sensitivity_design_step',wraps=opt.sensitivity_design_step,side_effect=error) as step:
            driver.run_combination(self.env,self.d,.005,1,.05,'toy_001',budget,limit,.1,warm,writer,buf)
        buf.seek(0)
        return list(csv.DictReader(buf)),step.call_args_list

    def test_shared_forward_and_original_path_reduction(self):
        f,lp,lpi=self.initial(); f.requires_grad_(True)
        with patch.object(ild,'lower_assignment',wraps=ild.lower_assignment) as lower:
            r=opt.forward(self.d,f,lp,self.p,logpi0=lpi,path_objective=True)
        self.assertEqual(lower.call_count,self.p.T_U+1)
        self.assertTrue(all(torch.equal(call.args[3],lpi) for call in lower.call_args_list))
        self.assertTrue(torch.equal(r['passenger_cost_per_s'],self.d['cost'].theta*(r['v']*r['c']).sum()))
        self.assertEqual(len(r['lower_residuals']),self.p.T_U+1)
        self.assertTrue(all(not x.requires_grad for x in r['lower_residuals']))

    def test_gradient_norm_and_mirror_clipping(self):
        f,lp,lpi=self.initial(); leaf=f.detach().requires_grad_(True)
        objective,*_=opt.sensitivity_forward(self.d,leaf,lp,lpi,self.p)
        g,=torch.autograd.grad(objective,leaf)
        norm=torch.linalg.vector_norm(g.double()).item(); scale=min(1.,self.p.gradient_clip_norm/norm) if norm>0 else 1.
        expected=(f.log()-self.p.mu*(g*scale)).clamp(self.d['f_min'].log(),self.d['f_max'].log()).exp().clamp(self.d['f_min'],self.d['f_max'])
        next_f,logp,m=opt.sensitivity_design_step(self.d,f,lp,lpi,self.p)
        self.assertTrue(torch.equal(next_f,expected))
        self.assertEqual(m['gradient_norm'],norm);self.assertEqual(m['clipping_factor'],scale)
        self.assertFalse(logp.requires_grad)
        self.assertEqual(m['lower_calls'],self.p.T_U+1)

    def test_continue_after_convergence_and_warm_start(self):
        rows,calls=self.rows(warm=True)
        self.assertEqual([r['status'] for r in rows],['running','running','max_iterations'])
        self.assertEqual([r['first_convergence_iteration'] for r in rows],['0']*3)
        self.assertEqual([r['first_convergence_time_s'] for r in rows],['3']*3)
        for i in (1,2):
            self.assertEqual(rows[i]['frequency_vector_veh_s'],rows[i-1]['next_frequency_vector_veh_s'])
        self.assertFalse(torch.equal(calls[0].args[2],calls[1].args[2]))
        _,calls=self.rows(warm=False)
        self.assertTrue(torch.equal(calls[0].args[2],calls[1].args[2]))

    def test_timeout_and_error_status_rows(self):
        rows,calls=self.rows(budget=1)
        self.assertEqual(len(calls),0);self.assertEqual(rows[0]['row_type'],'status')
        self.assertEqual(rows[0]['status'],'timeout');self.assertEqual(rows[0]['is_final'],'1')
        rows,calls=self.rows(budget=3)
        self.assertEqual(rows[0]['row_type'],'iteration');self.assertEqual(rows[0]['status'],'timeout')
        for error,status in [(FloatingPointError('bad cost'),'numerical_error'),(torch.cuda.OutOfMemoryError('oom'),'oom')]:
            rows,calls=self.rows(error=error)
            self.assertEqual(rows[0]['row_type'],'status');self.assertEqual(rows[0]['status'],status)
            self.assertEqual(rows[0]['objective'],'');self.assertEqual(rows[0]['message'],str(error))

    def test_output_contract_and_parameter_grid(self):
        contract=json.loads((Path(__file__).resolve().parents[1]/'output_contract.json').read_text())
        self.assertEqual(driver.FIELDS,contract['runs/sensitivity/sensitivity.csv']['columns'])
        self.assertEqual(len(driver.FIELDS),53)
        self.assertEqual((driver.ETA_U_VALUES,driver.T_U_VALUES,driver.MU_VALUES),((.001,.005,.01,.05),(1,5,10),(.005,.01,.05)))
        self.assertEqual(driver.TIME_LIMIT_S,{'toy':100.,'SiouxFalls':100.,'Singapore':600.})
        self.assertIsNone(driver.MAX_DESIGN_ITERATIONS)

if __name__=='__main__':
    unittest.main()
