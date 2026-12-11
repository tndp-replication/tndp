"""Standalone ILD: trace parity, strict stopping, output schemas and headless use."""
import csv
import itertools
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
import environment
import nested_ILD as driver
from tndp import assignment as ild
from tndp.config import AssignmentToleranceConfig
from tndp.costs import FrequencyCosts
from tndp.ops import group_log_normalize


class NestedILDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = environment.construct_env(network='toy', device='cpu', float_dtype='float64')
        cls.data = cls.env.to_torch(device='cpu', dtype='float64')
        cls.f = cls.data['f0']
        cls.p0 = ild.initial_logp(cls.data)

    def test_fixed_trace_matches_differentiable_terminal(self):
        d, f = self.data, self.f
        for u, l in [(0, 0), (2, 3), (20, 20)]:
            trace = ild.run_upper_trace(d, f, .01, u, .01, l, self.p0)
            direct = ild.differentiable_assignment(d, f, self.p0, .01, u, .01, l)
            for key in ('p', 'v', 'x', 'c', 'pi', 'psi'):
                self.assertTrue(torch.equal(trace['terminal'][key], direct[key]), key)
            self.assertEqual(trace['p'].shape, (u+1, d['n_path']))
            self.assertTrue(torch.equal(trace['logp_final'], direct['logp']))
            replay = ild.run_lower_trace(d, f, direct['x'], 0, (0,), .01, l, trace['terminal']['logpi0'])
            np.testing.assert_array_equal(replay['pi'][-1], direct['pi'].numpy())
            np.testing.assert_array_equal(replay['psi'][-1], direct['psi'].numpy())
            self.assertEqual(replay['pi'].shape, (l+1, d['n_strategy']))
            self.assertEqual(replay['delta_l'][-1], trace['delta_l'][-1])

    def test_lower_observer_no_change_to_result_or_number_of_calls(self):
        d = self.data
        _, _, x = ild.path_flows(d, self.p0)
        p0 = group_log_normalize(d['pi0'].log(), d['strategy_section'], d['n_section'])
        model = FrequencyCosts(d, self.f)
        seen = []
        a = ild.lower_assignment(d, model, x, p0, .01, 3)
        with patch.object(model, 'strategy_cost', wraps=model.strategy_cost) as calls:
            b = ild.lower_assignment(d, model, x, p0, .01, 3,
                                     observer=lambda pi, psi: seen.append((pi.clone(), psi.clone())))
        self.assertEqual(calls.call_count, 4)
        self.assertEqual(len(seen), 4)
        for aa, bb in zip(a, b):
            self.assertTrue(torch.equal(aa, bb))
        self.assertTrue(torch.equal(seen[-1][0], b[0]))

    def test_tolerance_status_and_counts(self):
        def run(u, l, mu, ml):
            return ild.run_tolerance_assignment(self.data, self.f, .01, .01, self.p0, u, l, mu, ml)
        a = run(1e20, 1e20, 0, 0)
        self.assertEqual(a['status'], 'converged')
        self.assertEqual(a['total_lower_cost_evaluations'], 1)
        b = run(1e-20, 1e-20, 10, 0)
        self.assertEqual(b['status'], 'lower_iteration_limit')
        self.assertEqual(b['T_U_actual'], 0)
        self.assertTrue(torch.equal(b['terminal']['p'], self.p0.exp()))
        c = run(1e-20, 1e20, 0, 5)
        self.assertEqual(c['status'], 'upper_iteration_limit')
        self.assertEqual(c['T_U_actual'], 0)
        self.assertEqual(c['total_lower_updates'], 0)
        self.assertEqual(c['total_lower_cost_evaluations'], c['lower_calls'])

    def test_timeout_and_nonfinite(self):
        clock = itertools.count(0, 1)
        with patch.object(ild, 'perf_counter', side_effect=lambda: next(clock)):
            r = ild.run_tolerance_assignment(self.data, self.f, .01, .01, self.p0, 1e-20, 1e-20, 10, 10, .5)
        self.assertEqual(r['status'], 'time_limit')
        self.assertEqual(r['total_lower_updates'], 0)
        r = ild.run_tolerance_assignment(self.data, torch.zeros_like(self.f), .01, .01, self.p0, 1e-3, 1, 2, 3)
        self.assertEqual(r['status'], 'numerical_error')
        self.assertEqual(r['lower_calls'], 1)

    def test_tolerance_defaults(self):
        cfg = AssignmentToleranceConfig()
        self.assertEqual((cfg.tol_u, cfg.tol_l, cfg.max_t_u, cfg.max_t_l, cfg.time_limit_s),
                         (1e-3, 1., 10000, 10000, None))
        self.assertIs(driver.run_tolerance_assignment, ild.run_tolerance_assignment)
        self.assertIs(driver.run_lower_trace, ild.run_lower_trace)
        self.assertIs(driver.run_upper_trace, ild.run_upper_trace)

    def test_terminal_csv_contract(self):
        cfg = AssignmentToleranceConfig()
        r = ild.run_tolerance_assignment(self.data, self.f, .01, .01, self.p0, cfg.tol_u, cfg.tol_l, 0, 0)
        tag, _, meta = driver.frequency_cases(self.env, [5])[0]
        contract = json.loads((Path(__file__).resolve().parents[1]/'output_contract.json').read_text())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = driver.export_tolerance_results(self.env, self.f, r, .01, .01, cfg.tol_u, cfg.tol_l, 0, 0, 0., 0., root, False, tag, meta)
            driver.atomic_dict_csv(root/'summary_toy.csv', list(summary), [summary])
            for name in ('nested_ILD_toy_h5.csv', 'summary_toy.csv'):
                with (root/name).open(newline='') as fh:
                    rows = list(csv.reader(fh))
                self.assertEqual(rows[0], contract[f'runs/nested_ILD/{name}']['columns'])
                self.assertEqual(len(rows)-1, self.env.n_path+self.env.n_strategy if name.startswith('nested') else 1)


if __name__ == '__main__':
    unittest.main()
