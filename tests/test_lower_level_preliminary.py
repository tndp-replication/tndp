"""Regression coverage for the Appendix B.1 residual-trace driver."""
import csv
import io
import itertools
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import environment
import lower_level_preliminary as driver
from tndp import assignment as ild
from tndp.costs import FrequencyCosts
from tndp.ops import group_log_normalize


class LowerLevelPreliminaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = environment.construct_env(network='toy', device='cpu', float_dtype='float64')
        cls.data = cls.env.to_torch(device='cpu', dtype='float64')

    def test_section_cost_hook_keeps_exact_terminal_aggregation(self):
        d = self.data
        _, _, x = ild.path_flows(d, ild.initial_logp(d))
        p0 = group_log_normalize(d['pi0'].log(), d['strategy_section'], d['n_section'])
        model = FrequencyCosts(d, d['f0'])
        seen = []

        def record(pi, psi):
            u, res = model.section_cost_and_residual(pi, psi)
            seen.append((u, res))
            return u

        ordinary = ild.lower_assignment(d, model, x, p0, .05, 4)
        with patch.object(model, 'strategy_cost', wraps=model.strategy_cost) as cost, \
                patch.object(ild, 'section_weighted_cost', side_effect=AssertionError('extra reduction')):
            actual = ild.lower_assignment(d, model, x, p0, .05, 4,
                                          section_cost_evaluator=record)
        self.assertEqual(cost.call_count, 5)
        self.assertEqual(len(seen), 5)
        self.assertTrue(torch.equal(actual[0], ordinary[0]))
        self.assertTrue(torch.equal(actual[1], ordinary[1]))
        self.assertTrue(torch.equal(actual[2], seen[-1][0]))

    def test_trace_counts_uniform_restart_and_no_terminal_extra_call(self):
        d = self.data
        with patch.object(ild, 'lower_assignment', wraps=ild.lower_assignment) as lower, \
                patch.object(ild, 'ild_update', wraps=ild.ild_update) as updates:
            residual, times, _ = driver.run_nested(d, 540, .05, t_l=4, t_u=3)
        self.assertEqual(residual.shape, (3, 5))
        self.assertEqual(times.shape, (3,))
        self.assertEqual(lower.call_count, 3)
        self.assertEqual(updates.call_count, 3 * 5)
        starts = [args.args[3] for args in lower.call_args_list]
        self.assertTrue(all(torch.equal(starts[0], other) for other in starts[1:]))
        self.assertTrue(np.isfinite(residual).all())
        self.assertFalse(any(x.requires_grad for x in starts))

    def test_timing_boundaries(self):
        clock = itertools.count()
        with patch.object(ild, 'perf_counter', side_effect=lambda: next(clock)):
            _, times, elapsed = driver.run_nested(self.data, 180, .05, t_l=3, t_u=3)
        np.testing.assert_array_equal(times, np.ones(3))
        self.assertEqual(elapsed, 7)

    def test_invalid_settings_and_nonfinite(self):
        for headway, eta, t_l, t_u in [(30,.05,1,1),(901,.05,1,1),(180,0,1,1),(180,.05,0,1),(180,.05,1,0)]:
            with self.assertRaises(ValueError):
                driver.run_nested(self.data, headway, eta, t_l=t_l, t_u=t_u)
        with patch.object(FrequencyCosts, 'strategy_cost', return_value=torch.full_like(self.data['pi0'], float('nan'))):
            with self.assertRaisesRegex(FloatingPointError, 'Non-finite costs/residuals at t=0'):
                driver.run_nested(self.data, 180, .05, t_l=1, t_u=1)

    def test_original_csv_columns_and_statistics(self):
        contract = json.loads((Path(__file__).resolve().parents[1]/'output_contract.json').read_text())
        fields = contract['runs/lower_level_preliminary/lower_level_residuals.csv']['columns']
        self.assertEqual((driver.HEADWAYS, driver.ETA_L_VALUES, driver.T_L, driver.T_U, driver.ETA_U),
                         ((180, 540, 900), (.1, .05, .01), 100, 10, .01))
        residual, times, elapsed = driver.run_nested(self.data, 900, .01, t_l=2, t_u=10)
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        driver.write_rows(writer, self.env, self.data, 900, .01, residual, times, elapsed)
        buffer.seek(0)
        reader = csv.DictReader(buffer)
        self.assertEqual(reader.fieldnames, fields)
        rows = list(reader)
        self.assertEqual(len(rows), 3)
        for tau, row in enumerate(rows):
            self.assertEqual(int(row['tau']), tau)
            self.assertEqual(float(row['delta_L_avg']), residual[:, tau].mean())
            self.assertEqual(float(row['delta_L_min']), residual[:, tau].min())
            self.assertEqual(float(row['delta_L_max']), residual[:, tau].max())
            np.testing.assert_array_equal([float(row[f'delta_L_t{t}']) for t in range(10)], residual[:, tau])


if __name__ == '__main__':
    unittest.main()
