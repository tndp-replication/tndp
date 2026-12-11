"""Algorithm 5 regression checks for warm starts, state replay and output schemas."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import unittest

import numpy as np
import torch
import environment
import main_optimization as driver
from tndp import main_defaults
from tndp.config import resolve_parameters
from tndp.assignment import initial_logp
from tndp.optimization import design_step, run_frequency_optimization
from tndp.gradients import evaluate_gradient
from tndp.state_io import load_states


class MainOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = environment.construct_env(network='toy', device='cpu', float_dtype='float64')
        cls.params = resolve_parameters(cls.env, T_U=2, T_L=3, max_design_iterations=4,
                                        epsilon1=1e-14, epsilon2=1e-14)

    def test_warm_start_and_last_evaluated_design(self):
        data = self.env.to_torch(device='cpu', dtype='float64')
        f, logp = data['f0'].clone(), initial_logp(data)
        expected = []
        for i in range(4):
            expected.append((f.clone(), logp.clone()))
            step = design_step(data, f, logp, self.params)
            f, logp = step['f_next'], step['terminal']['logp']
        result = run_frequency_optimization(self.env, self.params, device='cpu', dtype='float64', print_every=0)
        self.assertEqual(result['summary']['stop_reason'], 'max_design_iterations')
        self.assertEqual(result['stages']['iteration'], [0, 1, 3])
        for k, i in enumerate([0, 1, 3]):
            np.testing.assert_array_equal(result['stages']['f'][k], expected[i][0].numpy())
            np.testing.assert_array_equal(result['stages']['logp0'][k], expected[i][1].numpy())
        self.assertTrue(torch.equal(result['f'], expected[-1][0]))
        self.assertTrue(torch.equal(result['terminal']['logp'], logp))

    def test_early_convergence_and_single_stage(self):
        p = replace(self.params, epsilon1=1e10, epsilon2=1e10)
        result = run_frequency_optimization(self.env, p, device='cpu', dtype='float64', print_every=0)
        self.assertEqual(result['summary']['stop_reason'], 'converged')
        self.assertEqual(result['stages']['iteration'], [0, 0, 0])
        np.testing.assert_array_equal(result['stages']['f'][0], result['stages']['f'][2])

    def test_checkpoint_and_gradient(self):
        d = self.env.to_torch(device='cpu', dtype='float64')
        f = d['f0']; p = initial_logp(d)
        a = evaluate_gradient(d, f, p, self.params)
        b = evaluate_gradient(d, f, p, replace(self.params, checkpoint_lower=True))
        torch.testing.assert_close(a['gradient'], b['gradient'], rtol=1e-13, atol=1e-13)
        for k in a['terminal']:
            self.assertTrue(torch.equal(a['terminal'][k], b['terminal'][k]))
        self.assertFalse(a['gradient'].requires_grad)

    def test_state_and_csv_exports(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            r = driver.optimize(self.env, self.params, output_dir=root, device='cpu', dtype='float64', print_every=0)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['assignment_toy.csv','optimization_toy.csv','states_toy.npz','summary_toy.csv'])
            state = load_states(root/'states_toy.npz', self.env)
            self.assertEqual(list(state), ['stage','iteration','f','logp0','line_ids','metadata'])
            for k in ['f','logp0','iteration','stage']:
                np.testing.assert_array_equal(state[k], r['stages'][k])
            contract = json.loads((Path(__file__).resolve().parents[1]/'output_contract.json').read_text())
            for name in ['assignment','optimization','summary']:
                with (root/f'{name}_toy.csv').open(newline='') as fp:
                    fields = next(csv.reader(fp))
                expected = contract[f'runs/main_optimization/{name}_SiouxFalls.csv']['columns']
                if name == 'optimization':
                    expected = [x for x in expected if not x.startswith('f_')] + [f'f_{int(l)}_veh_h' for l in self.env.line_ids]
                self.assertEqual(fields, expected)

    def test_checkpoint_default_and_invalid_headways(self):
        old = main_defaults.CHECKPOINT_LOWER
        try:
            main_defaults.CHECKPOINT_LOWER = True
            self.assertTrue(driver.resolve_parameters(self.env).checkpoint_lower)
            self.assertTrue(driver.resolve_parameters(self.env, checkpoint_lower=None).checkpoint_lower)
            self.assertFalse(driver.resolve_parameters(self.env, checkpoint_lower=False).checkpoint_lower)
            self.assertFalse(resolve_parameters(self.env).checkpoint_lower)
        finally:
            main_defaults.CHECKPOINT_LOWER = old
        for h in [0, float('nan'), 1000]:
            with self.assertRaises(ValueError):
                run_frequency_optimization(self.env, self.params, initial_headway_min=h)


if __name__ == '__main__':
    unittest.main()
