"""Integration checks for shared experiment configuration and state replay."""
import ast
from dataclasses import asdict
from pathlib import Path
import unittest

import numpy as np
import environment
from tndp.config import resolve_parameters
from tndp.design import environment_fingerprint
from tndp.state_io import resolve_run


class ExperimentInterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = environment.construct_env(network='toy', device='cpu', float_dtype='float64')

    def test_entry_points_do_not_import_one_another(self):
        root = Path(__file__).resolve().parents[1]
        names = {p.stem for p in root.glob('*.py')} - {'environment'}
        for path in [*root.glob('*.py'), *(root/'tndp').glob('*.py')]:
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if isinstance(node, ast.Import):
                    imported = [a.name.split('.')[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    imported = [(node.module or '').split('.')[0]]
                else:
                    continue
                self.assertFalse(names.intersection(imported), str(path))

    def test_saved_initial_state_resolution(self):
        params = resolve_parameters(self.env, T_U=2, T_L=3)
        f = np.full(self.env.n_line, 1/180.)
        state = dict(metadata=dict(network=self.env.network, seed=self.env.seed,
                                   fingerprint=environment_fingerprint(self.env),
                                   parameters=asdict(params)),
                     line_ids=self.env.line_ids.copy(), stage=np.array(['initial']),
                     iteration=np.array([0]), f=f[None, :])
        actual, frequencies, source = resolve_run(self.env, state)
        self.assertEqual(actual, params)
        np.testing.assert_array_equal(frequencies, f)
        self.assertEqual(source, 'saved main_optimization initial state')
        overridden, frequencies, _ = resolve_run(self.env, state, mu=0.01,
                                                 initial_headway_min=9)
        self.assertEqual(overridden.mu, 0.01)
        np.testing.assert_array_equal(frequencies, np.full(self.env.n_line, 1/540.))
        state['metadata']['fingerprint'] = 'invalid'
        with self.assertRaises(ValueError):
            resolve_run(self.env, state)

    def test_default_initial_state_resolution(self):
        params, frequencies, _ = resolve_run(self.env)
        self.assertEqual(params, resolve_parameters(self.env))
        np.testing.assert_array_equal(frequencies, self.env.f0)


if __name__ == '__main__':
    unittest.main()
