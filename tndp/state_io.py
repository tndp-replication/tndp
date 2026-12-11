"""Design-state serialization and assignment exports.

Representative states store the frequency and pre-forward path log shares.
Environment fingerprints detect mismatches before replay; NPZ loading does
not require pickle.
"""
from __future__ import annotations
import csv
import json
import math
from . import main_defaults
from dataclasses import asdict
import numpy as np
from .design import environment_fingerprint

def _np(t):
    return t.detach().cpu().numpy().copy()


def _write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0])
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='', encoding='utf-8') as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    temp.replace(path)


def _save_states(path, env, params, f_states, logp_states, iterations, stop_reason, device, dtype):
    meta = dict(network=env.network, seed=int(env.seed), parameters=asdict(params),
                cost_config=asdict(env.cost), fingerprint=environment_fingerprint(env),
                stop_reason=stop_reason, device=str(device), dtype=str(dtype),
                frequency_unit='veh/s', objective_unit='currency/s',
                stage_definition='evaluated iterations 0, floor(I/2), I; pre-forward inputs')
    temp = path.with_suffix('.npz.tmp')
    with temp.open('wb') as fp:
        np.savez_compressed(fp, stage=np.array(['initial','intermediate','final']),
                            iteration=np.asarray(iterations), f=np.stack(f_states),
                            logp0=np.stack(logp_states), line_ids=env.line_ids,
                            metadata=np.array(json.dumps(meta)))
    temp.replace(path)


def load_states(path, env=None):
    """Read checkpoints without pickle; optional strict environment validation."""
    with np.load(path, allow_pickle=False) as z:
        r = {k: z[k].copy() for k in z.files}
    r['metadata'] = json.loads(str(r['metadata'].item()))
    if env is not None and r['metadata']['fingerprint'] != environment_fingerprint(env):
        raise ValueError('Saved states do not match current environment (network/demand/cost/order).')
    return r


def export_final_assignment(path, env, terminal, iteration):
    r = {k: _np(terminal[k]) for k in ('p','v','c','pi','chi','psi','x')}
    fields = ['network','seed','iteration','level','od_id','section_id','origin','destination',
              'path_id','strategy_id','components','proportion','flow_pax_s','flow_pax_h','group_flow_pax_h','cost_s']
    def rows():
        for i in range(env.n_path):
            w = int(env.path_od[i]); o,d = env.station_ids[env.od_pairs[w]]; v = float(r['v'][i])
            yield dict(network=env.network,seed=env.seed,iteration=iteration,level='upper',od_id=w+1,
                       origin=int(o),destination=int(d),path_id=i+1,components=';'.join(str(int(s)+1) for s in env.paths[i]),
                       proportion=float(r['p'][i]),flow_pax_s=v,flow_pax_h=v*3600,group_flow_pax_h=float(env.q[i])*3600,cost_s=float(r['c'][i]))
        for i in range(env.n_strategy):
            s = int(env.strategy_section[i]); o,d = env.station_ids[env.sections[s]]; chi = float(r['chi'][i])
            yield dict(network=env.network,seed=env.seed,iteration=iteration,level='lower',section_id=s+1,
                       origin=int(o),destination=int(d),strategy_id=i+1,components=';'.join(str(int(env.line_ids[l])) for l in env.strategies[i]),
                       proportion=float(r['pi'][i]),flow_pax_s=chi,flow_pax_h=chi*3600,group_flow_pax_h=float(r['x'][s])*3600,cost_s=float(r['psi'][i]))
    _write_csv(path, rows(), fields)


def resolve_run(env, state=None, *, mu=None, epsilon2=None, max_iterations=None,
                gradient_clip_norm=None, initial_headway_min=None):
    """Resolve design controls from the saved AD run (or the environment)."""
    if state is None:
        params = main_defaults.resolve_parameters(
            env, mu=main_defaults.MU_OVERRIDE, epsilon2=main_defaults.EPSILON2_OVERRIDE,
            max_design_iterations=main_defaults.MAX_DESIGN_ITERATIONS_OVERRIDE,
            gradient_clip_norm=main_defaults.GRADIENT_CLIP_NORM_OVERRIDE)
        settings = asdict(params)
        f = np.asarray(env.f0, dtype=np.float64).copy()
        if main_defaults.INITIAL_HEADWAY_MIN is not None:
            f.fill(1/(60*float(main_defaults.INITIAL_HEADWAY_MIN)))
        source = 'environment/main defaults'
    else:
        meta = state['metadata']
        if (meta['network'] != env.network or int(meta['seed']) != env.seed
                or meta['fingerprint'] != environment_fingerprint(env)
                or not np.array_equal(state['line_ids'], env.line_ids)):
            raise ValueError('Main state does not match the current environment.')
        indices = np.flatnonzero(np.asarray(state['stage']) == 'initial')
        if len(indices) != 1 or int(state['iteration'][indices[0]]) != 0:
            raise ValueError('Expected a unique initial state at design iteration 0.')
        f = np.asarray(state['f'][indices[0]], dtype=np.float64).copy()
        settings = dict(meta['parameters'])
        source = 'saved main_optimization initial state'
    for key, value in [('mu', mu), ('epsilon2', epsilon2),
                       ('max_design_iterations', max_iterations),
                       ('gradient_clip_norm', gradient_clip_norm)]:
        if value is not None:
            settings[key] = value
    params = main_defaults.resolve_parameters(env, **settings)
    if initial_headway_min is not None:
        h = float(initial_headway_min)
        if not math.isfinite(h) or h <= 0:
            raise ValueError('Initial headway must be positive and finite.')
        f.fill(1/(60*h))
    lo, hi = np.asarray(env.f_min), np.asarray(env.f_max)
    if (f.shape != (env.n_line,) or not np.isfinite(f).all()
            or np.any(f < lo-1e-9) or np.any(f > hi+1e-9)):
        raise ValueError('Initial frequency outside bounds or invalid.')
    # Saved float32 boundary values may differ from exact float64 bounds.
    f = np.clip(f, lo, hi)
    return params, f, source
