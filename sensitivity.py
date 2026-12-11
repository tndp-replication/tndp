"""Joint sensitivity analysis of frequency optimization (Appendix B).

Place beside the unified environment.py; run python sensitivity.py.
Demand, cost parameters, f0, frequency bounds and lower-level parameters
are inherited from environment.py. One CSV, one row per completed design
iteration (plus a status row if a run is interrupted before another step).
Each combination runs for its network-specific time budget, even after
first satisfying the convergence criteria.
"""
from __future__ import annotations

import argparse
import csv
import gc
import itertools
import json
import math
from pathlib import Path

import torch
import environment as env_module
from tndp.config import DesignParameters
from tndp.ops import group_log_normalize
from tndp.optimization import run_budgeted_frequency_optimization

# Experiment settings
NETWORK = "all"  # all = SiouxFalls + Singapore; configured = environment.NETWORK
ETA_U_VALUES = (0.001, 0.005, 0.01, 0.05)
T_U_VALUES = (1, 5, 10)
MU_VALUES = (0.005, 0.01, 0.05)
GRADIENT_CLIP_NORM = None  # None disables L2 clipping
WARM_START = True         # False = uniform p at every design iteration
UPPER_GAP_TOL = 1e-3
REQUIRE_DESIGN_STABILITY = True  # keep Algorithm 5's second stopping condition
DESIGN_CHANGE_TOL = None  # None = environment.algorithm.epsilon2 (veh/s)
LOWER_GAP_REFERENCE = 1.0  # seconds, diagnostic only; NOT a stopping condition
TIME_LIMIT_S = {          # seconds per parameter combination
    "toy": 100.0,
    "SiouxFalls": 100.0,
    "Singapore": 600.0,
}
MAX_DESIGN_ITERATIONS = None  # None = no iteration cap; run to time limit
DEVICE = None             # inherit environment settings
DTYPE = None              # inherit environment settings
OUTPUT_DIR = Path(__file__).resolve().parent / "runs" / "sensitivity"
PRINT_EVERY = 10

FIELDS = [
    'network', 'run_id', 'seed', 'eta_U', 'T_U', 'mu', 'eta_L', 'T_L',
    'gradient_clip_norm', 'warm_start', 'total_demand_pax_h', 'upper_gap_tol',
    'design_change_tol', 'require_design_stability', 'lower_gap_reference',
    'time_limit_s', 'max_design_iterations', 'device', 'dtype', 'line_ids',
    'design_iteration', 'elapsed_s', 'iteration_time_s', 'objective',
    'objective_per_hour', 'passenger_cost', 'operating_cost', 'delta_U',
    'delta_L', 'delta_L_avg', 'delta_L_max', 'lower_calls', 'lower_calls_within_reference',
    'design_change', 'max_relative_frequency_change', 'max_log_frequency_change',
    'gradient_norm', 'clipped_gradient_norm', 'clipping_factor', 'clipping_triggered',
    'clipping_ratio', 'min_headway_s', 'max_headway_s', 'frequency_vector_veh_s',
    'next_frequency_vector_veh_s', 'is_converged', 'has_converged',
    'first_convergence_iteration', 'first_convergence_time_s',
    'row_type', 'status', 'is_final', 'message',
]


def run_combination(env, d, eta_u, t_u, mu, run_id, time_limit, max_iterations,
                    clip, warm_start, writer, handle):
    eta_l, t_l = float(env.algorithm.eta_L), int(env.algorithm.T_L)
    tol_f = float(env.algorithm.epsilon2 if DESIGN_CHANGE_TOL is None else DESIGN_CHANGE_TOL)
    if eta_l <= 0 or t_l < 1 or not math.isfinite(tol_f) or tol_f <= 0:
        raise ValueError('Invalid lower-level parameters or design tolerance in environment.py')
    f = d['f0'].clone().detach()
    if not bool(torch.isfinite(f).all() and (f > 0).all() and (f >= d['f_min']).all() and (f <= d['f_max']).all()):
        raise ValueError('Initial frequency must be positive and within the design bounds')
    logp_uniform = group_log_normalize(d['p0'].log(), d['path_od'], d['n_OD'])
    logpi0 = group_log_normalize(d['pi0'].log(), d['strategy_section'], d['n_section'])
    metadata = dict(network=env.network, run_id=run_id, seed=env.seed, eta_U=eta_u,
                    T_U=t_u, mu=mu, eta_L=eta_l, T_L=t_l,
                    gradient_clip_norm=clip if clip is not None else 'disabled',
                    warm_start=int(warm_start), total_demand_pax_h=float(env.demand_hourly.sum()),
                    upper_gap_tol=UPPER_GAP_TOL, design_change_tol=tol_f,
                    require_design_stability=int(REQUIRE_DESIGN_STABILITY),
                    lower_gap_reference=LOWER_GAP_REFERENCE, time_limit_s=time_limit,
                    max_design_iterations=max_iterations, device=str(d['device']),
                    dtype=str(f.dtype).split('.')[-1], line_ids=json.dumps(env.line_ids.tolist()))
    params = DesignParameters(eta_U=eta_u, eta_L=eta_l, T_U=t_u, T_L=t_l,
                              mu=mu, epsilon1=UPPER_GAP_TOL, epsilon2=tol_f,
                              max_design_iterations=(max_iterations if max_iterations is not None
                                                     else env.algorithm.max_design_iterations),
                              gradient_clip_norm=clip)

    def emit_row(row):
        writer.writerow(row)
        handle.flush()

    return run_budgeted_frequency_optimization(
        env, d, params, f, logp_uniform, logpi0,
        run_id=run_id, time_limit=time_limit, max_iterations=max_iterations,
        warm_start=warm_start, require_design_stability=REQUIRE_DESIGN_STABILITY,
        lower_gap_reference=LOWER_GAP_REFERENCE, metadata=metadata,
        emit_row=emit_row, print_every=PRINT_EVERY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--network', choices=('all','configured','toy','SiouxFalls','Singapore'), default=NETWORK)
    parser.add_argument('--device', default=DEVICE)
    parser.add_argument('--dtype', choices=('float32','float64'), default=DTYPE)
    parser.add_argument('--data-dir', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--time-limit', type=float, default=None,
                        help='Override the network-specific time budget for all selected networks.')
    parser.add_argument('--max-iterations', type=int, default=MAX_DESIGN_ITERATIONS)
    args = parser.parse_args()
    if (args.time_limit is not None and (not math.isfinite(args.time_limit) or args.time_limit <= 0)) or (args.max_iterations is not None and args.max_iterations < 1):
        raise ValueError('Invalid time/iteration limit')
    for name, values in [('ETA_U_VALUES', ETA_U_VALUES), ('T_U_VALUES', T_U_VALUES), ('MU_VALUES', MU_VALUES)]:
        if not values or len(set(values)) != len(values) or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError(f'Invalid {name}')
    if any(not isinstance(v, int) for v in T_U_VALUES):
        raise ValueError('T_U_VALUES must contain positive integers')
    clip = GRADIENT_CLIP_NORM
    if clip is not None and (not math.isfinite(clip) or clip <= 0):
        raise ValueError('GRADIENT_CLIP_NORM must be positive or None')
    if not math.isfinite(UPPER_GAP_TOL) or UPPER_GAP_TOL <= 0 or not math.isfinite(LOWER_GAP_REFERENCE) or LOWER_GAP_REFERENCE <= 0:
        raise ValueError('Invalid gap tolerance')
    networks = ('SiouxFalls','Singapore') if args.network == 'all' else (
        env_module.NETWORK if args.network == 'configured' else args.network,)
    candidates = list(itertools.product(ETA_U_VALUES, T_U_VALUES, MU_VALUES))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'sensitivity.csv'
    # Fresh CSV per invocation; use --output-dir for independent repetitions.
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        handle.flush()
        for name in networks:
            env = env_module.construct_env(network=name, data_dir=args.data_dir)
            d = env.to_torch(device=args.device, dtype=args.dtype)
            max_iterations = args.max_iterations
            time_limit = TIME_LIMIT_S[env.network] if args.time_limit is None else args.time_limit
            if not math.isfinite(time_limit) or time_limit <= 0:
                raise ValueError(f'{env.network}: invalid time budget')
            print(f'\n{env.network}: {env.demand_hourly.sum():,.2f} pax/h, {len(candidates)} combinations, '
                  f'{d["device"]}, {d["f0"].dtype}', flush=True)
            for k, (eta_u, t_u, mu) in enumerate(candidates, 1):
                run_combination(env, d, eta_u, t_u, mu, f'{name}_{k:03d}',
                                time_limit, max_iterations, clip, WARM_START, writer, handle)
            del d, env
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print(f'\nCSV saved: {path.resolve()}', flush=True)


if __name__ == '__main__':
    main()
