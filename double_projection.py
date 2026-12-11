"""Expanded-path double-projection assignment, adapted from Tian et al. (2021).

Algorithm 1 and Appendix B: all-or-nothing initialization, shortest-path
column generation, Euclidean OD-simplex prediction/correction projections.
The physical path and strategy sets, nominal-frequency loading, congestion
costs and objective are those of the shared environment.py. Neither ILD nor
convex optimization is used by this assignment algorithm.

DP variables: pax/h; costs: minutes (alpha is in pax/h per minute).
Public input frequencies: veh/s; returned flows: pax/s; costs: seconds.
Run standalone: python double_projection.py --network toy --headway 3 9 15
Or import DoubleProjectionProblem and DPParameters for surrogate optimization.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from tndp.config import DPParameters
from tndp.dp_io import atomic_csv, export_assignment
from tndp.environment_io import load_environment_module as load_environment, build_sparse_environment as make_env
from tndp.double_projection import DoubleProjectionProblem

# Numerical defaults are maintained in the shared configuration.
_DP_DEFAULTS = DPParameters()

# Experiment settings
NETWORK = 'toy'  # toy / SiouxFalls / Singapore / all / configured
SEED = None
DATA_DIR = None  # inherit environment.DATA_DIR
HEADWAY_MINUTES = (3, 9, 15)  # None: use environment.f0
OUTPUT_DIR = Path(__file__).resolve().parent / 'runs' / 'double_projection'
ALPHA = _DP_DEFAULTS.alpha  # Tian et al. (2021), applied in pax/h and minutes
DELTA = _DP_DEFAULTS.delta
XI = _DP_DEFAULTS.xi
SIGMA_MIN = _DP_DEFAULTS.sigma_min  # example in Tian et al.; 12 seconds
E_TOL = _DP_DEFAULTS.e_tol  # reproduction choice: paper does not specify e tolerance
INNER_ITERATIONS = _DP_DEFAULTS.inner_iterations  # max DP updates between global column searches
MAX_ITERATIONS = _DP_DEFAULTS.max_iterations  # total DP updates per frequency evaluation
MAX_COLUMN_ROUNDS = _DP_DEFAULTS.max_column_rounds
TIME_LIMIT_S = _DP_DEFAULTS.time_limit_s
# Optional additional checks, disabled by default to retain Tian's e criterion.
# Optional upper and lower gap tolerances for assignment-efficiency tests: 1e-3 and 1.0.
TOL_U = _DP_DEFAULTS.tol_u
TOL_L = _DP_DEFAULTS.tol_l
EXPORT_TRACE = False
PRINT_EVERY = 20  # column rounds; 0 disables progress messages
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--network',default=NETWORK)
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--data-dir',type=Path,default=DATA_DIR)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT_DIR)
    parser.add_argument('--headway',type=float,nargs='+',default=HEADWAY_MINUTES)
    parser.add_argument('--alpha',type=float,default=ALPHA)
    parser.add_argument('--delta',type=float,default=DELTA)
    parser.add_argument('--xi',type=float,default=XI)
    parser.add_argument('--sigma-min',type=float,default=SIGMA_MIN)
    parser.add_argument('--e-tol',type=float,default=E_TOL)
    parser.add_argument('--tol-u',type=float,default=TOL_U)
    parser.add_argument('--tol-l',type=float,default=TOL_L)
    parser.add_argument('--inner-iterations',type=int,default=INNER_ITERATIONS)
    parser.add_argument('--max-iterations',type=int,default=MAX_ITERATIONS)
    parser.add_argument('--time-limit',type=float,default=TIME_LIMIT_S)
    parser.add_argument('--trace',action='store_true',default=EXPORT_TRACE)
    args=parser.parse_args()
    module=load_environment()
    names={n.lower():n for n in ('toy','SiouxFalls','Singapore')}
    networks=list(names.values()) if args.network.lower()=='all' else [module.NETWORK if args.network.lower()=='configured' else names[args.network.lower()]]
    params=DPParameters(alpha=args.alpha,delta=args.delta,xi=args.xi,sigma_min=args.sigma_min,e_tol=args.e_tol,tol_u=args.tol_u,tol_l=args.tol_l,
                        inner_iterations=args.inner_iterations,max_iterations=args.max_iterations,time_limit_s=args.time_limit,print_every=PRINT_EVERY)
    for network in networks:
        start=perf_counter()
        env=make_env(module,network,args.seed,args.data_dir)
        problem=DoubleProjectionProblem(env)
        env_time=perf_counter()-start
        summaries=[]
        for headway in ([None] if args.headway is None else args.headway):
            if headway is not None and (not np.isfinite(headway) or headway<=0):
                raise ValueError('Headway must be positive.')
            f=np.asarray(env.f0,dtype=float) if headway is None else np.full(env.n_line,1/(60*headway))
            tag='configured' if headway is None else f'h{headway:g}'
            result=problem.solve(f,params,store_history=args.trace)
            info=result['info']
            summary=dict(network=network,seed=env.seed,headway_min=headway,frequency_veh_s=';'.join(map(str,f)),
                         n_OD=env.n_OD,n_path=env.n_path,n_strategy=env.n_strategy,n_section=env.n_section,
                         n_line=env.n_line,n_segment=env.n_segment,total_demand_pax_h=float(np.sum(env.d)*3600),
                         cost_config=json.dumps(asdict(env.cost)),network_config=json.dumps(asdict(env.config)),
                         environment_time_s=env_time,**info)
            summaries.append(summary)
            export_assignment(env,result,args.output_dir/f'double_projection_{network}_{tag}.csv',headway)
            if args.trace: atomic_csv(args.output_dir/f'trace_{network}_{tag}.csv',result['history'])
            atomic_csv(args.output_dir/f'summary_{network}.csv',summaries)
            print(f'{network} {tag}: {info["stop_reason"]}, {info["assignment_wall_s"]:.3f} s, '
                  f'DP={info["dp_iterations"]}, columns={info["n_expanded_paths"]}, e={info["e"]:.6g}, '
                  f'du={info["delta_U"]:.6g}, dl={info["delta_L"]:.6g}',flush=True)


if __name__=='__main__':
    main()
