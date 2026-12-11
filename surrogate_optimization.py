"""RBF surrogate frequency optimization adapted from Tian et al. (2021), Alg. 2.

Uses double_projection.py (Alg. 1 and Appendix B) for every objective
sample. No convex equilibrium solver, ILD, AD or implicit gradient is used
in the search. Shared costs, loading rules and feasible paths are supplied
by environment.py.

The paper specifies LHS, a cubic RBF with linear tail, and perturbations
near the surrogate minimum, but not all candidate-search settings. The
normalized search, multistart bounded minimization, perturbation pool and
value/distance scoring below are explicit reproduction choices.

Public API: SurrogateParameters, SurrogateOptimizer.step(), optimize().
Frequencies in veh/s internally; f_<line>_veh_h columns in CSV. Only actual
DP evaluations (not RBF predictions) can update the incumbent. Time budget
includes candidate generation, fitting and DP; excludes shared network
construction, printing, file I/O and offline equilibrium evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from tndp.config import DPParameters, SurrogateParameters
from tndp.surrogate_optimization import (
    SurrogateOptimizer, run_search,
)
from tndp.environment_io import load_environment_module as load_environment, build_sparse_environment as make_env
from tndp.dp_io import export_assignment

ROOT = Path(__file__).resolve().parent
_SEARCH_DEFAULTS = SurrogateParameters()
_DP_DEFAULTS = DPParameters()
# Experiment settings
NETWORK = 'SiouxFalls'  # toy / SiouxFalls / Singapore / all / configured
SEED = None             # shared demand seed
SEARCH_SEED = _SEARCH_DEFAULTS.search_seed        # independent stochastic surrogate-search seed
DATA_DIR = None
OUTPUT_DIR = ROOT / 'runs' / 'surrogate_optimization'
MAIN_STATE_DIR = ROOT / 'runs' / 'main_optimization'
USE_MAIN_STATE = True   # if available, inherit actual initial design and seed
INITIAL_HEADWAY_MIN = None
TIME_BUDGET = {'toy': 10., 'SiouxFalls': 100., 'Singapore': 600.}
MAX_EVALUATIONS = None  # optional cap, not a convergence criterion
N_INITIAL = _SEARCH_DEFAULTS.n_initial        # None: number of free frequencies + 1, including f0
N_CANDIDATES = _SEARCH_DEFAULTS.n_candidates
N_LOCAL_STARTS = _SEARCH_DEFAULTS.n_local_starts
RBF_LOCAL_MAXITER = _SEARCH_DEFAULTS.local_maxiter
PERTURB_SCALES = _SEARCH_DEFAULTS.perturb_scales  # normalized frequency domain
VALUE_WEIGHTS = _SEARCH_DEFAULTS.value_weights
MIN_SAMPLE_DISTANCE = _SEARCH_DEFAULTS.min_sample_distance
# DP defaults match double_projection.py / Tian reproduction.
DP_ALPHA = _DP_DEFAULTS.alpha
DP_DELTA = _DP_DEFAULTS.delta
DP_XI = _DP_DEFAULTS.xi
DP_SIGMA_MIN = _DP_DEFAULTS.sigma_min
DP_E_TOL = _DP_DEFAULTS.e_tol
DP_TOL_U = _DP_DEFAULTS.tol_u
DP_TOL_L = _DP_DEFAULTS.tol_l
DP_MAX_ITERATIONS = _DP_DEFAULTS.max_iterations
PRINT_EVERY = 1
SAVE_EVERY = 10
EXPORT_FINAL_ASSIGNMENT = True
def default_dp_parameters():
    return DPParameters(alpha=DP_ALPHA, delta=DP_DELTA, xi=DP_XI,
                        sigma_min=DP_SIGMA_MIN, e_tol=DP_E_TOL,
                        tol_u=DP_TOL_U, tol_l=DP_TOL_L,
                        max_iterations=DP_MAX_ITERATIONS, print_every=0)


def write_csv(path,rows,fields=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row)) if fields is None else fields
    if not fields: fields=['iteration']
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


def optimize(env, f0=None, params=None, dp_params=None, *, time_limit_s=None,
             max_evaluations=MAX_EVALUATIONS, output_dir=OUTPUT_DIR,
             print_every=PRINT_EVERY, save_every=SAVE_EVERY,
             save_outputs=True, export_final_assignment=EXPORT_FINAL_ASSIGNMENT,
             initial_source='explicit/environment'):
    """Run until time or evaluation budget; no f-change stopping rule.

    Pass an explicit time_limit_s from algorithm_comparison.py. For finer
    control, use SurrogateOptimizer.step() directly. Both histories retain
    all attempts; use within_budget and incumbent_valid for the comparison.
    """
    if time_limit_s is None: time_limit_s=TIME_BUDGET[env.network]
    if not np.isfinite(time_limit_s) or time_limit_s<=0:
        raise ValueError('Time limit must be positive and finite.')
    if max_evaluations is not None and max_evaluations<1:
        raise ValueError('max_evaluations must be positive or None.')
    if print_every<0 or save_every<1: raise ValueError('Invalid output interval.')
    run=SurrogateOptimizer(env,f0,params,dp_params)
    output_dir=Path(output_dir); name=env.network
    paths={k:output_dir/f'{k}_{name}.csv' for k in ('evaluations','optimization','summary','frequency','assignment')}
    if save_outputs:
        output_dir.mkdir(parents=True,exist_ok=True)
        for p in paths.values(): p.unlink(missing_ok=True)
    def checkpoint():
        if save_outputs:
            write_csv(paths['evaluations'],run.evaluations)
            write_csv(paths['optimization'],run.history)
    def on_step(step):
        row=step['history_row']; i=row['evaluation']
        if print_every and (i%print_every==0 or row['improved']):
            print(f'[{name}] eval={i+1:4d} {row["phase"]:20s} '
                  f'valid={row["candidate_valid"]} candidate={row["candidate_objective_per_hour"]:.4f} '
                  f'best={row["objective_per_hour"]:.4f} '
                  f'time={row["cumulative_time_s"]:.3f}s '
                  f'DP={row["assignment_stop_reason"]}',flush=True)
        if (i+1)%save_every==0: checkpoint()
    try:
        run_search(run, time_limit_s=time_limit_s, max_evaluations=max_evaluations,
                   on_step=on_step)
    finally:
        checkpoint()
    inc=run.incumbent; info={} if inc is None else inc['info']
    summary=dict(network=name,seed=int(env.seed),search_seed=run.params.search_seed,method='SO-DP',
                 initial_source=initial_source,n_line=env.n_line,n_OD=env.n_OD,n_path=env.n_path,
                 n_strategy=env.n_strategy,n_section=env.n_section,
                 n_free_frequencies=run.dim,n_initial=run.n_initial,
                 n_evaluations=len(run.evaluations),n_valid_evaluations=len(run.samples),
                 n_invalid_evaluations=len(run.evaluations)-len(run.samples),
                 n_rbf_evaluations=sum(r['phase']=='rbf' for r in run.evaluations),
                 n_incumbent_updates=sum(r['improved'] for r in run.evaluations),
                 stop_reason=run.stop_reason,converged=False,has_valid_design=inc is not None,
                 time_budget_s=time_limit_s,optimization_time_s=run.cumulative_time_s,
                 setup_time_s=run.setup_time_s,
                 final_iteration=run.incumbent_eval,incumbent_time_s=run.incumbent_time_s,
                 initial_objective_per_hour=(run.evaluations[0].get('objective_per_hour',math.nan)
                     if run.evaluations and run.evaluations[0]['candidate_valid'] else math.nan),
                 final_objective_per_hour=info.get('objective_per_hour',math.nan),
                 delta_U=info.get('delta_U',math.nan),delta_L=info.get('delta_L',math.nan),e=info.get('e',math.nan),
                 initial_frequency_veh_s=json.dumps(run.f0.tolist()),
                 final_frequency_veh_s=json.dumps(None if inc is None else run.incumbent_f.tolist()),
                 line_ids=json.dumps(np.asarray(env.line_ids).tolist()),
                 surrogate_parameters=json.dumps(asdict(run.params)),dp_parameters=json.dumps(asdict(run.dp_params)),
                 cost_config=json.dumps(asdict(env.cost)),total_demand_pax_h=float(np.sum(env.d)*3600))
    if save_outputs:
        write_csv(paths['summary'],[summary])
        if inc is not None:
            write_csv(paths['frequency'],[dict(network=name,line_id=int(l),initial_frequency_veh_s=float(a),
                    final_frequency_veh_s=float(b),initial_frequency_veh_h=float(a)*3600,
                    final_frequency_veh_h=float(b)*3600,final_headway_min=1/(60*float(b)))
                    for l,a,b in zip(env.line_ids,run.f0,run.incumbent_f)])
            if export_final_assignment: export_assignment(env,inc,paths['assignment'],None)
    return dict(summary=summary,history=run.history,evaluations=run.evaluations,
                f=None if inc is None else run.incumbent_f.copy(),terminal=inc,optimizer=run)


def read_initial_state(path):
    # Read metadata before building env, so its demand seed can be reused.
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata'].item()))
        ii=np.flatnonzero(z['stage']=='initial')
        if len(ii)!=1 or int(z['iteration'][ii[0]])!=0:
            raise ValueError('Expected unique initial stage at iteration zero.')
        return meta,np.asarray(z['f'][ii[0]],dtype=float).copy(),z['line_ids'].copy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--network',default=NETWORK,choices=['toy','SiouxFalls','Singapore','all','configured'])
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--search-seed',type=int,default=SEARCH_SEED)
    p.add_argument('--data-dir',type=Path,default=DATA_DIR)
    p.add_argument('--output-dir',type=Path,default=OUTPUT_DIR)
    p.add_argument('--main-state-dir',type=Path,default=MAIN_STATE_DIR)
    p.add_argument('--use-main-state',action=argparse.BooleanOptionalAction,default=USE_MAIN_STATE)
    p.add_argument('--initial-headway',type=float,default=INITIAL_HEADWAY_MIN)
    p.add_argument('--time-limit',type=float,default=None)
    p.add_argument('--max-evaluations',type=int,default=MAX_EVALUATIONS)
    p.add_argument('--n-initial',type=int,default=N_INITIAL)
    p.add_argument('--n-candidates',type=int,default=N_CANDIDATES)
    p.add_argument('--dp-alpha',type=float,default=DP_ALPHA)
    p.add_argument('--dp-sigma-min',type=float,default=DP_SIGMA_MIN)
    p.add_argument('--dp-e-tol',type=float,default=DP_E_TOL)
    p.add_argument('--dp-tol-u',type=float,default=DP_TOL_U)
    p.add_argument('--dp-tol-l',type=float,default=DP_TOL_L)
    p.add_argument('--dp-max-iterations',type=int,default=DP_MAX_ITERATIONS)
    p.add_argument('--print-every',type=int,default=PRINT_EVERY)
    p.add_argument('--save-every',type=int,default=SAVE_EVERY)
    p.add_argument('--export-assignment',action=argparse.BooleanOptionalAction,default=EXPORT_FINAL_ASSIGNMENT)
    args=p.parse_args()
    module=load_environment()
    names=list(module.NETWORK_CONFIG) if args.network=='all' else [module.NETWORK if args.network=='configured' else args.network]
    params=SurrogateParameters(search_seed=args.search_seed,n_initial=args.n_initial,n_candidates=args.n_candidates,
                               n_local_starts=N_LOCAL_STARTS,local_maxiter=RBF_LOCAL_MAXITER,
                               perturb_scales=PERTURB_SCALES,value_weights=VALUE_WEIGHTS,
                               min_sample_distance=MIN_SAMPLE_DISTANCE)
    dp=replace(default_dp_parameters(),alpha=args.dp_alpha,sigma_min=args.dp_sigma_min,e_tol=args.dp_e_tol,
               tol_u=args.dp_tol_u,tol_l=args.dp_tol_l,max_iterations=args.dp_max_iterations)
    for name in names:
        state_path=args.main_state_dir/f'states_{name}.npz'
        state=read_initial_state(state_path) if args.use_main_state and state_path.is_file() else None
        seed=args.seed if state is None or args.seed is not None else int(state[0]['seed'])
        env=make_env(module,name,seed,args.data_dir)
        f0=np.asarray(env.f0,dtype=float).copy(); source='environment.f0'
        if state is not None:
            # Import only for checkpoint validation, never for solving assignment.
            from tndp.design import environment_fingerprint
            meta,f0,ids=state
            if (meta['network']!=env.network or int(meta['seed'])!=env.seed or
                    meta['fingerprint']!=environment_fingerprint(env) or not np.array_equal(ids,env.line_ids)):
                raise ValueError('Saved main state does not match current environment.')
            source=str(state_path)
        elif args.use_main_state:
            print(f'No saved main state at {state_path}; using environment.f0.',flush=True)
        if args.initial_headway is not None:
            if not np.isfinite(args.initial_headway) or args.initial_headway<=0:
                raise ValueError('Initial headway must be positive.')
            f0.fill(1/(60*args.initial_headway)); source='explicit headway override'
        budget=TIME_BUDGET[name] if args.time_limit is None else args.time_limit
        print(f'Network: {name} | budget={budget:g}s | search seed={params.search_seed} | initial={source}',flush=True)
        result=optimize(env,f0,params,dp,time_limit_s=budget,max_evaluations=args.max_evaluations,
                        output_dir=args.output_dir,print_every=args.print_every,save_every=args.save_every,
                        export_final_assignment=args.export_assignment,initial_source=source)
        s=result['summary']
        print(f'Stop: {s["stop_reason"]} | {s["n_valid_evaluations"]}/{s["n_evaluations"]} valid | '
              f'best J={s["final_objective_per_hour"]:.6f}/h | {s["optimization_time_s"]:.3f}s',flush=True)


if __name__=='__main__':
    main()
