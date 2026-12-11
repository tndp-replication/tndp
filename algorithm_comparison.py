"""Fixed-budget comparison of proposed AD, implicit differentiation and SO-DP.

Run from the project root. Core scheduling and cache/export implementation
live in tndp.comparison and tndp.comparison_io.

Optimization and ex-post evaluation are deliberately separated. Time is
measured by perf_counter around computational steps, with CUDA synchronization,
excluding common environment construction, CSV I/O and all ex-post solves.
A step crossing the budget is saved for audit but excluded from comparison.
No optimizer receives ex-post objective values. All accepted ex-post solves
pass the same independent equilibrium checks as the final FD experiment.
An unsolved evaluation is explicitly invalid and can be retried with --phase evaluate.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from tndp.design import canonical_f, environment_fingerprint
from tndp.config import (EquilibriumEvaluationConfig, ImplicitGradientConfig,
                         ConvexSolverConfig, IMPLICIT_RECOVERY_LIMITS)
from tndp import reference_evaluation as reference, comparison as comparison_core
from tndp import comparison_io
from tndp.comparison_io import paths, write_json
from tndp.environment_io import load_environment_module, build_environment
from tndp.state_io import load_states, resolve_run
from tndp import main_defaults
from tndp.convex_solver import require_conic_solver
from tndp import surrogate_optimization as so

ROOT = Path(__file__).resolve().parent

# Experiment settings
NETWORK = 'all'                   # toy / SiouxFalls / Singapore / all
TIME_BUDGET = {'toy': 10., 'SiouxFalls': 100., 'Singapore': 600.}
SEED = None
DATA_DIR = None
DEVICE = main_defaults.DEVICE
DTYPE = main_defaults.DTYPE
CPU_THREADS = None
USE_MAIN_STATE = True
MAIN_STATE_DIR = ROOT / 'runs' / 'main_optimization'
INITIAL_HEADWAY_MIN = None
MU_OVERRIDE = None                # shared by AD and ID; None -> baseline
SEARCH_SEED = so.SEARCH_SEED
CONTINUE_AFTER_CONVERGENCE = True # record first criterion; do not stop by default
ID_MIXED_NULL_REL_TOL = 1e-3       # optimization profile only
ID_CHECK_SUPPORT = False
SOLVER = EquilibriumEvaluationConfig.solver
SOLVER_TOL = EquilibriumEvaluationConfig.tol
# Ex-post settings: SAME acceptance criteria for every method and retry.
EVAL_FEAS_TOL = EquilibriumEvaluationConfig.feas_tol
EVAL_UPPER_GAP_TOL = EquilibriumEvaluationConfig.upper_gap_tol
EVAL_ACTIVE_LOWER_GAP_TOL = EquilibriumEvaluationConfig.active_lower_gap_tol # seconds
EVAL_FW_REL_GAP_TOL = EquilibriumEvaluationConfig.fw_rel_gap_tol
# Four MOSEK formulation/solve-form fallbacks per profile. More permissive
# solver termination/recovery only if the initial profile fails. No relaxation
# of the independently checked final equilibrium accuracy.
EVAL_NEAR_REL = EquilibriumEvaluationConfig.near_rel
EVAL_LAST_SOLVER_TOL = EquilibriumEvaluationConfig.last_solver_tol # fallback only, external checks unchanged
EVAL_CLARABEL_FALLBACK = EquilibriumEvaluationConfig.clarabel_fallback # if installed, same convex program/checks
EVALUATE_ALL_CANDIDATES = True     # including rejected SO candidates within budget
PRINT_EVERY = 20
OUTPUT_DIR = ROOT / 'runs' / 'algorithm_comparison'
def optimize_methods(env, params, f0, budget, pp, meta, *, device, dtype, solver, tol,
                     search_seed, continue_after, print_every):
    """Run the methods with a common numerical profile and time budget."""
    return comparison_core.optimize_methods(
        env, params, f0, budget, pp, meta, device=device, dtype=dtype,
        solver=solver, tol=tol, search_seed=search_seed, continue_after=continue_after,
        print_every=print_every, gradient_config=ImplicitGradientConfig(),
        solver_base=ConvexSolverConfig(), recovery_limits=dict(IMPLICIT_RECOVERY_LIMITS),
        check_support=ID_CHECK_SUPPORT, mixed_null_rel_tol=ID_MIXED_NULL_REL_TOL)


def evaluation_policy(solver,tol):
    return EquilibriumEvaluationConfig(solver=solver,tol=tol,
        feas_tol=EVAL_FEAS_TOL,upper_gap_tol=EVAL_UPPER_GAP_TOL,
        active_lower_gap_tol=EVAL_ACTIVE_LOWER_GAP_TOL,fw_rel_gap_tol=EVAL_FW_REL_GAP_TOL,
        near_rel=EVAL_NEAR_REL,last_solver_tol=EVAL_LAST_SOLVER_TOL,
        clarabel_fallback=EVAL_CLARABEL_FALLBACK)


def eval_signature(solver,tol):
    return reference.eval_signature(evaluation_policy(solver,tol))


def evaluate_frequency(env,f,solver,tol):
    return reference.evaluate_frequency(env,f,evaluation_policy(solver,tol),
        base=ConvexSolverConfig(),gradient_params=ImplicitGradientConfig(),
        recovery_limits=IMPLICIT_RECOVERY_LIMITS)


def offline_evaluate(env,pp,meta,solver,tol,all_candidates,print_every):
    return comparison_io.offline_evaluate(
        env,pp,meta,solver,tol,all_candidates,print_every,
        evaluate_frequency=evaluate_frequency,eval_signature=eval_signature)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--network',choices=['toy','SiouxFalls','Singapore','all'],default=NETWORK)
    p.add_argument('--phase',choices=['all','optimize','evaluate'],default='all')
    p.add_argument('--time-limit',type=float,default=None)
    p.add_argument('--seed',type=int,default=SEED); p.add_argument('--data-dir',type=Path,default=DATA_DIR)
    p.add_argument('--device',default=DEVICE); p.add_argument('--dtype',choices=['float32','float64'],default=DTYPE)
    p.add_argument('--cpu-threads',type=int,default=CPU_THREADS)
    p.add_argument('--use-main-state',action=argparse.BooleanOptionalAction,default=USE_MAIN_STATE)
    p.add_argument('--main-state-dir',type=Path,default=MAIN_STATE_DIR)
    p.add_argument('--initial-headway',type=float,default=INITIAL_HEADWAY_MIN); p.add_argument('--mu',type=float,default=MU_OVERRIDE)
    p.add_argument('--search-seed',type=int,default=SEARCH_SEED)
    p.add_argument('--continue-after-convergence',action=argparse.BooleanOptionalAction,default=CONTINUE_AFTER_CONVERGENCE)
    p.add_argument('--solver',choices=['MOSEK','CLARABEL','SLSQP'],default=SOLVER); p.add_argument('--solver-tol',type=float,default=SOLVER_TOL)
    p.add_argument('--evaluate-all-candidates',action=argparse.BooleanOptionalAction,default=EVALUATE_ALL_CANDIDATES)
    p.add_argument('--print-every',type=int,default=PRINT_EVERY); p.add_argument('--output-dir',type=Path,default=OUTPUT_DIR)
    a=p.parse_args()
    if a.cpu_threads is not None: torch.set_num_threads(a.cpu_threads)
    if not math.isfinite(a.solver_tol) or a.solver_tol<=0: p.error('solver tolerance must be positive')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    module=load_environment_module()
    names=('SiouxFalls','Singapore') if a.network=='all' else (a.network,)
    all_ok=True
    for name in names:
        pp=paths(a.output_dir,name)
        if a.phase=='evaluate':
            meta=json.loads(pp['meta'].read_text(encoding='utf-8'))
            dd = a.data_dir if a.data_dir is not None else Path(meta['data_dir'])
            if a.data_dir is None and not (dd/f'lines_{name}.txt').is_file():
                dd = Path(getattr(module,'DATA_DIR',ROOT/'data'))
            env=build_environment(module,name,int(meta['seed']),dd,a.device,a.dtype)
            if environment_fingerprint(env)!=meta['fingerprint']: raise ValueError('Environment mismatch; cannot evaluate saved designs.')
        else:
            sp=a.main_state_dir/f'states_{name}.npz'
            state=load_states(sp) if a.use_main_state and sp.is_file() else None
            seed=a.seed if a.seed is not None or state is None else int(state['metadata']['seed'])
            dd=a.data_dir
            if dd is None:
                configured=Path(getattr(module,'DATA_DIR',ROOT/'data'))
                dd=configured if (configured/f'lines_{name}.txt').is_file() else ROOT
            env=build_environment(module,name,seed,dd,a.device,a.dtype)
            if state is not None:
                params,f0,source=resolve_run(env,state,mu=a.mu,initial_headway_min=a.initial_headway)
                # Respect the saved AD dtype/device unless explicitly overridden.
                if a.dtype is None: dtype=state['metadata']['dtype'].replace('torch.','')
                else: dtype=a.dtype
                device=a.device if a.device is not None else env.device
            else:
                params=main_defaults.resolve_parameters(env,eta_U=main_defaults.ETA_U_OVERRIDE,eta_L=main_defaults.ETA_L_OVERRIDE,T_U=main_defaults.T_U_OVERRIDE,T_L=main_defaults.T_L_OVERRIDE,
                    mu=a.mu if a.mu is not None else main_defaults.MU_OVERRIDE,epsilon1=main_defaults.EPSILON1_OVERRIDE,epsilon2=main_defaults.EPSILON2_OVERRIDE,
                    gradient_clip_norm=main_defaults.GRADIENT_CLIP_NORM_OVERRIDE,checkpoint_lower=main_defaults.CHECKPOINT_LOWER)
                f0=np.asarray(env.f0,float).copy(); source='environment/main defaults'
                h=a.initial_headway if a.initial_headway is not None else main_defaults.INITIAL_HEADWAY_MIN
                if h is not None:
                    if not math.isfinite(h) or h<=0: raise ValueError('Invalid initial headway')
                    f0.fill(1/(60*h))
                dtype=a.dtype if a.dtype is not None else env.float_dtype; device=a.device if a.device is not None else env.device
            # Use the actual native AD initial precision for all methods, up to
            # bound roundoff. All three receive this same numeric vector.
            f0=canonical_f(env,f0); f0=canonical_f(env,torch.as_tensor(f0,dtype=getattr(torch,dtype)).numpy())
            budget=TIME_BUDGET[name] if a.time_limit is None else a.time_limit
            if not math.isfinite(budget) or budget<=0: raise ValueError('Invalid time budget')
            if a.solver!='SLSQP': require_conic_solver(a.solver)
            elif env.n_path+env.n_strategy>ConvexSolverConfig().slsqp_max_variables: raise ValueError('SLSQP is for toy tests only')
            meta=dict(network=name,seed=int(env.seed),data_dir=str(Path(dd).resolve()),fingerprint=environment_fingerprint(env),
                      initial_source=source,initial_f_veh_s=f0.tolist(),line_ids=np.asarray(env.line_ids).tolist(),
                      budget_s=budget,parameters=asdict(params),device=str(device),dtype=str(dtype),cpu_threads=torch.get_num_threads(),
                      search_seed=a.search_seed,surrogate_parameters=asdict(so.SurrogateParameters(search_seed=a.search_seed)),
                      dp_parameters=asdict(so.default_dp_parameters()),continue_after_convergence=a.continue_after_convergence,
                      id_mixed_null_rel_tol=ID_MIXED_NULL_REL_TOL,id_check_support=ID_CHECK_SUPPORT,solver=a.solver,solver_tol=a.solver_tol,runs={})
            write_json(pp['meta'],meta)
            runs=optimize_methods(env,params,f0,budget,pp,meta,device=device,dtype=dtype,solver=a.solver,tol=a.solver_tol,
                                  search_seed=a.search_seed,continue_after=a.continue_after_convergence,print_every=a.print_every)
            if any(r['stop_reason']=='interrupted' for r in runs.values()): return
        if a.phase!='optimize':
            all_ok=offline_evaluate(env,pp,meta,a.solver,a.solver_tol,a.evaluate_all_candidates,a.print_every) and all_ok
    if not all_ok: raise SystemExit(2)


if __name__=='__main__':
    main()
