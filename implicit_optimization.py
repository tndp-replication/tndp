"""Equilibrium-constrained frequency optimization by implicit differentiation.

Uses the shared mirror step with an independently validated equilibrium and
implicit gradient. No AD or FD fallback. The returned frequency is the last
evaluated accepted-equilibrium design. Frequencies are veh/s internally.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import torch

from tndp import implicit_gradient as gradient_core
from tndp.config import ImplicitGradientConfig, reference_solver_config
from tndp.environment_io import load_environment_module, build_environment
from tndp.state_io import load_states, resolve_run, export_final_assignment
from tndp.diagnostics import RSS_POLL_INTERVAL_S
from tndp.implicit_optimization import run_implicit_optimization, validate_run_controls

ROOT = Path(__file__).resolve().parent
# Experiment settings
NETWORK = 'Singapore'  # toy / SiouxFalls / Singapore / all / configured
DATA_DIR = None
SEED = None
OUTPUT_DIR = ROOT / 'runs' / 'implicit_optimization'
MAIN_STATE_DIR = ROOT / 'runs' / 'main_optimization'
# If available, reuse the actual initial design and design parameters of AD.
# A mismatched state is an error, not silently ignored.
USE_MAIN_STATE = True
MU_OVERRIDE = None
EPSILON2_OVERRIDE = None
MAX_DESIGN_ITERATIONS_OVERRIDE = None
GRADIENT_CLIP_NORM_OVERRIDE = None  # 0 disables; None inherits
INITIAL_HEADWAY_MIN = None
SOLVER = 'MOSEK'
SOLVER_TOL = 1e-8
# Keep adaptive active-face fallback and all independent face checks.
# False disables only the extra comparison of two candidate faces.
CHECK_SUPPORT_STABILITY = False
CPU_THREADS = None
PRINT_EVERY = 1
SAVE_EVERY = 10
TIME_LIMIT_S = None  # checked between iterations; no default time cap
# Optional independent final equilibrium evaluation and detailed flow export.
# Its cost is reported separately, NOT included in optimization_time_s.
EXPORT_FINAL_ASSIGNMENT = True
def write_csv(path, rows):
    """Atomic CSV, retaining the union of diagnostic fields across iterations."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def optimize(env, params, f0, *, output_dir=OUTPUT_DIR, solver=SOLVER,
             solver_tol=SOLVER_TOL, check_support=CHECK_SUPPORT_STABILITY,
             print_every=PRINT_EVERY, save_every=SAVE_EVERY,
             time_limit_s=TIME_LIMIT_S, export_assignment=EXPORT_FINAL_ASSIGNMENT,
             initial_source='explicit', main_state_path=None):
    """Run the implicit-gradient benchmark, reusing the exact mirror update.

    No inner ILD, no warm start of passenger proportions, no AD/FD fallback.
    Invalid ID gradients are recorded and never used to update the design.
    A solver failure is not convergence. If the failed iteration has no
    accepted equilibrium, return the preceding accepted design (if any).
    """
    validate_run_controls(print_every, save_every, time_limit_s)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = env.network
    history_path = output_dir/f'optimization_{name}.csv'
    summary_path = output_dir/f'summary_{name}.csv'
    frequency_path = output_dir/f'frequency_{name}.csv'
    assignment_path = output_dir/f'assignment_{name}.csv'
    evaluation_path = output_dir/f'final_evaluation_{name}.csv'
    solver = solver.upper()
    solver_config = reference_solver_config(solver, solver_tol)

    def clear_old_outputs():
        for path in (history_path, summary_path, frequency_path, assignment_path, evaluation_path):
            path.unlink(missing_ok=True)

    result = run_implicit_optimization(
        env, params, f0, solver=solver, solver_tol=solver_tol,
        check_support=check_support, print_every=print_every, save_every=save_every,
        time_limit_s=time_limit_s, initial_source=initial_source, main_state_path=main_state_path,
        gradient_config=ImplicitGradientConfig(), solver_config=solver_config,
        rss_poll_interval_s=RSS_POLL_INTERVAL_S,
        on_start=clear_old_outputs, on_checkpoint=lambda rows: write_csv(history_path, rows),
    )
    summary, history, final_f = result['summary'], result['history'], result['f']
    initial_f, final_row = result['initial_f'], result['final_row']
    reason = summary['stop_reason']
    # Write core results BEFORE optional extra solve; failed export never erases them.
    summary.update(final_evaluation_valid='', final_evaluation_time_s=0.,
                   final_export_time_s=0., final_evaluation_objective_per_hour=math.nan)
    if final_f is not None:
        write_csv(frequency_path,[dict(network=name,line_id=int(l),initial_frequency_veh_s=float(a),
                  final_frequency_veh_s=float(b),initial_frequency_veh_h=float(a)*3600,
                  final_frequency_veh_h=float(b)*3600,final_headway_min=1/(60*float(b)))
                  for l,a,b in zip(env.line_ids,initial_f,final_f)])
    write_csv(summary_path,[summary])
    if export_assignment and final_f is not None and reason != 'interrupted':
        start = perf_counter()
        try:
            _, flows, info = gradient_core.solve_equilibrium(env, final_f, params=result['gradient_config'],
                                                             solver_config=result['solver_config'])
            summary['final_evaluation_time_s'] = perf_counter()-start
            export_start = perf_counter()
            summary['final_evaluation_valid'] = bool(info.get('equilibrium_valid',False) and flows is not None)
            if summary['final_evaluation_valid']:
                summary['final_evaluation_objective_per_hour'] = info['objective_per_hour']
                terminal = {k:torch.as_tensor(flows['c_weighted' if k=='c' else k])
                            for k in ('p','v','c','pi','chi','psi','x')}
                export_final_assignment(assignment_path,env,terminal,final_row['iteration'])
            write_csv(evaluation_path,[dict(info,network=name,iteration=final_row['iteration'])])
            summary['final_export_time_s'] = perf_counter()-export_start
        except (Exception, KeyboardInterrupt) as exc:
            summary['final_evaluation_valid'] = False
            summary['final_evaluation_error'] = f'{type(exc).__name__}: {exc}'
            print('Final export/evaluation failed:',summary['final_evaluation_error'],flush=True)
            if summary['final_evaluation_time_s'] == 0.:
                summary['final_evaluation_time_s'] = perf_counter()-start
        write_csv(summary_path,[summary])
    return dict(summary=summary,history=history,f=final_f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--network',default=NETWORK,choices=['toy','SiouxFalls','Singapore','all','configured'])
    p.add_argument('--data-dir',type=Path,default=DATA_DIR)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--output-dir',type=Path,default=OUTPUT_DIR)
    p.add_argument('--main-state-dir',type=Path,default=MAIN_STATE_DIR)
    p.add_argument('--use-main-state',action=argparse.BooleanOptionalAction,default=USE_MAIN_STATE)
    p.add_argument('--mu',type=float,default=MU_OVERRIDE)
    p.add_argument('--epsilon2',type=float,default=EPSILON2_OVERRIDE)
    p.add_argument('--max-iterations',type=int,default=MAX_DESIGN_ITERATIONS_OVERRIDE)
    p.add_argument('--gradient-clip-norm',type=float,default=GRADIENT_CLIP_NORM_OVERRIDE)
    p.add_argument('--initial-headway',type=float,default=INITIAL_HEADWAY_MIN)
    p.add_argument('--solver',choices=['MOSEK','CLARABEL','SLSQP'],default=SOLVER)
    p.add_argument('--solver-tol',type=float,default=SOLVER_TOL)
    p.add_argument('--check-support',action=argparse.BooleanOptionalAction,default=CHECK_SUPPORT_STABILITY)
    p.add_argument('--cpu-threads',type=int,default=CPU_THREADS)
    p.add_argument('--print-every',type=int,default=PRINT_EVERY)
    p.add_argument('--save-every',type=int,default=SAVE_EVERY)
    p.add_argument('--time-limit-s',type=float,default=TIME_LIMIT_S)
    p.add_argument('--export-assignment',action=argparse.BooleanOptionalAction,default=EXPORT_FINAL_ASSIGNMENT)
    a=p.parse_args()
    if a.cpu_threads is not None:
        torch.set_num_threads(a.cpu_threads)
    module=load_environment_module()
    networks=list(module.NETWORK_CONFIG) if a.network=='all' else [module.NETWORK if a.network=='configured' else a.network]
    data_dir=a.data_dir
    if data_dir is None:
        configured=Path(getattr(module,'DATA_DIR',ROOT/'data'))
        data_dir=configured if configured.is_dir() else ROOT
    for name in networks:
        path=a.main_state_dir/f'states_{name}.npz'
        state=load_states(path) if a.use_main_state and path.is_file() else None
        seed=a.seed
        if state is not None:
            saved_seed=int(state['metadata']['seed'])
            if seed is not None and seed != saved_seed:
                raise ValueError('Requested seed differs from the main state; use --no-use-main-state for a new run.')
            seed=saved_seed
        elif a.use_main_state:
            print(f'No main state at {path}; using environment/main defaults.',flush=True)
        env=build_environment(module,name,seed,data_dir,'cpu','float64')
        params,f,source=resolve_run(env,state,mu=a.mu,epsilon2=a.epsilon2,max_iterations=a.max_iterations,
                                  gradient_clip_norm=a.gradient_clip_norm,initial_headway_min=a.initial_headway)
        print(f'{name}: {source}; mu={params.mu}, epsilon2={params.epsilon2}, '
              f'max_iterations={params.max_design_iterations}, clip={params.gradient_clip_norm}',flush=True)
        result=optimize(env,params,f,output_dir=a.output_dir,solver=a.solver,solver_tol=a.solver_tol,
                        check_support=a.check_support,print_every=a.print_every,save_every=a.save_every,
                        time_limit_s=a.time_limit_s,export_assignment=a.export_assignment,
                        initial_source=source,main_state_path=path if state is not None else None)
        print(f"{name}: {result['summary']['stop_reason']}; saved to {a.output_dir}",flush=True)
        if result['summary']['stop_reason']=='interrupted':
            break


if __name__=='__main__':
    main()
