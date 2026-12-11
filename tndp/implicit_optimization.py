"""Equilibrium-constrained implicit frequency optimization, without file I/O.

The benchmark evaluates the current equilibrium, uses its implicit gradient
for the same box-constrained mirror step as AD, and returns the last evaluated
accepted-equilibrium design. Callbacks are outside the measured iteration time.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import math
from time import perf_counter

import numpy as np
import torch

from . import implicit_gradient as ig
from .config import ImplicitGradientConfig, IMPLICIT_SOLVER, IMPLICIT_SOLVER_TOL
from .design import mirror_update, environment_fingerprint
from .diagnostics import RSSMonitor


def optimization_gradient_config(base=None):
    """Mixed-null tolerance for optimization, distinct from gradient verification."""
    return replace(ImplicitGradientConfig() if base is None else base,
                   mixed_null_rel_tol=1e-3)


def implicit_mirror_step(data, f, g, params):
    """Shared ID frequency update, after the caller has accepted its gradient."""
    f_next, norm, scale = mirror_update(
        data, f, torch.as_tensor(g, dtype=torch.float64), params)
    df = float((f_next-f).abs().max())
    valid = bool(math.isfinite(df) and torch.isfinite(f_next).all())
    return f_next, norm, scale, df, valid


def validate_run_controls(print_every, save_every, time_limit_s):
    if save_every < 1 or print_every < 0:
        raise ValueError('save_every must be positive and print_every nonnegative.')
    if time_limit_s is not None and (not math.isfinite(time_limit_s) or time_limit_s <= 0):
        raise ValueError('time_limit_s must be positive and finite.')


def run_implicit_optimization(env, params, f0, *, solver=IMPLICIT_SOLVER,
                              solver_tol=IMPLICIT_SOLVER_TOL, check_support=False,
                              print_every=1, save_every=10, time_limit_s=None,
                              initial_source='explicit', main_state_path=None,
                              gradient_config=None, solver_config=None,
                              rss_poll_interval_s=0.005,
                              on_start=None, on_checkpoint=None):
    """Run ID without filesystem dependencies; checkpoint receives history."""
    validate_run_controls(print_every, save_every, time_limit_s)
    name = env.network
    solver = solver.upper()
    gradient_config = optimization_gradient_config(gradient_config)
    if solver_config is None:
        solver_config = ig.reference_solver_config(solver, solver_tol)
    elif solver_config.solver.upper() != solver:
        raise ValueError('solver and solver_config.solver must match.')
    if solver != 'SLSQP':
        ig.cs.require_conic_solver(solver)
    elif env.n_path+env.n_strategy > solver_config.slsqp_max_variables:
        raise ValueError('SLSQP intended for small-network tests only.')
    # Only the bounds are needed by the common mirror_update; no GPU or AD graph.
    data = {k: torch.as_tensor(np.asarray(getattr(env,k)), dtype=torch.float64, device='cpu')
            for k in ('f_min','f_max')}
    f = torch.as_tensor(np.asarray(f0), dtype=torch.float64, device='cpu').clone()
    if (f.shape != (env.n_line,) or not torch.isfinite(f).all()
            or not ((f >= data['f_min']) & (f <= data['f_max'])).all()):
        raise ValueError('Invalid initial design.')
    initial_f = f.numpy().copy()
    fingerprint = environment_fingerprint(env)
    history = []
    cumulative = 0.0
    final_f = None
    final_row = None
    reason = 'max_design_iterations'
    error = ''
    if on_start is not None:
        on_start()
    try:
        with RSSMonitor(rss_poll_interval_s) as mem:
            for i in range(params.max_design_iterations):
                if time_limit_s is not None and cumulative >= time_limit_s:
                    reason = 'time_limit'; break
                start = perf_counter()
                f_np = f.numpy().copy()
                result = None
                g = np.full(env.n_line, np.nan)
                df = norm = scale = math.nan
                f_next = None
                try:
                    result = ig.evaluate_implicit_gradient(
                        env, f_np,
                        check_support=check_support,
                        strict_validation=False, params=gradient_config,
                        solver_config=solver_config
                    )
                    diag = dict(result['summary'])
                    g = np.asarray(result['gradient'], dtype=float)
                    equilibrium_valid = bool(diag.get('equilibrium_valid', False))
                    objective = float(diag.get('objective_per_s', math.nan))
                    equilibrium_valid = equilibrium_valid and math.isfinite(objective)
                    valid = (equilibrium_valid and bool(diag.get('valid', False))
                             and g.shape == (env.n_line,) and np.isfinite(g).all())
                    if valid:
                        f_next, norm, scale, df, valid = implicit_mirror_step(data, f, g, params)
                    if not valid:
                        error = diag.get('error') or 'Invalid implicit gradient or design update.'
                except Exception as exc:
                    # Unexpected failures are explicit, not treated as a zero step.
                    diag = dict(result['summary']) if result is not None else {}
                    equilibrium_valid = bool(diag.get('equilibrium_valid', False)) and math.isfinite(float(diag.get('objective_per_s', math.nan)))
                    valid = False
                    error = f'{type(exc).__name__}: {exc}'
                elapsed = perf_counter()-start
                cumulative += elapsed
                converged = bool(valid and df < params.epsilon2)
                row = dict(network=name, seed=env.seed, iteration=i, method='Implicit',
                           objective_per_s=diag.get('objective_per_s', math.nan),
                           objective_per_hour=diag.get('objective_per_hour', math.nan),
                           total_generalized_travel_cost=diag.get('total_generalized_travel_cost', math.nan),
                           passenger_cost_per_hour=3600*float(diag.get('passenger_cost_per_s', math.nan)),
                           operating_cost_per_hour=3600*float(diag.get('operating_cost_per_s', math.nan)),
                           delta_U=diag.get('delta_U', math.nan), delta_L=diag.get('delta_L', math.nan),
                           design_change_veh_s=df, gradient_norm=norm, clip_scale=scale,
                           gradient_time_s=diag.get('time_s', elapsed),
                           equilibrium_time_s=diag.get('equilibrium_time_s', math.nan),
                           implicit_time_s=diag.get('implicit_time_s', math.nan),
                           iteration_time_s=elapsed, cumulative_time_s=cumulative,
                           equilibrium_valid=equilibrium_valid, valid=valid, converged=converged,
                           error='' if valid else error)
                # Preserve every scalar diagnostic, including solver and face histories.
                row.update({k:v for k,v in diag.items() if k not in row})
                row.update({f'f_{int(l)}_veh_h': float(x)*3600 for l,x in zip(env.line_ids,f_np)})
                if g.shape == (env.n_line,):
                    row.update({f'g_{int(l)}':float(x) for l,x in zip(env.line_ids,g)})
                history.append(row)
                if equilibrium_valid:
                    final_f, final_row = f_np.copy(), row
                if ((print_every and i % print_every == 0) or not valid or converged
                        or i+1 == params.max_design_iterations):
                    print(f'[{name}] i={i:4d} J={float(row["objective_per_hour"]):.6f}/h '
                          f'df={df:.3e} face={row.get("selected_active_flow_pax_h", "")} '
                          f'valid={valid} time={cumulative:.3f}s', flush=True)
                if (i+1)%save_every == 0 or not valid or converged:
                    if on_checkpoint is not None:
                        on_checkpoint(history)
                if not valid:
                    reason = 'implicit_gradient_failed' if equilibrium_valid else 'equilibrium_failed'
                    print(f'Stop: {reason}: {error}', flush=True); break
                if converged:
                    reason = 'converged'; break
                if i+1 < params.max_design_iterations:
                    f = f_next.detach()
    except KeyboardInterrupt:
        reason = 'interrupted'
        error = 'KeyboardInterrupt; returning last completed accepted-equilibrium iterate.'
        # An interrupted solve may have consumed time not represented by a row.
        print(error, flush=True)
    if history and on_checkpoint is not None:
        on_checkpoint(history)
    memory = mem.fields()
    summary = dict(network=name, seed=env.seed, method='Implicit', device='cpu', dtype='float64',
                   mu=params.mu, epsilon2=params.epsilon2,
                   max_design_iterations=params.max_design_iterations,
                   gradient_clip_norm=params.gradient_clip_norm,
                   solver=solver, solver_tol=solver_tol, support_check_enabled=check_support,
                   active_flow_candidates_pax_h=json.dumps(list(gradient_config.active_flow_candidates_pax_h)),
                   initial_source=initial_source, main_state_path=str(main_state_path or ''),
                   n_OD=env.n_OD,n_path=env.n_path,n_section=env.n_section,n_strategy=env.n_strategy,
                   n_line=env.n_line,total_demand_pax_h=float(env.demand_hourly.sum()),
                   stop_reason=reason, error=error, converged=reason=='converged',
                   evaluated_iterations=len(history), valid_gradient_iterations=sum(bool(r['valid']) for r in history),
                   final_iteration=final_row['iteration'] if final_row else '',
                   initial_objective_per_hour=history[0]['objective_per_hour'] if history else math.nan,
                   final_objective_per_hour=final_row['objective_per_hour'] if final_row else math.nan,
                   final_objective_per_s=final_row['objective_per_s'] if final_row else math.nan,
                   delta_U=final_row['delta_U'] if final_row else math.nan,
                   delta_L=final_row['delta_L'] if final_row else math.nan,
                   design_change_veh_s=final_row['design_change_veh_s'] if final_row else math.nan,
                   final_gradient_valid=final_row['valid'] if final_row else False,
                   optimization_time_s=cumulative,
                   total_equilibrium_time_s=sum(float(r['equilibrium_time_s']) for r in history if np.isfinite(float(r['equilibrium_time_s']))),
                   total_implicit_time_s=sum(float(r['implicit_time_s']) for r in history if np.isfinite(float(r['implicit_time_s']))),
                   n_solver_attempts=sum(int(r.get('n_solver_attempts',0)) for r in history),
                   n_active_face_attempts=sum(int(r.get('n_active_face_attempts',0)) for r in history),
                   initial_frequency_veh_s=json.dumps(initial_f.tolist()),
                   final_frequency_veh_s=json.dumps(final_f.tolist()) if final_f is not None else '',
                   line_ids=json.dumps(env.line_ids.tolist()), cost_config=json.dumps(asdict(env.cost)),
                   environment_fingerprint=fingerprint, cpu_threads=torch.get_num_threads(),
                   memory_type='CPU incremental RSS (sampled)',memory_mb=memory['cpu_incremental_peak_rss_mb'],
                   **memory)
    return dict(summary=summary, history=history, f=final_f,
                initial_f=initial_f, final_row=final_row,
                gradient_config=gradient_config, solver_config=solver_config)
