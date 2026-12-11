"""Proposed frequency-design algorithm (Algorithm 5).

Core computation is independent of experiment scripts and persistent output.
A temporary binary state spool retains pre-forward path states without growing
RAM with the number of design iterations. The public result is the last
EVALUATED design, not the unevaluated mirror-descent candidate.
"""
from __future__ import annotations
import json
import gc
import itertools
import math
import tempfile
from dataclasses import asdict
from time import perf_counter
import numpy as np
import torch
from .config import DesignParameters
from .assignment import initial_logp
from .design import mirror_update, environment_fingerprint, freq_cols
from .gradients import synchronize, evaluate_gradient, equilibrium_diagnostics, forward
from .ops import relative_path_gap
from .state_io import _np


def design_step(data, f, logp0, params):
    """One iteration of Algorithm 5; does not commit the candidate design."""
    synchronize(f.device)
    start = perf_counter()
    out = evaluate_gradient(data, f, logp0, params)
    du, dl = equilibrium_diagnostics(data, out['terminal'])
    f_next, norm, scale = mirror_update(data, f, out['gradient'], params)
    change = float((f_next-f).abs().max().item())
    du, dl = float(du.item()), float(dl.item())
    if not (math.isfinite(du) and math.isfinite(dl) and math.isfinite(change)):
        raise FloatingPointError('Nonfinite equilibrium or design residual')
    synchronize(f.device)
    out.update(f_next=f_next.detach(), delta_U=du, delta_L=dl,
               design_change_veh_s=change, gradient_norm=norm, clip_scale=scale,
               converged=du < params.epsilon1 and change < params.epsilon2,
               iteration_time_s=perf_counter()-start)
    return out


def run_frequency_optimization(env, params: DesignParameters, *, device=None,
                               dtype=None, initial_headway_min=None,
                               print_every=10, state_dir=None):
    """Run fixed-depth warm-start optimization, without exports.

    Only the three representative states are retained in the returned result.
    Temporary state storage and logging remain outside iteration_time_s.
    state_dir optionally selects the directory for the temporary binary spool.
    """
    data = env.to_torch(device=device, dtype=dtype)
    f = data['f0'].detach().clone()
    if initial_headway_min is not None:
        h = float(initial_headway_min)
        if not math.isfinite(h) or h <= 0:
            raise ValueError('Initial headway must be positive and finite')
        f.fill_(1/(60*h))
    if not bool(((f >= data['f_min']) & (f <= data['f_max'])).all().item()):
        raise ValueError('Initial frequency is outside design bounds')
    logp = initial_logp(data).detach()
    history, frequencies = [], []
    cumulative = 0.0
    reason = 'max_design_iterations'
    # Only for the final stage selection; avoids retaining thousands of large
    # path vectors in RAM or exporting a huge CSV. Uses the native dtype.
    with tempfile.TemporaryFile(mode='w+b', dir=state_dir) as state_file:
        state_dtype = _np(logp).dtype
        bytes_per_state = env.n_path * state_dtype.itemsize
        for i in range(params.max_design_iterations):
            # Capture PRE-forward state at the actual evaluated frequency.
            frequencies.append(_np(f))
            state_file.write(_np(logp).tobytes())
            result = design_step(data, f, logp, params)
            r = result['terminal']
            cumulative += result['iteration_time_s']
            row = dict(network=env.network, seed=env.seed, iteration=i,
                       objective_per_s=float(r['objective_per_s'].item()),
                       objective_per_hour=3600*float(r['objective_per_s'].item()),
                       total_generalized_travel_cost=float(r['total_generalized_travel_cost'].item()),
                       passenger_cost_per_hour=3600*float(r['passenger_cost_per_s'].item()),
                       operating_cost_per_hour=3600*float(r['operating_cost_per_s'].item()),
                       delta_U=result['delta_U'], delta_L=result['delta_L'],
                       design_change_veh_s=result['design_change_veh_s'],
                       gradient_norm=result['gradient_norm'], clip_scale=result['clip_scale'],
                       gradient_time_s=result['gradient_time_s'], iteration_time_s=result['iteration_time_s'],
                       cumulative_time_s=cumulative, gpu_peak_allocated_mb=result['gpu_peak_allocated_mb'],
                       gpu_incremental_peak_mb=result['gpu_incremental_peak_mb'], converged=result['converged'])
            row.update({f'f_{int(l)}_veh_h':float(a)*3600 for l,a in zip(env.line_ids, frequencies[-1])})
            history.append(row)
            if (print_every and i % print_every == 0) or result['converged'] or i+1 == params.max_design_iterations:
                print(f"[{env.network}] i={i:4d} J={row['objective_per_hour']:.6f}/h "
                      f"gap={row['delta_U']:.3e} lower={row['delta_L']:.3e}s "
                      f"df={row['design_change_veh_s']:.3e} time={cumulative:.3f}s", flush=True)
            if result['converged']:
                reason = 'converged'; break
            if i+1 < params.max_design_iterations:
                f = result['f_next']
                logp = r['logp'].detach()
                del result, r
        I = len(history)-1
        indices = [0, I//2, I]
        logs = []
        for index in indices:
            state_file.seek(index*bytes_per_state)
            logs.append(np.frombuffer(state_file.read(bytes_per_state), dtype=state_dtype).copy())
        stage_f = [frequencies[index] for index in indices]
    final = result['terminal']
    summary = dict(network=env.network, seed=env.seed, device=str(data['f0'].device), dtype=str(data['f0'].dtype),
                   cpu_threads=torch.get_num_threads(), **asdict(params), n_OD=env.n_OD, n_path=env.n_path,
                   n_section=env.n_section, n_strategy=env.n_strategy, n_line=env.n_line,
                   total_demand_pax_h=float(env.demand_hourly.sum()), stop_reason=reason,
                   converged=reason=='converged', evaluated_iterations=len(history),
                   final_iteration=I, initial_objective_per_hour=history[0]['objective_per_hour'],
                   final_objective_per_hour=history[-1]['objective_per_hour'],
                   delta_U=result['delta_U'], delta_L=result['delta_L'], design_change_veh_s=result['design_change_veh_s'],
                   optimization_time_s=cumulative, initial_frequency_veh_s=json.dumps(frequencies[0].tolist()),
                   final_frequency_veh_s=json.dumps(frequencies[-1].tolist()),
                   line_ids=json.dumps(env.line_ids.tolist()), cost_config=json.dumps(asdict(env.cost)),
                   environment_fingerprint=environment_fingerprint(env))
    return dict(summary=summary, history=history, f=f.detach(), terminal=final,
                stages=dict(stage=['initial','intermediate','final'], iteration=indices,
                            f=np.stack(stage_f), logp0=np.stack(logs)))


def sensitivity_forward(d, f, logp0, logpi0, params):
    """Evaluate the path-based objective and per-call residuals for sensitivity."""
    r = forward(d, f, logp0, params, logpi0=logpi0, path_objective=True)
    with torch.no_grad():
        p, c = r['p'], r['c']
        gap = relative_path_gap(p, c.detach(), d['path_od'], d['n_OD'])
        res = torch.stack(r['lower_residuals'])
    return (r['objective_per_s'], r['logp'], r['passenger_cost_per_s'].detach(),
            r['operating_cost_per_s'].detach(), gap, res)

def vector_json(x):
    return json.dumps(x.detach().cpu().tolist(), separators=(',', ':'))


def sensitivity_design_step(d, f, logp0, logpi0, params, *, lower_gap_reference=1.0):
    """One Algorithm 5 design iteration. No graph retained across iterations."""
    f = f.detach().requires_grad_(True)
    objective, logp, passenger, operating, gap, residuals = sensitivity_forward(
        d, f, logp0, logpi0, params)
    raw_gradient, = torch.autograd.grad(objective, f)
    with torch.no_grad():
        if not bool(torch.isfinite(raw_gradient).all()):
            raise FloatingPointError('Nonfinite design gradient')
        next_f, norm, factor = mirror_update(d, f, raw_gradient, params, sensitivity=True)
        change = (next_f - f).abs().max()
        rel_change = (next_f / f - 1).abs().max()
        log_change = (next_f.log() - f.log()).abs().max()
        vals = torch.stack((objective.detach(), passenger, operating, gap,
                            residuals[-1], residuals.mean(), residuals.max(),
                            change, rel_change, log_change)).cpu().double().tolist()
        if not all(math.isfinite(v) for v in vals) or not math.isfinite(norm):
            raise FloatingPointError('Nonfinite objective, gap, residual or design update')
        names = ('objective', 'passenger_cost', 'operating_cost', 'delta_U',
                 'delta_L', 'delta_L_avg', 'delta_L_max', 'design_change',
                 'max_relative_frequency_change', 'max_log_frequency_change')
        metrics = dict(zip(names, vals))
        metrics.update(gradient_norm=norm, clipped_gradient_norm=norm * factor,
                       clipping_factor=factor, clipping_triggered=int(factor < 1.0),
                       lower_calls=params.T_U+1,
                       lower_calls_within_reference=int((residuals < lower_gap_reference).sum().item()),
                       frequency_vector_veh_s=vector_json(f),
                       next_frequency_vector_veh_s=vector_json(next_f),
                       objective_per_hour=vals[0]*3600.0,
                       min_headway_s=(1/f).min().item(), max_headway_s=(1/f).max().item())
    return next_f.detach(), logp.detach(), metrics


def run_budgeted_frequency_optimization(env, d, params, f, logp_uniform, logpi0,
                                        *, run_id, time_limit, max_iterations,
                                        warm_start, require_design_stability,
                                        lower_gap_reference, metadata, emit_row,
                                        print_every=10):
    """Appendix B.2 budgeted Algorithm 5 with a streaming experiment callback.

    Unlike the standalone optimizer, continue after first convergence and
    include logging/CSV flush overhead in the wall-clock budget. The objective
    and norm use the path-based sensitivity profile.
    """
    eta_u, t_u, mu = params.eta_U, params.T_U, params.mu
    eta_l, t_l, tol_f = params.eta_L, params.T_L, params.epsilon2
    logp = logp_uniform
    synchronize(d['device'])
    start = perf_counter()
    clipped_count = 0
    completed = 0
    status = 'running'
    first_convergence_iteration = None
    first_convergence_time = None

    def convergence_history():
        return dict(has_converged=int(first_convergence_time is not None),
                    first_convergence_iteration=first_convergence_iteration,
                    first_convergence_time_s=first_convergence_time)

    print(f'[{run_id}] {env.network} eta_U={eta_u:g}, T_U={t_u}, mu={mu:g} | '
          f'eta_L={eta_l:g}, T_L={t_l}, warm_start={warm_start}, budget={time_limit:g}s', flush=True)
    for i in itertools.count():
        if perf_counter()-start >= time_limit:
            status = 'timeout'
            emit_row({**metadata, **convergence_history(), 'design_iteration': completed,
                             'elapsed_s': perf_counter()-start, 'row_type': 'status',
                             'status': status, 'is_final': 1,
                             'message': 'Time limit reached before next iteration.'})
            break
        t0 = perf_counter()
        try:
            f_next, logp_next, metrics = sensitivity_design_step(
                d, f, logp if warm_start else logp_uniform, logpi0, params,
                lower_gap_reference=lower_gap_reference)
            synchronize(d['device'])
        except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:
            status = 'oom' if isinstance(exc, torch.cuda.OutOfMemoryError) else 'numerical_error'
            emit_row({**metadata, **convergence_history(), 'design_iteration': completed,
                             'elapsed_s': perf_counter()-start, 'row_type': 'status',
                             'status': status, 'is_final': 1, 'message': str(exc)})
            print(f'  {status}: {exc}', flush=True)
            break
        completed += 1
        elapsed = perf_counter()-start
        clipped_count += metrics['clipping_triggered']
        gap_ok = metrics['delta_U'] < params.epsilon1
        design_ok = (not require_design_stability or metrics['design_change'] < tol_f)
        is_converged = gap_ok and design_ok
        if is_converged and first_convergence_time is None:
            first_convergence_iteration = i
            first_convergence_time = elapsed
            print(f'  First convergence: i={i}, {elapsed:.3f}s; continuing to time limit.', flush=True)
        if elapsed >= time_limit:
            status = 'timeout'
        elif max_iterations is not None and completed >= max_iterations:
            status = 'max_iterations'
        else:
            status = 'running'
        emit_row({**metadata, **metrics, **convergence_history(),
                         'is_converged': int(is_converged), 'design_iteration': i,
                         'elapsed_s': elapsed, 'iteration_time_s': perf_counter()-t0,
                         'clipping_ratio': clipped_count/completed, 'row_type': 'iteration',
                         'status': status, 'is_final': int(status != 'running')})
        if i == 0 or completed % print_every == 0 or status != 'running':
            print(f'  i={i:4d} J={metrics["objective"]:.6g} $/s | '
                  f'gap={metrics["delta_U"]:.3g} L={metrics["delta_L"]:.3g}s | '
                  f'df={metrics["design_change"]:.3g} | {elapsed:.1f}s | {status} | '
                  f'convergence={int(is_converged)}', flush=True)
        if status != 'running':
            break
        # Only advance when continuing. Each logged objective and residual
        # belongs to f^i, NOT to the proposed f^(i+1).
        f, logp = f_next, logp_next
    print(f'  Finished: {status}, {completed} iterations, {perf_counter()-start:.1f}s', flush=True)
    gc.collect()
    if d['device'].type == 'cuda':
        torch.cuda.empty_cache()
    return status, completed


def run_cumulative_frequency_optimization(env, params, f0, budget, *, device=None,
                                          dtype=None, print_every=20, checkpoint=None):
    """Thin time-budget wrapper around the native Algorithm 5 design_step.
    Initialization, warm start and convergence detection match the native
    optimizer. Neither convergence nor its iteration cap terminates this
    experiment; the computational budget controls termination instead.
    """
    data = env.to_torch(device=device, dtype=dtype)
    f = torch.as_tensor(f0, device=data['f0'].device, dtype=data['f0'].dtype).clone()
    logp = initial_logp(data).detach()
    synchronize(f.device)
    history = []; cumulative = 0.; reason = 'time_limit'; error = ''
    i = 0; first_convergence_seen = False
    try:
        while cumulative < budget:
            f_np = f.detach().cpu().numpy().astype(float).copy()
            start = perf_counter()
            try:
                step = design_step(data, f, logp, params)
                term = step['terminal']
                j = float(term['objective_per_s'].item())*3600.
                elapsed = float(step['iteration_time_s'])
                if not math.isfinite(j): raise FloatingPointError('Nonfinite objective')
            except Exception as exc:
                cumulative += perf_counter()-start
                reason = 'algorithm_error'; error = f'{type(exc).__name__}: {exc}'; break
            cumulative += elapsed
            row = dict(iteration=i, objective_per_hour=j, cumulative_time_s=cumulative,
                       iteration_time_s=elapsed, within_budget=cumulative<=budget,
                       converged=bool(step['converged']), **freq_cols(env, f_np))
            row.update({k:step[k] for k in ('delta_U','delta_L','design_change_veh_s','gradient_norm','clip_scale')})
            history.append(row)
            first_conv = row['within_budget'] and row['converged'] and not first_convergence_seen
            if print_every and (i%print_every==0 or first_conv or not row['within_budget']):
                print(f'  Proposed i={i} J={j:.6f} t={cumulative:.3f}s', flush=True)
            if first_conv:
                first_convergence_seen = True
                print(f'  First convergence at {cumulative:.3f}s; continuing to budget {budget:g}s.', flush=True)
            if checkpoint is not None and (i+1)%10==0: checkpoint(history)
            if not row['within_budget']: reason='time_limit'; break
            f = step['f_next'].detach(); logp = term['logp'].detach()
            i += 1
            del step, term
    except KeyboardInterrupt:
        reason='interrupted'; error='KeyboardInterrupt'
    finally:
        if checkpoint is not None: checkpoint(history)
    return dict(history=history, summary=dict(stop_reason=reason, error=error,
                optimization_time_s=cumulative))
