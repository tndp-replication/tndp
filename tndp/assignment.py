"""Nested ILD assignment: differentiable fixed depth, traces and tolerance stopping.

The fixed-depth path avoids per-iteration CPU transfers and stopping checks.
Trace and tolerance modes share its cost, flow and log-domain update kernels.
"""
import math
from time import perf_counter
from typing import Sequence
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from .ops import group_sum, group_log_normalize, ild_update, group_cost_gaps, relative_path_gap
from .diagnostics import synchronize
from .costs import FrequencyCosts

def section_weighted_cost(data, pi, psi):
    return group_sum(pi * psi, data['strategy_section'], data['n_section'])


def path_cost_from_sections(data, u):
    return group_sum(u[data['path_section']], data['path_index'], data['n_path'])


def path_flows(data, logp):
    """Map log path proportions to path and section flows (pax/s)."""
    p = logp.exp()
    v = data['q'] * p
    x = group_sum(v[data['path_index']], data['path_section'], data['n_section'])
    return p, v, x


def initial_logp(data):
    """Algorithm 5: uniform by OD; no toy illustration bias."""
    return group_log_normalize(data['p0'].log(), data['path_od'], data['n_OD'])


def lower_assignment(data, model, x, logpi0, eta_L, T_L, *, observer=None,
                     section_cost_evaluator=None):
    """Algorithm 2: T_L updates, followed by terminal cost evaluation.

    Optional observer(pi, psi) records each evaluated state. An optional
    section_cost_evaluator(pi, psi) computes section costs at every evaluated
    state and may record residuals. Its terminal return replaces the default
    weighted section cost. This preserves the preliminary experiment's
    minimum-plus-gap aggregation without a redundant terminal reduction.
    Neither hook is enabled in the differentiable optimization path.
    """
    logpi = logpi0
    for _ in range(T_L):
        if observer is None and section_cost_evaluator is None:
            psi = model.strategy_cost(x, logpi.exp())
        else:
            pi = logpi.exp()
            psi = model.strategy_cost(x, pi)
            if section_cost_evaluator is not None:
                section_cost_evaluator(pi, psi)
            if observer is not None:
                observer(pi, psi)
        logpi = ild_update(logpi, psi, data['strategy_section'], data['n_section'], eta_L)
    pi = logpi.exp()
    psi = model.strategy_cost(x, pi)
    if section_cost_evaluator is not None:
        u = section_cost_evaluator(pi, psi)
    if observer is not None:
        observer(pi, psi)
    if section_cost_evaluator is None:
        u = section_weighted_cost(data, pi, psi)
    return pi, psi, u


def differentiable_assignment(data, f, logp0, eta_U, T_U, eta_L, T_L,
                              *, checkpoint_lower=False, logpi0=None,
                              record_lower_residuals=False):
    """Algorithm 1: T_U updates + one final lower call at p^{T_U}.

    f must remain connected to autograd. logp0 is the supplied initial state;
    it is treated as fixed in a single design-gradient evaluation. Each lower
    call starts from uniform pi0, including the terminal objective evaluation.
    Returns terminal tensors without detaching (the caller owns the graph).
    The sensitivity experiment supplies a precomputed logpi0 and
    requests detached terminal residuals per lower call. Its result contains
    only the path tensors and residual list needed by the path objective.
    """
    model = FrequencyCosts(data, f)
    if logpi0 is None:
        logpi0 = group_log_normalize(data['pi0'].log(), data['strategy_section'], data['n_section'])
    logp = logp0
    residuals = [] if record_lower_residuals else None

    def lower_at(x):
        if checkpoint_lower and torch.is_grad_enabled():
            # Explicit frequency input: recompute the exact frequency-dependent
            # map inside checkpoint, without retaining internal lower traces.
            def call(x_arg, f_arg):
                return lower_assignment(data, FrequencyCosts(data, f_arg), x_arg,
                                        logpi0, eta_L, T_L)
            return checkpoint(call, x, f, use_reentrant=False)
        return lower_assignment(data, model, x, logpi0, eta_L, T_L)

    for t in range(T_U + 1):
        p, v, x = path_flows(data, logp)
        pi, psi, u = lower_at(x)
        if record_lower_residuals:
            with torch.no_grad():
                _, residual = model.section_cost_and_residual(pi.detach(), psi.detach())
            residuals.append(residual)
        c = path_cost_from_sections(data, u)
        if t < T_U:
            logp = ild_update(logp, c, data['path_od'], data['n_OD'], eta_U)
    if record_lower_residuals:
        return dict(logp=logp, p=p, v=v, c=c, lower_residuals=residuals)
    chi = x[data['strategy_section']] * pi
    return dict(logp=logp, p=p, v=v, x=x, pi=pi, chi=chi, psi=psi, u=u, c=c)


@torch.no_grad()
def run_upper_trace(data, f, eta_u, t_u, eta_l, t_l, logp0):
    """Run nested ILD and record every upper iterate.

    At each upper iterate t, the path costs c^t are computed from the current
    path shares p^t and the associated lower-level equilibrium response.
    """
    model = FrequencyCosts(data, f)
    logpi0 = group_log_normalize(data['pi0'].log(), data['strategy_section'], data['n_section'])
    logp = logp0.clone()

    path_p = []
    path_c = []
    lower_residual = []
    upper_residual = []
    terminal = None

    for t in range(t_u + 1):
        p, v, x = path_flows(data, logp)

        # Lower-level fixed-depth ILD for this x.
        pi, psi, u = lower_assignment(data, model, x, logpi0.clone(), eta_l, t_l)
        c = path_cost_from_sections(data, u)
        _, gaps = group_cost_gaps(pi, psi, data['strategy_section'], data['n_section'])
        delta_l = gaps.max().item()

        path_p.append(p.detach().cpu().numpy())
        path_c.append(c.detach().cpu().numpy())
        lower_residual.append(delta_l)
        upper_residual.append(relative_path_gap(p, c, data['path_od'], data['n_OD']).item())
        terminal = {
            'p': p.detach(), 'v': v.detach(), 'x': x.detach(), 'c': c.detach(),
            'logpi0': logpi0.detach(), 'pi': pi.detach(), 'psi': psi.detach(),
        }

        if t < t_u:
            logp = ild_update(logp, c, data['path_od'], data['n_OD'], eta_u)

    return {
        'p': np.stack(path_p, axis=0),
        'c': np.stack(path_c, axis=0),
        'delta_l': np.asarray(lower_residual, dtype=float),
        'delta_u': np.asarray(upper_residual, dtype=float),
        'terminal': terminal,
        'logp_final': logp.detach(),
    }


@torch.no_grad()
def run_lower_trace(data, f, x, section_id: int, strategy_ids: Sequence[int], eta_l, t_l, logpi0):
    model = FrequencyCosts(data, f)
    logpi = logpi0.clone()
    pis = []
    psis = []
    residuals = []

    def record(pi, psi):
        pis.append(pi.detach().cpu().numpy())
        psis.append(psi.detach().cpu().numpy())
        _, gaps = group_cost_gaps(pi, psi, data['strategy_section'], data['n_section'])
        residuals.append(gaps.max().item())

    lower_assignment(data, model, x, logpi, eta_l, t_l, observer=record)

    return {
        'pi': np.stack(pis, axis=0),
        'psi': np.stack(psis, axis=0),
        'delta_l': np.asarray(residuals, dtype=float),
        'section_id': int(section_id),
        'strategy_ids': tuple(int(k) for k in strategy_ids),
    }


@torch.no_grad()
def run_nested_residual_trace(data, headway, eta_l, t_l, t_u, eta_u):
    """Fixed-frequency residual study: exactly t_u lower calls and upper updates.

    Record the lower residual at tau=0,...,t_l for each call. Unlike the
    objective/upper-trace driver, there is no extra terminal lower call.
    Use minimum-plus-gap section costs for the upper update;
    these are algebraically, but not necessarily bitwise, equivalent to
    weighted means. Time each lower call before transferring its residual
    trajectory to the CPU; upper updates are measured only in total run time.
    """
    if t_l < 1 or t_u < 1 or min(eta_l, eta_u, headway) <= 0:
        raise ValueError("Iterations, learning rates and headway must be positive")
    d = data
    device = d['device']
    f = torch.full_like(d['f0'], 1.0 / headway)
    # Python float check avoids precision issues at frequency bounds.
    if not d['cost'].f_min <= 1.0 / headway <= d['cost'].f_max:
        raise ValueError(f"Headway {headway} outside environment frequency bounds")
    synchronize(device)
    run_start = perf_counter()
    model = FrequencyCosts(d, f)
    p_group, pi_group = d['path_od'], d['strategy_section']
    pi0 = group_log_normalize(d['pi0'].log(), pi_group, d['n_section'])
    logp = initial_logp(d)
    trajectories = []
    lower_times = []
    for t in range(t_u):
        _, _, x = path_flows(d, logp)
        logpi = pi0.clone()
        residuals = []

        def record_section_cost(pi, psi):
            u, residual = model.section_cost_and_residual(pi, psi)
            residuals.append(residual)
            return u

        synchronize(device)
        lower_start = perf_counter()
        _, _, u = lower_assignment(d, model, x, logpi, eta_l, t_l,
                                   section_cost_evaluator=record_section_cost)
        synchronize(device)
        lower_times.append(perf_counter() - lower_start)
        trajectory = torch.stack(residuals).cpu().double().numpy()
        if not np.isfinite(trajectory).all() or not torch.isfinite(u).all().item():
            raise FloatingPointError(f"Non-finite costs/residuals at t={t}, "
                                     f"headway={headway}, eta_L={eta_l}")
        trajectories.append(trajectory)
        path_cost = path_cost_from_sections(d, u)
        logp = ild_update(logp, path_cost, p_group, d['n_OD'], eta_u)
    synchronize(device)
    elapsed = perf_counter() - run_start
    return np.stack(trajectories), np.asarray(lower_times), elapsed


@torch.no_grad()
def run_tolerance_assignment(data, f, eta_u, eta_l, logp0, tol_u, tol_l,
                             max_t_u, max_t_l, time_limit_s=None):
    """Count actual updates; evaluate states at t=0,...,max_t_u inclusive.

    Every lower call starts from the same pi0. Do not update p unless the
    current lower solve meets tol_l. No dense matrices, no autograd graph,
    no per-choice CPU copies and no disk I/O inside the timed solver.
    A failed run retains its last evaluated state and explicit status.
    """
    synchronize(f.device)
    start = perf_counter()
    model = FrequencyCosts(data, f)
    po, ss = data['path_od'], data['strategy_section']
    W, S = data['n_OD'], data['n_section']
    logpi0 = group_log_normalize(data['pi0'].log(), ss, S)
    logp = logp0.clone()
    history = []
    total_lower_updates = 0
    total_lower_evaluations = 0
    status = 'running'
    terminal = None
    for t in range(max_t_u + 1):
        p, v, x = path_flows(data, logp)
        logpi = logpi0.clone()
        for tau in range(max_t_l + 1):
            pi = logpi.exp()
            psi = model.strategy_cost(x, pi)
            psi_min, gaps = group_cost_gaps(pi, psi, ss, S)
            delta_l = gaps.max().item()
            total_lower_evaluations += 1
            if not math.isfinite(delta_l):
                status = 'numerical_error'
                break
            if delta_l < tol_l:
                break
            if time_limit_s is not None and perf_counter() - start >= time_limit_s:
                status = 'time_limit'
                break
            if tau == max_t_l:
                status = 'lower_iteration_limit'
                break
            logpi = ild_update(logpi, psi, ss, S, eta_l)
            total_lower_updates += 1

        # Same weighted section/path costs as the fixed-depth implementation.
        u = section_weighted_cost(data, pi, psi)
        c = path_cost_from_sections(data, u)
        delta_u = relative_path_gap(p, c, po, W).item()
        if not math.isfinite(delta_u):
            status = 'numerical_error'
        synchronize(f.device)
        elapsed = perf_counter() - start
        if status == 'running':
            if delta_u < tol_u and delta_l < tol_l:
                status = 'converged'
            elif time_limit_s is not None and elapsed >= time_limit_s:
                status = 'time_limit'
            elif t == max_t_u:
                status = 'upper_iteration_limit'
        history.append(dict(t=t, T_L_t=tau, lower_cost_evaluations=tau+1,
                            cumulative_lower_updates=total_lower_updates,
                            cumulative_lower_cost_evaluations=total_lower_evaluations,
                            delta_U=delta_u, delta_L=delta_l,
                            lower_converged=int(delta_l < tol_l),
                            elapsed_s=elapsed, status=status))
        terminal = dict(p=p, v=v, x=x, c=c, u=u, pi=pi, psi=psi,
                        section_residual=gaps, u_min=psi_min)
        if status != 'running':
            break
        logp = ild_update(logp, c, po, W, eta_u)
    synchronize(f.device)
    solve_time = perf_counter() - start
    return dict(terminal=terminal, history=history, status=status,
                T_U_actual=t, T_L_final=tau, lower_calls=len(history),
                total_lower_updates=total_lower_updates,
                total_lower_cost_evaluations=total_lower_evaluations,
                solve_time_s=solve_time)

