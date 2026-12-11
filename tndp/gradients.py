"""Automatic differentiation of the finite-depth design-to-objective graph.

Returns the raw derivative and terminal assignment. Gradient clipping and
frequency projection belong to the design update.
"""
from __future__ import annotations
from time import perf_counter
import torch
import numpy as np
from .config import DesignParameters
from .assignment import differentiable_assignment
from .ops import group_sum, group_min

from .diagnostics import synchronize


def forward(data, f, logp0, params: DesignParameters, *,
            logpi0=None, path_objective=False):
    """Evaluate the design-to-objective graph.

    No projection, clipping, or warm-start update is done here.
    path_objective=True uses the Appendix B.2 path-wise reduction and
    requests one terminal lower residual per lower call; the default is
    the strategy-wise objective and full terminal assignment.
    """
    r = differentiable_assignment(data, f, logp0, params.eta_U, params.T_U,
                                  params.eta_L, params.T_L,
                                  checkpoint_lower=params.checkpoint_lower, logpi0=logpi0,
                                  record_lower_residuals=path_objective)
    # Appendix B.2 sums over paths; the other experiments sum over strategies.
    # The two reductions are algebraically equivalent but differ in roundoff.
    passenger_time = ((r['v'] * r['c']).sum() if path_objective
                      else (r['chi'] * r['psi']).sum())
    passenger_cost = data['cost'].theta * passenger_time
    operating_cost = (data['kappa'] * f).sum()
    r.update(total_generalized_travel_cost=passenger_time,
             passenger_cost_per_s=passenger_cost,
             operating_cost_per_s=operating_cost,
             objective_per_s=passenger_cost + operating_cost)
    return r


@torch.no_grad()
def equilibrium_diagnostics(data, r):
    """Same weighted upper gap and maximum section residual as nested_ILD."""
    p, c, pi, psi = (r[k] for k in ('p', 'c', 'pi', 'psi'))
    w, s = data['path_od'], data['strategy_section']
    cmin = group_min(c, w, data['n_OD'])
    psimin = group_min(psi, s, data['n_section'])
    den = (p * c).sum()
    du = (p * (c-cmin[w])).sum() / den
    dl = group_sum(pi*(psi-psimin[s]), s, data['n_section']).max()
    return du, dl


def evaluate_gradient(data, f, logp0, params: DesignParameters):
    """Raw AD gradient dJ/d f, with J in $/s and f in veh/s.

    Starts a fresh graph; both the supplied f and logp0 are detached from
    earlier design iterations. Returned tensors are detached. Timings cover
    forward+backward (synchronized on GPU), excluding I/O and design update.
    GPU peak is PyTorch allocated memory, both total and incremental; CPU
    peak RSS should be measured externally in a fresh worker for FD/AD tests.
    """
    synchronize(f.device)
    if f.is_cuda:
        baseline = torch.cuda.memory_allocated(f.device)
        torch.cuda.reset_peak_memory_stats(f.device)
    else:
        baseline = None
    start = perf_counter()
    with torch.enable_grad():
        f_leaf = f.detach().clone().requires_grad_(True)
        r = forward(data, f_leaf, logp0.detach(), params)
        (g,) = torch.autograd.grad(r['objective_per_s'], f_leaf)
    synchronize(f.device)
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(f.device) if f.is_cuda else None
    r = {k: v.detach() for k, v in r.items()}
    g = g.detach()
    if not bool(torch.isfinite(g).all().item()) or not bool(torch.isfinite(r['objective_per_s']).item()):
        raise FloatingPointError('Nonfinite objective or AD gradient; check rates, dtype, and cost settings.')
    return dict(gradient=g, terminal=r, gradient_time_s=elapsed,
                gpu_peak_allocated_mb=None if peak is None else peak/1e6,
                gpu_incremental_peak_mb=None if peak is None else max(0, peak-baseline)/1e6)


def gradient_metrics(ad,fd):
    a,b=np.asarray(ad,float),np.asarray(fd,float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float('nan'),float('nan')
    na,nb=np.linalg.norm(a),np.linalg.norm(b)
    return (float(np.linalg.norm(a-b)/nb) if nb>0 else float('nan'),
            float(np.clip(a@b/(na*nb),-1,1)) if na>0 and nb>0 else float('nan'))

