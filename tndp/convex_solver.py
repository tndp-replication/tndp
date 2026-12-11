"""Unified convex transit assignment.

Exact scaling, conic and small-network SLSQP backends, independent equilibrium
diagnostics and guarded numerical flow recovery. Each solve has its own
numerical configuration.
"""
from __future__ import annotations

import json
import warnings
from time import perf_counter

import numpy as np
from scipy import sparse

from .config import ConvexSolverConfig
from .costs import FixedFrequencyModel


# Exact variable and objective scaling
# --------------------------------------------------------------------

class ScaledProgram:
    """Exact nondimensionalization of the original convex program.

    p = v/q, y = chi/flow_scale, B = b/B0, O = o/C0.
    P(v,chi) = objective_scale * scaled_potential(p,y,B,O).
    The OD constraints become Sigma p = 1. All other matrices stay sparse.
    """
    def __init__(self, env, model):
        self.env, self.model = env, model
        cfg = model.cfg
        self.flow_scale = float(np.median(model.f) * cfg.B0)
        self.cost_scale = float(np.median(model.a))
        self.objective_scale = self.flow_scale * self.cost_scale
        if not np.isfinite(self.objective_scale) or self.objective_scale <= 0 or cfg.C0 <= 0:
            raise ValueError('Invalid positive scaling constants.')
        self.L = (env.Lambda @ sparse.diags(env.q / self.flow_scale)).tocsr()
        self.B = (sparse.diags(self.flow_scale / (model.fe * cfg.B0)) @ model.M).tocsr()
        self.O = (sparse.diags(self.flow_scale / (model.fe * cfg.C0)) @ model.N).tocsr()
        self.a = model.a / self.cost_scale
        self.cb2 = model.cb2 * cfg.B0**2 / self.objective_scale
        self.cbpow = model.cbpow * cfg.B0**model.pb / self.objective_scale
        self.copow = model.copow * cfg.C0**model.po / self.objective_scale

    def scaled_potential(self, y):
        b, o = self.B @ y, self.O @ y
        m = self.model
        return float(self.a @ y + self.cb2 @ b**2 + self.cbpow @ b**m.pb + self.copow @ o**m.po)

    def scaled_gradient(self, y):
        _, psi, _, _ = self.model.evaluate(self.flow_scale * y)
        return psi / self.cost_scale

    def metadata(self):
        return dict(flow_scale_pax_s=self.flow_scale, cost_scale_s=self.cost_scale,
                    objective_scale=self.objective_scale)


# Solver backends
# --------------------------------------------------------------------

def require_conic_solver(solver):
    """Check only the selected solver; the other package is optional."""
    try:
        import cvxpy as cp
        if solver == 'MOSEK':
            import mosek as backend
        elif solver == 'CLARABEL':
            import clarabel as backend
        else:
            raise ValueError(f'Unsupported conic solver: {solver}')
    except ImportError as exc:
        raise ImportError(f'Install the solver first: python -m pip install cvxpy {solver.lower()}') from exc
    if solver not in cp.installed_solvers():
        raise RuntimeError(f'{solver} is not available in this CVXPY installation.')
    return cp, backend


def solve_conic_once(env, model, sc, formulation, solver, options=None, *, config: ConvexSolverConfig | None = None):
    """Solve the same exact scaled conic formulation with either backend."""
    if config is None:
        config = ConvexSolverConfig()
    cp, backend = require_conic_solver(solver)
    if solver == 'MOSEK':
        params = dict(config.mosek_params if options is None else options)
        solve_options = {'mosek_params': params, 'accept_unknown': config.mosek_accept_unknown}
        # Preserve existing summary columns. MOSEK has no directly equivalent
        # separate absolute-gap parameter here; leave that column blank.
        metadata = dict(tol_gap_abs='',
                        tol_gap_rel=params.get('MSK_DPAR_INTPNT_CO_TOL_REL_GAP', ''),
                        tol_feas=params.get('MSK_DPAR_INTPNT_CO_TOL_PFEAS', ''),
                        max_iter=params.get('MSK_IPAR_INTPNT_MAX_ITERATIONS', ''))
        # Env.getversion is a static API (no license checkout needed).
        version = '.'.join(map(str, backend.Env.getversion()))
    else:
        solve_options = dict(config.solver_options if options is None else options)
        metadata = dict(solve_options)
        version = backend.__version__
    start = perf_counter()
    p = cp.Variable(env.n_path, nonneg=True, name='path_proportion')
    y = cp.Variable(env.n_strategy, nonneg=True, name='scaled_strategy_flow')
    b = cp.Variable(env.n_segment, nonneg=True, name='scaled_boarding_load')
    o = cp.Variable(env.n_segment, nonneg=True, name='scaled_onboard_load')
    constraints = [env.Sigma @ p == np.ones(env.n_OD),
                   env.Gamma @ y == sc.L @ p,
                   b == sc.B @ y, o == sc.O @ y]
    obj = sc.a @ y
    if np.any(sc.cb2):
        obj += cp.sum_squares(cp.multiply(np.sqrt(sc.cb2), b))

    def power_term(z, coeff, exponent):
        # Exclude zero-coefficient terms, which otherwise introduce unnecessary
        # epigraph variables and unconstrained cone directions.
        idx = np.flatnonzero(coeff > 0)
        if len(idx) == 0:
            return 0.0
        if exponent < 1:
            raise ValueError('Expected convex powers >= 1.')
        if exponent == 1:
            return coeff[idx] @ z[idx]
        if exponent == 2:
            return cp.sum_squares(cp.multiply(np.sqrt(coeff[idx]), z[idx]))
        if formulation == 'power_cone':
            epigraph = cp.Variable(len(idx), name='power_epigraph')
            # e^(1/exponent)*1^(1-1/exponent) >= |z|, hence e >= z^exponent.
            constraints.append(cp.PowCone3D(epigraph, np.ones(len(idx)), z[idx],
                                            alpha=np.full(len(idx), 1.0/exponent)))
            return coeff[idx] @ epigraph
        return coeff[idx] @ cp.power(z[idx], exponent)

    obj += power_term(b, sc.cbpow, model.pb)
    obj += power_term(o, sc.copow, model.po)
    problem = cp.Problem(cp.Minimize(obj), constraints)
    if not problem.is_dcp():
        raise ValueError('Cost parameters do not define a DCP-compatible convex potential.')
    construction_s = perf_counter() - start
    start_solve = perf_counter()
    try:
        problem.solve(solver=solver, verbose=config.verbose, warm_start=False, **solve_options)
    except cp.error.SolverError as exc:
        raise RuntimeError(f'{solver} solve failed: {exc}') from exc
    except Exception as exc:
        # MOSEK errors include license, optimizer and interface errors.
        if solver == 'MOSEK' and isinstance(exc, backend.Error):
            raise RuntimeError(f'MOSEK solve failed: {exc}') from exc
        raise
    solve_wall_s = perf_counter() - start_solve
    status = str(problem.status)
    stats = problem.solver_stats
    if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or p.value is None or y.value is None:
        raise RuntimeError(f'{solver} failed to return an optimal candidate: {status}.')
    info = dict(solver=solver, solver_status=status, formulation=formulation,
                cvxpy_version=cp.__version__, clarabel_version=version if solver == 'CLARABEL' else '',
                solver_objective=float(problem.value) * sc.objective_scale,
                scaled_solver_objective=float(problem.value),
                solver_iterations=stats.num_iters, problem_construction_s=construction_s,
                solve_wall_s=solve_wall_s, solver_time_s=stats.solve_time,
                cvxpy_compilation_s=problem.compilation_time,
                **sc.metadata(), **metadata)
    if solver == 'MOSEK':
        info.update(mosek_version=version, mosek_params=json.dumps(params))
    return env.q * np.asarray(p.value).ravel(), sc.flow_scale * np.asarray(y.value).ravel(), info


def solve_clarabel_once(env, model, sc, formulation, options=None, *, config: ConvexSolverConfig | None = None):
    if config is None:
        config = ConvexSolverConfig()
    return solve_conic_once(env, model, sc, formulation, 'CLARABEL', options, config=config)


def solve_slsqp(env, model, sc, *, config: ConvexSolverConfig | None = None):
    """Independent smooth convex solve with analytic gradient (small cases only)."""
    if config is None:
        config = ConvexSolverConfig()
    from scipy.optimize import minimize, LinearConstraint
    import scipy
    R, K = env.n_path, env.n_strategy
    if R + K > config.slsqp_max_variables:
        raise ValueError('SLSQP uses dense matrices and is disabled on large networks.')
    start = perf_counter()
    A = sparse.bmat([[env.Sigma, None], [-sc.L, env.Gamma]], format='csr').toarray()
    rhs = np.r_[np.ones(env.n_OD), np.zeros(env.n_section)]
    p0 = np.asarray(env.p0, dtype=float)
    y0 = (env.Lambda @ (env.q * p0))[env.strategy_section] * env.pi0 / sc.flow_scale
    initial = np.r_[p0, y0]
    def fun(z):
        return sc.scaled_potential(z[R:])
    def jac(z):
        return np.r_[np.zeros(R), sc.scaled_gradient(z[R:])]
    construction_s = perf_counter()-start
    start = perf_counter()
    res = minimize(fun, initial, jac=jac, method='SLSQP',
                   bounds=[(0, None)]*(R+K), constraints=[LinearConstraint(A, rhs, rhs)],
                   options=config.slsqp_options)
    elapsed = perf_counter()-start
    if not np.isfinite(res.x).all():
        raise RuntimeError(f'SLSQP returned nonfinite variables: {res.message}')
    info = dict(solver='SLSQP', solver_status='optimal' if res.success else 'optimal_inaccurate',
                formulation='scaled_smooth', scipy_version=scipy.__version__,
                solver_message=str(res.message), solver_objective=float(res.fun)*sc.objective_scale,
                scaled_solver_objective=float(res.fun), solver_iterations=res.nit,
                problem_construction_s=construction_s, solve_wall_s=elapsed,
                solver_time_s=elapsed, cvxpy_compilation_s=0., **sc.metadata(),
                ftol=config.slsqp_options['ftol'], maxiter=config.slsqp_options['maxiter'])
    return env.q * res.x[:R], sc.flow_scale * res.x[R:], info


# Independent equilibrium and feasibility diagnostics
# --------------------------------------------------------------------

def max_abs(values):
    return float(np.max(np.abs(values), initial=0.0))


def postprocess(env, model, v_raw, chi_raw, *, config: ConvexSolverConfig | None = None):
    """Independent cost and feasibility check using the original model.

    Exactly zero-flow sections admit any cheapest-strategy completion.
    No positive flow is removed here. Only tiny negative roundoff is clipped,
    after checking it. Numerical flow recovery is a separate guarded step.
    """
    if config is None:
        config = ConvexSolverConfig()
    v_raw = np.asarray(v_raw, dtype=float).ravel()
    chi_raw = np.asarray(chi_raw, dtype=float).ravel()
    if v_raw.shape != (env.n_path,) or chi_raw.shape != (env.n_strategy,) or not (
            np.isfinite(v_raw).all() and np.isfinite(chi_raw).all()):
        raise FloatingPointError('Invalid solver flow vectors.')
    min_v, min_chi = float(v_raw.min()), float(chi_raw.min())
    if min(min_v, min_chi) < -config.negative_flow_tol_pax_s:
        raise FloatingPointError(f'Solver returned materially negative flows: {min_v}, {min_chi}.')
    raw_od_error = max_abs(env.Sigma @ v_raw - env.d)
    raw_section_error = max_abs(env.Gamma @ chi_raw - env.Lambda @ v_raw)
    v, chi = np.maximum(v_raw, 0), np.maximum(chi_raw, 0)
    potential, psi, vb, vo = model.evaluate(chi)
    x = np.asarray(env.Lambda @ v).ravel()
    chi_sum = np.asarray(env.Gamma @ chi).ravel()
    w, s = env.path_od, env.strategy_section
    p = v / env.q  # OD demands are strictly positive by construction
    pi = np.full(env.n_strategy, np.nan)
    np.divide(chi, chi_sum[s], out=pi, where=chi_sum[s] > 0)

    # Equilibrium section costs are the minimum across ALL strategies,
    # including unused alternatives. This also defines costs at x_s=0.
    u = np.full(env.n_section, np.inf)
    np.minimum.at(u, s, psi)
    c = np.asarray(env.Lambda.T @ u).ravel()
    zero = (x == 0) & (chi_sum == 0)
    if np.any(zero):
        k = np.arange(env.n_strategy)
        cheapest = np.full(env.n_section, env.n_strategy, dtype=int)
        np.minimum.at(cheapest, s, np.where(psi == u[s], k, env.n_strategy))
        pi[zero[s]] = 0.
        pi[cheapest[zero]] = 1.
    # Independently compute the ILD-style weighted section/path costs.
    positive = chi_sum > 0
    lower_gap = np.zeros(env.n_section)
    np.add.at(lower_gap, s, np.nan_to_num(pi, nan=0.0) * (psi - u[s]))
    u_weighted = u + lower_gap
    c_weighted = np.asarray(env.Lambda.T @ u_weighted).ravel()

    def upper_gap(cost):
        minimum = np.full(env.n_OD, np.inf)
        np.minimum.at(minimum, w, cost)
        excess = np.bincount(w, weights=p * (cost - minimum[w]), minlength=env.n_OD)
        denominator = float(p @ cost)
        return float(excess.sum() / denominator) if denominator > 0 else 0., float(excess.max())

    delta_u, max_od_excess = upper_gap(c)
    # Linear minimization over the joint feasible set: choose the cheapest
    # strategy in each section and the cheapest path for each OD. Convexity
    # gives P(chi)-P* <= <psi,chi> - sum_w d_w min_r c_r for feasible flows.
    od_min = np.full(env.n_OD, np.inf)
    np.minimum.at(od_min, w, c)
    linear_min = float(env.d @ od_min)
    fw_gap = float(chi @ psi) - linear_min
    fw_relative = fw_gap / max(abs(potential), np.finfo(float).tiny)
    delta_u_weighted, _ = upper_gap(c_weighted)
    active = chi_sum * 3600 >= config.active_section_threshold_pax_h
    delta_l = float(lower_gap[positive].max(initial=0.0))
    delta_l_active = float(lower_gap[active].max(initial=0.0))
    lower_weighted = float(chi @ (psi - u[s]) / chi.sum()) if chi.sum() > 0 else 0.
    od_error = max_abs(env.Sigma @ v - env.d)
    section_error = max_abs(chi_sum - x)
    if max(od_error, section_error) > config.feasibility_warning_tol_pax_s:
        warnings.warn('Flow conservation residual exceeds the configured diagnostic tolerance.', RuntimeWarning)
    passenger_time = float(chi @ psi)  # pax*s/s, total generalized passenger time rate
    passenger_cost = float(env.cost.theta * passenger_time)
    operating_cost = float(env.kappa @ model.f)
    result = dict(v=v, chi=chi, x=x, chi_sum=chi_sum, p=p, pi=pi, c=c,
                  c_weighted=c_weighted, psi=psi, u=u, u_weighted=u_weighted,
                  vb=vb, vo=vo, lower_gap=lower_gap)
    info = dict(potential=potential, potential_function_value=potential,
                 total_generalized_travel_cost=passenger_time,
                 fw_gap=fw_gap, fw_gap_relative=fw_relative,
                linearized_minimum=linear_min, potential_lower_bound=potential-fw_gap,
                delta_U=delta_u_weighted, delta_U_minimum=delta_u,
                delta_U_weighted=delta_u_weighted,
                max_OD_excess_cost_s=max_od_excess, delta_L=delta_l,
                delta_L_active=delta_l_active, delta_L_flow_weighted_s=lower_weighted,
                active_section_threshold_pax_h=config.active_section_threshold_pax_h,
                positive_sections=int(positive.sum()), active_sections=int(active.sum()),
                missing_positive_sections=int(((x > 0) & ~positive).sum()),
                max_OD_flow_error_raw_pax_s=raw_od_error,
                max_section_flow_error_raw_pax_s=raw_section_error,
                max_OD_flow_error_pax_s=od_error,
                max_section_flow_error_pax_s=section_error,
                min_raw_path_flow_pax_s=min_v, min_raw_strategy_flow_pax_s=min_chi,
                passenger_cost_per_s=passenger_cost, operating_cost_per_s=operating_cost,
                objective_per_s=passenger_cost + operating_cost,
                objective_per_hour=3600 * (passenger_cost + operating_cost),
                total_passenger_time_per_hour=3600 * passenger_time)
    return result, info


def accuracy_check(diag, *, config: ConvexSolverConfig | None = None):
    """Use the original units/model, not conic status alone.

    At tiny positive section flows, normalizing strategy shares can amplify
    roundoff. Keep the all-positive-section gap in CSV; check active sections
    separately and require a global flow-weighted optimality certificate too.
    """
    if config is None:
        config = ConvexSolverConfig()
    feas = max(diag['max_OD_flow_error_pax_s'], diag['max_section_flow_error_pax_s'])
    ratios = [feas / config.reference_feas_pax_s,
              abs(diag['delta_U_minimum']) / config.reference_upper_gap,
              diag['delta_L_active'] / config.reference_lower_active_gap_s,
              abs(diag['fw_gap_relative']) / config.reference_fw_rel_gap]
    score = float(max(ratios)) if np.all(np.isfinite(ratios)) else float("inf")
    return bool(score <= 1.), score


def benchmark_check(diag, *, config: ConvexSolverConfig | None = None):
    """Same weighted upper gap and maximum lower residual as nested ILD.

    Exactly zero-flow sections admit a cheapest-strategy completion; every
    strictly positive-flow section is checked, including tiny positive flows.
    No active-flow cutoff is used for benchmark acceptance.
    """
    if config is None:
        config = ConvexSolverConfig()
    feas = max(diag['max_OD_flow_error_pax_s'], diag['max_section_flow_error_pax_s'])
    du, dl = diag['delta_U_weighted'], diag['delta_L']
    ratios = [abs(du)/config.tol_u, dl/config.tol_l, feas/config.benchmark_flow_feas_tol]
    score = float(max(ratios)) if np.all(np.isfinite(ratios)) else float('inf')
    return bool(np.isfinite(score) and 0 <= du < config.tol_u and 0 <= dl < config.tol_l
                and feas <= config.benchmark_flow_feas_tol
                and diag['missing_positive_sections'] == 0), score


def cheapest_strategies(env, result):
    """One minimum-cost strategy per section; ties use the smallest ID."""
    sec = np.asarray(env.strategy_section)
    k = np.arange(env.n_strategy)
    best = np.full(env.n_section, env.n_strategy, dtype=int)
    np.minimum.at(best, sec, np.where(result['psi'] == result['u'][sec], k, env.n_strategy))
    if np.any(best == env.n_strategy):
        raise FloatingPointError('Section without a finite minimum-cost strategy.')
    return best


# Guarded numerical recovery
# --------------------------------------------------------------------

def recover_numerical_flows(env, model, v_raw, chi_raw, original, diag, *, config: ConvexSolverConfig | None = None):
    """Normalize OD and section conservation, then repair tiny Wardrop errors.

    All positive-flow sections remain in the residual. Normalization changes
    path and strategy flows only under explicit perturbation safeguards.
    A separate absolute L1 budget limits cheapest-strategy redistribution.
    The final FW gap is checked on the restored feasible candidate, rather
    than compared monotonically with a gap from a potentially infeasible one.
    No ILD, no second convex solve, and no flow cutoff are used.
    """
    if config is None:
        config = ConvexSolverConfig()
    start = perf_counter()
    sec = np.asarray(env.strategy_section)
    od = np.asarray(env.path_od)
    demand = np.asarray(env.d, dtype=float)
    total_demand = float(demand.sum())
    raw_feas = max(diag[k] for k in ('max_OD_flow_error_pax_s', 'max_section_flow_error_pax_s',
                                    'max_OD_flow_error_raw_pax_s', 'max_section_flow_error_raw_pax_s'))
    bad = np.flatnonzero((original['lower_gap'] >= config.tol_l) |
                        ((original['x'] > 0) & (original['chi_sum'] == 0)))
    meta = dict(recovery_applied=False, recovery_status='not_needed',
                recovery_sections=0, recovery_section_ids='[]',
                recovery_candidate_sections=int(bad.size),
                recovery_candidate_section_ids=json.dumps((bad+1).tolist()),
                recovery_flow_budget_pax_s=config.recovery_max_wardrop_l1_pax_s,
                recovery_candidate_l1_pax_s=0.,
                recovery_l1_pax_s=0., recovery_max_change_pax_s=0.,
                recovery_potential_change=0., recovery_time_s=0.,
                recovery_raw_feas_pax_s=raw_feas,
                recovery_raw_feas_limit_pax_s=config.recovery_max_raw_feas_pax_s,
                recovery_projection_rel_l1_limit=config.recovery_max_projection_rel_l1,
                recovery_projection_path_l1_pax_s=0.,
                recovery_projection_strategy_l1_pax_s=0.,
                recovery_projection_rel_l1=0., recovery_missing_sections_filled=0,
                recovery_wardrop_l1_pax_s=0., recovery_wardrop_rounds=0,
                recovery_final_path_l1_pax_s=0., recovery_final_strategy_l1_pax_s=0.,
                recovery_fw_rel_gap_limit=config.recovery_max_fw_rel_gap,
                recovery_potential_rel_change_limit=config.recovery_max_rel_potential_change,
                recovery_candidate_delta_U='', recovery_candidate_delta_L='',
                recovery_candidate_fw_rel_gap='', recovery_candidate_feas_pax_s='',
                recovery_candidate_potential_change='', recovery_reject_reason='')
    def finish(result, diagnostics, status, reason=''):
        meta.update(recovery_status=status, recovery_reject_reason=reason,
                    recovery_time_s=perf_counter()-start)
        return result, diagnostics, meta
    if not config.recover_numerical_flows:
        return finish(original, diag, 'disabled')
    if not np.isfinite(total_demand) or total_demand <= 0:
        return finish(original, diag, 'rejected_raw_infeasible', 'nonpositive demand')
    if not np.isfinite(raw_feas) or raw_feas > config.recovery_max_raw_feas_pax_s:
        return finish(original, diag, 'rejected_raw_infeasible', 'raw feasibility exceeds recovery limit')
    # Only avoid projection when conservation already holds at roundoff scale.
    roundoff = 64*np.finfo(float).eps*max(1., float(demand.max()), float(original['x'].max()))
    if raw_feas <= roundoff and not bad.size and not np.any(v_raw < 0) and not np.any(chi_raw < 0):
        return finish(original, diag, 'not_needed')
    # 1. Restore every OD total, preserving relative path proportions.
    v = original['v'].copy()
    od_sum = np.asarray(env.Sigma @ v).ravel()
    if np.any(od_sum <= 0) or not np.isfinite(od_sum).all():
        return finish(original, diag, 'rejected_projection', 'positive-demand OD has no path flow')
    v *= (demand / od_sum)[od]
    x = np.asarray(env.Lambda @ v).ravel()
    # 2. Restore every section total, preserving proportions where defined.
    chi = original['chi'].copy()
    old_sum = original['chi_sum']
    factor = np.zeros(env.n_section)
    np.divide(x, old_sum, out=factor, where=old_sum > 0)
    chi *= factor[sec]
    missing = (x > 0) & (old_sum == 0)
    if np.any(missing):
        chi[cheapest_strategies(env, original)[missing]] = x[missing]
    path_l1 = float(np.abs(v - v_raw).sum())
    strategy_l1 = float(np.abs(chi - chi_raw).sum())
    projection_rel = (path_l1 + strategy_l1) / total_demand
    meta.update(recovery_projection_path_l1_pax_s=path_l1,
                recovery_projection_strategy_l1_pax_s=strategy_l1,
                recovery_projection_rel_l1=projection_rel,
                recovery_missing_sections_filled=int(missing.sum()),
                recovery_candidate_l1_pax_s=strategy_l1)
    if not np.isfinite(projection_rel) or projection_rel > config.recovery_max_projection_rel_l1:
        return finish(original, diag, 'rejected_projection', 'projection L1 budget exceeded')
    candidate, corrected = postprocess(env, model, v, chi, config=config)
    # 3. Reassign only violating sections, subject to a small cumulative
    # L1 budget. Re-evaluate the whole network after every correction.
    touched = set(np.flatnonzero(missing).tolist())
    spent = 0.
    for _ in range(config.recovery_max_wardrop_rounds):
        bad_now = np.flatnonzero((candidate['lower_gap'] >= config.tol_l) & (candidate['x'] > 0))
        if not bad_now.size:
            break
        next_chi = chi.copy()
        next_chi[np.isin(sec, bad_now)] = 0.
        next_chi[cheapest_strategies(env, candidate)[bad_now]] = x[bad_now]
        spent += float(np.abs(next_chi - chi).sum())
        touched.update(bad_now.tolist())
        meta.update(recovery_wardrop_l1_pax_s=spent,
                    recovery_wardrop_rounds=meta['recovery_wardrop_rounds']+1,
                    recovery_candidate_sections=len(touched),
                    recovery_candidate_section_ids=json.dumps([i+1 for i in sorted(touched)]),
                    recovery_candidate_l1_pax_s=float(np.abs(next_chi - chi_raw).sum()))
        if not np.isfinite(spent) or spent > config.recovery_max_wardrop_l1_pax_s:
            return finish(original, diag, 'rejected_perturbation_budget', 'Wardrop redistribution L1 budget exceeded')
        chi = next_chi
        candidate, corrected = postprocess(env, model, v, chi, config=config)
    # 4. Check the actual restored flows and costs, not original feasibility.
    final_feas = max(corrected['max_OD_flow_error_pax_s'], corrected['max_section_flow_error_pax_s'])
    potential_change = corrected['potential'] - diag['potential']
    objective_allowance = config.recovery_max_rel_potential_change * max(abs(diag['potential']), 1.)
    meta.update(recovery_candidate_delta_U=corrected['delta_U'],
                recovery_candidate_delta_L=corrected['delta_L'],
                recovery_candidate_fw_rel_gap=corrected['fw_gap_relative'],
                recovery_candidate_feas_pax_s=final_feas,
                recovery_candidate_potential_change=potential_change)
    passed, _ = benchmark_check(corrected, config=config)
    ref_before, _ = accuracy_check(diag, config=config)
    ref_after, _ = accuracy_check(corrected, config=config)
    reasons = []
    if not passed:
        reasons.append('final benchmark check failed')
    # The projection should satisfy conservation to floating-point accuracy;
    # reject rather than certify an FW gap on a materially infeasible vector.
    if final_feas > roundoff:
        reasons.append('final projection is not feasible to roundoff')
    if config.accuracy_mode == "reference" and ref_before and not ref_after:
        reasons.append('previous reference check lost')
    if not np.isfinite(potential_change) or abs(potential_change) > objective_allowance:
        reasons.append('potential change exceeds budget')
    if not np.isfinite(corrected['fw_gap_relative']) or abs(corrected['fw_gap_relative']) > config.recovery_max_fw_rel_gap:
        reasons.append('final FW gap exceeds recovery limit')
    if reasons:
        return finish(original, diag, 'rejected_recheck', '; '.join(reasons))
    # Report pre-recovery diagnostics separately from accepted flows.
    # Final acceptance uses the non-raw fields only.
    for name in ('max_OD_flow_error_raw_pax_s', 'max_section_flow_error_raw_pax_s',
                 'min_raw_path_flow_pax_s', 'min_raw_strategy_flow_pax_s'):
        corrected[name] = diag[name]
    change_v = v - v_raw
    change_chi = chi - chi_raw
    meta.update(recovery_applied=True, recovery_sections=len(touched),
                recovery_section_ids=json.dumps([i+1 for i in sorted(touched)]),
                recovery_candidate_sections=len(touched),
                recovery_candidate_section_ids=json.dumps([i+1 for i in sorted(touched)]),
                recovery_candidate_l1_pax_s=float(np.abs(change_chi).sum()),
                recovery_l1_pax_s=float(np.abs(change_chi).sum()),
                recovery_max_change_pax_s=max(max_abs(change_v), max_abs(change_chi)),
                recovery_final_path_l1_pax_s=float(np.abs(change_v).sum()),
                recovery_final_strategy_l1_pax_s=float(np.abs(change_chi).sum()),
                recovery_potential_change=potential_change)
    return finish(candidate, corrected, 'accepted')


# Single-solve orchestration
# --------------------------------------------------------------------

def solve_convex(env, model, *, config: ConvexSolverConfig | None = None):
    """One solver call, followed by independently checked numerical recovery."""
    if config is None:
        config = ConvexSolverConfig()
    start = perf_counter()
    sc = ScaledProgram(env, model)
    scaling_s = perf_counter()-start
    if config.accuracy_mode not in ('benchmark', 'reference'):
        raise ValueError('ACCURACY_MODE must be benchmark or reference.')
    if not all(np.isfinite(x) and x > 0 for x in (config.tol_u, config.tol_l, config.benchmark_flow_feas_tol)):
        raise ValueError('Tolerances must be positive and finite.')
    if config.solver.upper() == 'SLSQP':
        v, chi, info = solve_slsqp(env, model, sc, config=config)
    elif config.solver.upper() in ('CLARABEL', 'MOSEK'):
        if config.power_formulation not in ('atoms', 'power_cone'):
            raise ValueError('Select one formulation: atoms or power_cone.')
        solver = config.solver.upper()
        if solver == 'CLARABEL':
            options = config.solver_options
            gap_tol = options.get('tol_gap_rel', 'default')
        else:
            options = config.mosek_params
            gap_tol = options.get('MSK_DPAR_INTPNT_CO_TOL_REL_GAP', 'default')
        print(f'  {solver}: {config.power_formulation}, gap tolerance={gap_tol}', flush=True)
        v, chi, info = solve_conic_once(env, model, sc, config.power_formulation, solver, options, config=config)
    else:
        raise ValueError('SOLVER must be MOSEK, CLARABEL or SLSQP.')
    solver_elapsed = perf_counter()-start
    post_start = perf_counter()
    original, raw_diag = postprocess(env, model, v, chi, config=config)
    result, diag, recovery = recover_numerical_flows(env, model, v, chi, original, raw_diag, config=config)
    ref_pass, ref_score = accuracy_check(diag, config=config)
    bench_pass, bench_score = benchmark_check(diag, config=config)
    raw_bench_pass, _ = benchmark_check(raw_diag, config=config)
    raw_bench_pass = raw_bench_pass and max(raw_diag['max_OD_flow_error_raw_pax_s'],
                                           raw_diag['max_section_flow_error_raw_pax_s']) <= config.benchmark_flow_feas_tol
    # If restoration was not accepted, do not ignore raw solver infeasibility.
    if not recovery['recovery_applied']:
        bench_pass = bench_pass and raw_bench_pass
        ref_pass = ref_pass and max(raw_diag['max_OD_flow_error_raw_pax_s'],
                                    raw_diag['max_section_flow_error_raw_pax_s']) <= config.reference_feas_pax_s
    passed = bench_pass and (ref_pass if config.accuracy_mode == 'reference' else True)
    score = max(ref_score, bench_score) if config.accuracy_mode == 'reference' else bench_score
    info.update(diag, **recovery, accuracy_mode=config.accuracy_mode, converged=passed,
                reference_check_passed=ref_pass, benchmark_check_passed=bench_pass,
                reference_accuracy_score=ref_score, benchmark_accuracy_score=bench_score,
                accuracy_score=score, attempts=1, scaling_time_s=scaling_s,
                all_attempts_wall_s=solver_elapsed,
                raw_benchmark_check_passed=raw_bench_pass,
                raw_delta_U=raw_diag['delta_U'], raw_delta_L=raw_diag['delta_L'],
                raw_delta_L_active=raw_diag['delta_L_active'],
                raw_max_OD_flow_error_pax_s=raw_diag['max_OD_flow_error_pax_s'],
                raw_max_section_flow_error_pax_s=raw_diag['max_section_flow_error_pax_s'],
                raw_potential_function_value=raw_diag['potential'],
                raw_total_generalized_travel_cost=raw_diag['total_generalized_travel_cost'],
                raw_fw_gap_relative=raw_diag['fw_gap_relative'],
                raw_missing_positive_sections=raw_diag['missing_positive_sections'])
    info['postprocess_time_s'] = perf_counter()-post_start
    if not passed:
        warnings.warn(f'Single solve did not pass {config.accuracy_mode} checks; CSV is diagnostic only.', RuntimeWarning)
    elif info['solver_status'] != 'optimal':
        warnings.warn('Independent checks passed, but solver status is not optimal.', RuntimeWarning)
    return result, info


def solve_equilibrium(env, f, *, config: ConvexSolverConfig | None = None):
    """Construct the fixed-frequency model and solve the unified program.

    Returns flow/cost and diagnostics dictionaries.
    One solver call only; no new fallback or convergence rule is introduced.
    """
    return solve_convex(env, FixedFrequencyModel(env, f), config=config)
