"""Active-face KKT implicit differentiation.

Constructs feasible tangent coordinates, evaluates analytical derivatives,
and solves the adjoint system on the retained Hessian range using SVD.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from time import perf_counter
import numpy as np
from scipy import sparse, linalg

from . import convex_solver as cs
from .config import ImplicitGradientConfig, reference_solver_config


def max_abs(a):
    return float(np.max(np.abs(a), initial=0.0))


def metrics(g, ref):
    g, ref = np.asarray(g, float), np.asarray(ref, float)
    if g.shape != ref.shape or not (np.isfinite(g).all() and np.isfinite(ref).all()):
        return math.nan, math.nan
    n, r = np.linalg.norm(g), np.linalg.norm(ref)
    return (float(np.linalg.norm(g-ref)/r) if r else math.nan,
            float(np.clip(g @ ref/(n*r), -1, 1)) if n and r else math.nan)


def equilibrium_check(info, *, params=ImplicitGradientConfig()):
    errors = []
    if info.get('solver_status') not in ('optimal', 'optimal_inaccurate'):
        errors.append('no acceptable solver candidate')
    if not info.get('benchmark_check_passed', False):
        errors.append('benchmark check failed')
    limits = dict(max_OD_flow_error_pax_s=params.feas_tol,
                  max_section_flow_error_pax_s=params.feas_tol,
                  delta_U_minimum=params.upper_gap_tol,
                  delta_L_active=params.active_lower_gap_tol,
                  fw_gap_relative=params.fw_rel_gap_tol)
    if not info.get('recovery_applied', False):
        limits.update(raw_max_OD_flow_error_pax_s=params.feas_tol,
                      raw_max_section_flow_error_pax_s=params.feas_tol)
    for k, limit in limits.items():
        v = float(info.get(k, math.nan))
        if not math.isfinite(v) or abs(v) > limit:
            errors.append(f'{k}={v:g} exceeds {limit:g}')
    if not math.isfinite(float(info.get('objective_per_s', math.nan))):
        errors.append('nonfinite objective')
    return not errors, '; '.join(errors)


def solve_equilibrium(env, f, *, params=ImplicitGradientConfig(), solver_config=None):
    """First accepted equilibrium, using predetermined solver fallbacks.
    Returns model, flows, diagnostics. Configuration is local to each call.
    Does not choose equilibrium based on the implicit or FD gradient.
    """
    start = perf_counter()
    f = np.asarray(f, float)
    if f.shape != (env.n_line,) or not np.isfinite(f).all() or np.any(f <= 0):
        raise ValueError('Expected positive finite frequency vector in veh/s.')
    solver_config = reference_solver_config() if solver_config is None else solver_config
    model = cs.FixedFrequencyModel(env, f)
    attempts = params.mosek_attempts if solver_config.solver == 'MOSEK' else ((solver_config.power_formulation, ''),)
    history, chosen = [], None
    for i, (form, solve_form) in enumerate(attempts, 1):
        t = perf_counter()
        attempt_config = replace(solver_config, power_formulation=form)
        if solver_config.solver == 'MOSEK':
            attempt_config = replace(attempt_config, mosek_params={**solver_config.mosek_params,
                'MSK_IPAR_INTPNT_SOLVE_FORM': solve_form})
        try:
            flows, info = cs.solve_convex(env, model, config=attempt_config)
            ok, error = equilibrium_check(info, params=params)
            status = info.get('solver_status', '')
            if ok:
                chosen = (flows, info)
        except Exception as exc:
            ok, status, error = False, 'failed', f'{type(exc).__name__}: {exc}'
        history.append(dict(attempt=i, formulation=form, solve_form=solve_form,
                            valid=ok, solver_status=status, error=error,
                            time_s=perf_counter()-t))
        if ok:
            break
        print(f'  Equilibrium attempt {i} failed: {error}', flush=True)
    extra = dict(equilibrium_valid=chosen is not None,
                 equilibrium_time_s=perf_counter()-start,
                 n_solver_attempts=len(history),
                 selected_attempt=history[-1]['attempt'] if chosen else 0,
                 actual_formulation=history[-1]['formulation'],
                 actual_solve_form=history[-1]['solve_form'],
                 attempt_history=json.dumps(history))
    if chosen is None:
        return model, None, dict(extra, error='All equilibrium attempts failed.')
    flows, info = chosen
    info = dict(info); info.update(extra)
    return model, flows, info


def group_max_index(values, group, n):
    """Stable largest-flow reference in each group."""
    mx = np.full(n, -np.inf)
    np.maximum.at(mx, group, values)
    idx = np.full(n, len(values), dtype=np.int64)
    np.minimum.at(idx, group, np.where(values == mx[group], np.arange(len(values)), len(values)))
    return idx


def active_face(env, model, flows, threshold_pax_h, *, params=ImplicitGradientConfig(), solver_config=None):
    """Remove numerical dust and restore conservation on the selected face.
    Every positive-demand OD retains at least one path. Every section used
    by retained paths retains at least one strategy. No new objective or
    regularizer is introduced. All projection changes are diagnosed.
    """
    solver_config = reference_solver_config() if solver_config is None else solver_config
    threshold = threshold_pax_h/3600.0
    v0, chi0 = np.asarray(flows['v'], float), np.asarray(flows['chi'], float)
    w, s = env.path_od, env.strategy_section
    ref_p = group_max_index(v0, w, env.n_OD)
    if np.any(ref_p >= env.n_path):
        raise ValueError('Missing reference path in a demanded OD.')
    keep_p = v0 > threshold
    keep_p[ref_p] = True
    v = np.where(keep_p, v0, 0.)
    mass = np.bincount(w, weights=v, minlength=env.n_OD)
    if np.any(mass <= 0):
        raise ValueError('No positive retained flow for an OD.')
    v *= (env.d/mass)[w]
    x = np.asarray(env.Lambda @ v).ravel()
    used = x > 0
    # For a newly retained positive section with zero numerical strategy
    # mass, choose its cheapest strategy deterministically.
    ref_k = group_max_index(chi0, s, env.n_section)
    min_k = group_max_index(-np.asarray(flows['psi']), s, env.n_section)
    sums0 = np.bincount(s, weights=chi0, minlength=env.n_section)
    ref_k[sums0 == 0] = min_k[sums0 == 0]
    if np.any(ref_k[used] >= env.n_strategy):
        raise ValueError('Used section has no reference strategy.')
    keep_k = (chi0 > threshold) & used[s]
    keep_k[ref_k[used]] = True
    chi = np.where(keep_k, chi0, 0.)
    mass = np.bincount(s, weights=chi, minlength=env.n_section)
    missing = used & (mass == 0)
    chi[ref_k[missing]] = x[missing]
    mass = np.bincount(s, weights=chi, minlength=env.n_section)
    ratio = np.divide(x, mass, out=np.zeros_like(x), where=mass > 0)
    chi *= ratio[s]
    keep_p = v > 0
    keep_k = chi > 0
    rel = float((np.abs(v-v0).sum()+np.abs(chi-chi0).sum())/env.d.sum())
    face, diag = cs.postprocess(env, model, v, chi, config=solver_config)
    # Tangent coordinates: one reference path per OD and one reference
    # strategy per used section. Each remaining positive path transfers
    # flow from its reference path; each remaining positive strategy
    # transfers flow from its section reference strategy. Thus C dz = 0
    # holds identically, including redundant equality constraints.
    p_free = np.flatnonzero(keep_p & (np.arange(env.n_path) != ref_p[w]))
    k_free = np.flatnonzero(keep_k & (np.arange(env.n_strategy) != ref_k[s]))
    def differences(free, ref, n):
        m = len(free); j = np.arange(m)
        return sparse.csr_matrix((np.r_[np.ones(m), -np.ones(m)],
                                  (np.r_[free, ref], np.r_[j,j])), shape=(n,m))
    Pv = differences(p_free, ref_p[w[p_free]], env.n_path)
    X = (env.Lambda @ Pv).tocsr(); X.eliminate_zeros()
    if X[~used].nnz:
        raise RuntimeError('Internal tangent construction error: unused section.')
    us = np.flatnonzero(used)
    R = sparse.csr_matrix((np.ones(len(us)), (ref_k[us], us)),
                          shape=(env.n_strategy, env.n_section))
    Tk = differences(k_free, ref_k[s[k_free]], env.n_strategy)
    T = sparse.hstack((R @ X, Tk), format='csc'); T.eliminate_zeros()
    # Columns with identically zero strategy derivative represent pure
    # path-flow degeneracy; they cannot affect J, H or mixed partials.
    zero_columns = np.diff(T.indptr) == 0
    T = T[:,~zero_columns].tocsr()
    od_min = np.full(env.n_OD, np.inf)
    np.minimum.at(od_min, w, face['c'])
    path_gap = face['c']-od_min[w]
    strategy_gap = face['psi']-face['u'][s]
    diagnostics = dict(active_flow_pax_h=threshold_pax_h,
        n_active_paths=int(keep_p.sum()), n_active_strategies=int(keep_k.sum()),
        n_active_sections=int(used.sum()), n_free_path=int(len(p_free)),
        n_free_strategy=int(len(k_free)), n_pure_path_null=int(zero_columns.sum()),
        tangent_dimension=int(T.shape[1]), face_projection_rel_l1=rel,
        active_path_gap_s=float(path_gap[keep_p].max(initial=0.)),
        active_strategy_gap_s=float(strategy_gap[keep_k].max(initial=0.)),
        n_weak_inactive_paths=int((~keep_p & (path_gap<=params.weak_cost_gap_s)).sum()),
        n_weak_inactive_strategies=int((~keep_k & used[s] & (strategy_gap<=params.weak_cost_gap_s)).sum()),
        face_objective_per_s=diag['objective_per_s'],
        face_delta_U=diag['delta_U'], face_delta_U_minimum=diag['delta_U_minimum'],
        face_delta_L=diag['delta_L'], face_delta_L_active=diag['delta_L_active'],
        face_fw_gap_relative=diag['fw_gap_relative'],
        face_feas_pax_s=max(diag['max_OD_flow_error_pax_s'],diag['max_section_flow_error_pax_s']))
    errors = []
    if rel > params.face_projection_rel_l1_tol:
        errors.append('active-face projection exceeds budget')
    if diagnostics['active_path_gap_s'] > params.active_path_cost_gap_s:
        errors.append('active path stationarity gap too large')
    if diagnostics['active_strategy_gap_s'] > params.active_strategy_cost_gap_s:
        errors.append('active strategy stationarity gap too large')
    if not cs.benchmark_check(diag, config=solver_config)[0]:
        errors.append('active face fails assignment benchmark check')
    for k, limit in [('face_feas_pax_s', params.feas_tol), ('face_delta_U_minimum', params.upper_gap_tol),
                     ('face_delta_L_active',params.active_lower_gap_tol), ('face_fw_gap_relative',params.fw_rel_gap_tol)]:
        if not np.isfinite(diagnostics[k]) or abs(diagnostics[k]) > limit:
            errors.append(f'{k} exceeds limit')
    return face, T, diagnostics, errors


def cost_derivatives(env, model, chi, *, params=ImplicitGradientConfig()):
    """Exact fixed-flow partials of psi and J (analytical, float64).
    D_b,D_o = derivatives of segment congestion costs wrt physical flows.
    B[:,l] = partial psi / partial f_l at fixed chi. Includes dependence of
    line-choice weights, waiting costs, and load-per-vehicle denominators.
    """
    f, c = model.f, env.cost
    ms, ml, bs = env.member_strategy, env.member_line, env.boarding_segment
    om, os = env.onboard_member, env.onboard_segment
    ok = ms[om]; E, K = env.n_segment, env.n_strategy
    F = np.asarray(env.A.T @ f).ravel()
    weights = f[ml]/F[ms]
    _, psi, vb, vo = model.evaluate(chi)
    b, o = vb/model.fe, vo/model.fe
    g = c.tau_b*b*(1+c.alpha_b*(b/c.B0)**c.beta_b)
    h = model.t*c.alpha_o*(o/c.C0)**c.beta_o
    db = c.tau_b*(1+c.alpha_b*(c.beta_b+1)*(b/c.B0)**c.beta_b)/model.fe
    if c.alpha_o == 0 or c.beta_o == 0:
        do = np.zeros_like(o)
    else:
        with np.errstate(divide='ignore', invalid='ignore'):
            do = model.t*c.alpha_o*c.beta_o/c.C0*(o/c.C0)**(c.beta_o-1)/model.fe
    if not (np.isfinite(db).all() and np.isfinite(do).all() and np.all(db>=0) and np.all(do>=0)):
        raise ValueError('Nonfinite or negative congestion Hessian; check local differentiability.')
    if K*env.n_line > params.max_dense_elements:
        raise MemoryError('Mixed-partial matrix exceeds MAX_DENSE_ELEMENTS.')
    B = np.empty((K,env.n_line), dtype=float)
    A = env.A.tocsr()
    for l in range(env.n_line):
        belongs = A.getrow(l).toarray().ravel()
        dw = ((ml==l).astype(float)-weights*belongs[ms])/F[ms]
        dfseg = (env.segment_line==l)
        member_dflow = dw*chi[ms]
        dvb = np.bincount(bs, weights=member_dflow, minlength=E)
        dvo = np.bincount(os, weights=member_dflow[om], minlength=E)
        B[:,l] = (-c.omega*belongs/F**2
            +np.bincount(ms,weights=dw*g[bs],minlength=K)
            +np.bincount(ok,weights=dw[om]*(model.t+h)[os],minlength=K)
            +np.asarray(model.M.T @ (db*(dvb-b*dfseg))).ravel()
            +np.asarray(model.N.T @ (do*(dvo-o*dfseg))).ravel())
    direct = c.theta*(chi @ B)+env.kappa
    return dict(B=B, direct=direct, db=db, do=do, psi=psi, vb=vb, vo=vo)


def implicit_from_equilibrium(env, model, flows, *, threshold_pax_h=None,
                              params=ImplicitGradientConfig(), solver_config=None):
    """One fixed-face adjoint derivative, no re-solving of equilibrium.

    T maps feasible tangent coordinates to strategy flows; path coordinates
    have no direct objective dependence. With U=[sqrt(Db) M T; sqrt(Do) N T],
    reduced Hessian is U.T U. At exact KKT, T.T psi=0, hence
      T.T J_chi = theta U.T [sqrt(Db) vb; sqrt(Do) vo].
    This exact stationarity identity avoids amplifying residuals in psi.
    The SVD provides a rank-aware adjoint, not a ridge-regularized objective.
    Mixed RHS must lie in range(U.T) for a differentiable fixed-face branch.
    """
    t0 = perf_counter()
    threshold_pax_h = params.active_flow_pax_h if threshold_pax_h is None else threshold_pax_h
    face, T, diag, errors = active_face(env, model, flows, threshold_pax_h, params=params, solver_config=solver_config)
    deriv = cost_derivatives(env, model, face['chi'], params=params)
    Bt = np.asarray(T.T @ deriv['B'])
    n = T.shape[1]
    if 2*env.n_segment*n > params.max_dense_elements or n*env.n_line > params.max_dense_elements:
        raise MemoryError('Reduced Hessian factor exceeds MAX_DENSE_ELEMENTS.')
    sb, so = np.sqrt(deriv['db']), np.sqrt(deriv['do'])
    w = np.r_[sb*deriv['vb'], so*deriv['vo']]
    U = sparse.vstack((sparse.diags(sb) @ model.M @ T,
                       sparse.diags(so) @ model.N @ T),format='csr').toarray()
    theta = env.cost.theta
    q = theta*(U.T @ w)
    stationarity = np.asarray(T.T @ deriv['psi']).ravel()
    q_full = q+theta*stationarity
    direct = deriv['direct']
    rank = 0; smax = smin = 0.; condition = math.nan
    correction = np.zeros(env.n_line)
    correction_full = correction.copy()
    B_projection = np.zeros_like(Bt)
    q_projection = np.zeros_like(q)
    q_full_projection = np.zeros_like(q_full)
    adjoint = np.zeros(n)
    if n:
        Q, sig, Vh = linalg.svd(U, full_matrices=False, check_finite=True, lapack_driver='gesdd')
        smax = float(sig[0]) if len(sig) else 0.
        rank = int(np.count_nonzero(sig > params.svd_rcond*smax)) if smax>0 else 0
        if rank:
            V = Vh[:rank,:]; Q = Q[:,:rank]; ss = sig[:rank]
            smin = float(ss[-1]); condition = smax/smin
            VB = V @ Bt
            B_projection = V.T @ VB
            q_projection = V.T @ (V @ q)
            q_full_projection = V.T @ (V @ q_full)
            a_coeff = theta*(Q.T @ w)/ss
            adjoint = V.T @ a_coeff
            correction = VB.T @ a_coeff
            correction_full = VB.T @ ((V @ q_full)/ss**2)
    g = direct-correction
    g_full = direct-correction_full
    null_norm = np.linalg.norm(Bt-B_projection,axis=0)
    B_norm = np.linalg.norm(Bt,axis=0)
    null_score = float(np.max(null_norm/(params.mixed_null_abs_tol+params.mixed_null_rel_tol*B_norm),initial=0.))
    adjoint_res = np.linalg.norm(U.T @ (U @ adjoint)-q)
    adjoint_rel = float(adjoint_res/max(np.linalg.norm(q),1e-12))
    q_null_rel = float(np.linalg.norm(q-q_projection)/max(np.linalg.norm(q),1e-12))
    full_null_rel = float(np.linalg.norm(q_full-q_full_projection)/max(np.linalg.norm(q_full),1e-12))
    if null_score > 1:
        errors.append('mixed derivatives incompatible with retained Hessian range')
    if adjoint_rel > params.adjoint_rel_tol or q_null_rel > params.adjoint_rel_tol:
        errors.append('adjoint residual too large')
    if not np.isfinite(g).all():
        errors.append('nonfinite implicit gradient')
    diag.update(hessian_rank=rank, hessian_nullity=n-rank,
                hessian_factor_sigma_max=smax,hessian_factor_sigma_min_retained=smin,
                hessian_factor_condition=condition, svd_rcond=params.svd_rcond,
                mixed_null_score=null_score,mixed_null_max=float(null_norm.max(initial=0.)),
                mixed_null_rel_max=float(np.max(null_norm/np.maximum(B_norm,1e-12),initial=0.)),
                adjoint_relative_residual=adjoint_rel,adjoint_rhs_null_relative=q_null_rel,
                tangent_stationarity_max_s=max_abs(stationarity),
                full_rhs_null_relative=full_null_rel,
                full_rhs_gradient_relative_difference=metrics(g_full,g)[0],
                face_gradient_time_s=perf_counter()-t0, face_valid=not errors,
                face_error='; '.join(errors))
    return dict(gradient=g, gradient_full_rhs=g_full, direct=direct, correction=correction,
                diagnostics=diag, valid=not errors)


def evaluate_implicit_gradient(
    env, f, *,
    check_support=None,
    strict_validation=True,
    params=ImplicitGradientConfig(),
    solver_config=None
):
    """Solve one equilibrium; select the first independently valid active face.

    Thresholds are tried in their fixed order, without using FD or AD values.
    An optional second-face comparison is performed using an already attempted
    finite candidate, or the next threshold if the first face succeeds.
    Agreement with a rejected face is diagnostic only. Disagreement between
    two valid faces rejects the gradient when the support check is enabled.
    All attempted face computations are included in time_s.
    """
    start = perf_counter()
    solver_config = reference_solver_config() if solver_config is None else solver_config
    check_support = params.check_support_stability if check_support is None else check_support
    thresholds = tuple(float(x) for x in params.active_flow_candidates_pax_h)
    if (not thresholds or any(not np.isfinite(x) or x <= 0 for x in thresholds)
            or any(a >= b for a, b in zip(thresholds, thresholds[1:]))):
        raise ValueError('Active-flow thresholds must be positive, finite and strictly increasing.')
    model, flows, info = solve_equilibrium(env, f, params=params, solver_config=solver_config)
    result = dict(info)
    nan = np.full(env.n_line, np.nan)
    attempted = []
    selected = None
    alternate = None
    errors = []

    def attempt_face(threshold):
        t = perf_counter()
        face = None
        try:
            face = implicit_from_equilibrium(env, model, flows, threshold_pax_h=threshold, params=params, solver_config=solver_config)
            ok = bool(face['valid'] and np.isfinite(face['gradient']).all())
            error = '' if ok else (face['diagnostics'].get('face_error') or 'nonfinite gradient')
        except Exception as exc:
            ok, error = False, f'{type(exc).__name__}: {exc}'
        rec = dict(threshold=threshold, face=face, valid=ok, error=error,
                   time_s=perf_counter()-t)
        attempted.append(rec)
        if not ok:
            print(f'  Active face {threshold:g} pax/h rejected: {error}', flush=True)
        return rec

    if flows is None:
        errors.append(info.get('error', 'equilibrium failed'))
    else:
        t = perf_counter()
        for threshold in thresholds:
            rec = attempt_face(threshold)
            if rec['valid']:
                selected = rec
                print(f'  Selected active face {threshold:g} pax/h', flush=True)
                break
        # Optimization mode: accept a finite approximate
        # implicit gradient if all strict checks fail.
        if selected is None and not strict_validation:
            for rec in attempted:
                if (
                        rec['face'] is not None
                        and np.asarray(rec['face']['gradient']).shape == (env.n_line,)
                        and np.isfinite(rec['face']['gradient']).all()
                ):
                    selected = rec
                    print(
                        f"  Using approximate implicit gradient "
                        f"({rec['threshold']:g} pax/h); "
                        f"diagnostics: {rec['error']}",
                        flush=True
                    )
                    break

        if selected is None:
            errors.append('All active-face attempts failed: ' + '; '.join(
                f"{r['threshold']:g} pax/h: {r['error']}" for r in attempted))
        elif check_support:
            # Prefer the closest previous finite candidate (if fallback was
            # needed); otherwise evaluate the next threshold for diagnosis.
            previous = [r for r in attempted[:-1] if r['face'] is not None
                        and np.isfinite(r['face']['gradient']).all()]
            if previous:
                alternate = previous[-1]
            elif len(attempted) < len(thresholds):
                alternate = attempt_face(thresholds[len(attempted)])
            if alternate is not None and alternate['face'] is not None:
                e, s = metrics(alternate['face']['gradient'], selected['face']['gradient'])
                zero_agreement = np.array_equal(alternate['face']['gradient'], selected['face']['gradient'])
                agreement = bool(zero_agreement or (np.isfinite(e) and e<=params.support_rel_tol
                                  and np.isfinite(s) and s>=params.support_cos_tol))
                result.update(support_E_g=e, support_S_g=s, support_agreement=agreement,
                              support_comparison_valid=alternate['valid'],
                              support_stability_passed=agreement if alternate['valid'] else '',
                              support_status=('passed' if agreement else 'unstable')
                              if alternate['valid'] else 'comparison_face_invalid')
                if alternate['valid'] and not agreement and strict_validation:
                    errors.append('two valid active faces yield unstable gradients')
            else:
                result.update(support_status='comparison_unavailable',
                              support_comparison_valid=False, support_stability_passed='')
        result['implicit_time_s'] = perf_counter()-t

    # A rejected candidate may be exported for debugging but never used as
    # the accepted gradient. Every main diagnostic refers to the selected face.
    candidate_record = selected or next((r for r in attempted if r['face'] is not None), None)
    candidate_face = candidate_record['face'] if candidate_record else None
    if candidate_face is not None:
        result.update(candidate_face['diagnostics'])
    if alternate is not None and alternate['face'] is not None:
        result.update({f'alternate_{k}':v for k,v in alternate['face']['diagnostics'].items()})
    if not check_support:
        result['support_status'] = 'disabled'
    gradient_usable = selected is not None and not errors

    strict_checks_passed = bool(
        selected is not None
        and selected['valid']
        and result.get('support_stability_passed') is not False
    )

    result.update(
        valid=gradient_usable,
        strict_validation=strict_validation,
        strict_checks_passed=strict_checks_passed,
        approximate_gradient_used=bool(
            gradient_usable and not strict_checks_passed
        ),
                  selected_active_flow_pax_h=selected['threshold'] if selected else '',
                  candidate_active_flow_pax_h=candidate_record['threshold'] if candidate_record else '',
                  alternate_active_flow_pax_h=alternate['threshold'] if alternate else '',
                  n_active_face_attempts=len(attempted),
                  active_face_fallback_used=bool(selected and selected['threshold'] != thresholds[0]),
                  active_face_attempt_history=json.dumps([
                      {k:v for k,v in r.items() if k != 'face'} for r in attempted]),
                  support_check_enabled=check_support,error='; '.join(errors),time_s=perf_counter()-start)
    candidate = candidate_face['gradient'] if candidate_face is not None else nan.copy()
    return dict(summary=result,gradient=candidate if result['valid'] else nan.copy(),
                candidate=candidate,
                alternate=alternate['face']['gradient'] if alternate and alternate['face'] is not None else nan.copy(),
                direct=candidate_face['direct'] if candidate_face is not None else nan.copy(),
                correction=candidate_face['correction'] if candidate_face is not None else nan.copy(),
                full_rhs=candidate_face['gradient_full_rhs'] if candidate_face is not None else nan.copy())


