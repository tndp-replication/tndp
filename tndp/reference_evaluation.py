"""Independent high-accuracy equilibrium evaluation shared by experiments.

Keep backend termination/recovery retries distinct from the unchanged final
accuracy gates. No design optimizer sees these ex-post objective values.
"""
from __future__ import annotations
import contextlib
import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import numpy as np
from . import convex_solver as cs, implicit_gradient as ig
from .config import (ConvexSolverConfig, ImplicitGradientConfig,
                     EquilibriumEvaluationConfig, reference_solver_config)

def scalar(x):
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, Path): return str(x)
    return x

def dumps(x):
    return json.dumps(x, default=scalar, sort_keys=True, allow_nan=True)


def eval_signature(policy=EquilibriumEvaluationConfig()):
    """Hash numerical dependencies, not just the experiment entry points."""
    root = Path(__file__).resolve().parent
    hashes = {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
              for name in ('convex_solver.py', 'implicit_gradient.py', 'costs.py',
                           'config.py', 'reference_evaluation.py')}
    return dict(solver=policy.solver,tol=policy.tol,near=policy.near_rel,
                last_tol=policy.last_solver_tol,clarabel=policy.clarabel_fallback,
                feas=policy.feas_tol,upper=policy.upper_gap_tol,
                lower=policy.active_lower_gap_tol,fw=policy.fw_rel_gap_tol,code=hashes)

def evaluate_frequency(env, f, policy=EquilibriumEvaluationConfig(), *,
                       base=None, gradient_params=None, recovery_limits=None):
    """Independent objective evaluation, using independently checked solver retries."""
    start=perf_counter(); history=[]; chosen=None
    solver, tol = policy.solver, policy.tol
    base = ConvexSolverConfig() if base is None else base
    params = replace(ImplicitGradientConfig() if gradient_params is None else gradient_params,
                     feas_tol=policy.feas_tol, upper_gap_tol=policy.upper_gap_tol,
                     active_lower_gap_tol=policy.active_lower_gap_tol,
                     fw_rel_gap_tol=policy.fw_rel_gap_tol)
    profiles=[(solver,tol,1.,False,None)]
    if solver=='MOSEK':
        profiles += [(solver,tol,x,True,None) for x in policy.near_rel if x!=1.]
        if policy.last_solver_tol!=tol: profiles.append((solver,policy.last_solver_tol,100.,True,None))
        if policy.clarabel_fallback: profiles.extend([('CLARABEL',tol,1.,True,'power_cone'),('CLARABEL',tol,1.,True,'atoms')])
    elif solver=='CLARABEL': profiles.append(('CLARABEL',tol,1.,True,'atoms'))
    for backend,st,near,wide,form in profiles:
        rec=dict(solver=backend,solver_tol=st,near_rel=near,wide_recovery=wide,formulation=form)
        try:
            base = reference_solver_config(backend, st, base=base)
            if recovery_limits is not None:
                base = replace(base, **{k.lower(): v for k, v in recovery_limits.items()})
            if form is not None: base = replace(base, power_formulation=form)
            if backend=='MOSEK':
                base = replace(base, mosek_params={**base.mosek_params,
                    'MSK_DPAR_INTPNT_CO_TOL_NEAR_REL':near})
            if wide:
                base = replace(base, recovery_max_raw_feas_pax_s=max(base.recovery_max_raw_feas_pax_s,1e-4))
            if backend!='SLSQP': cs.require_conic_solver(backend)
            # Reuse the four existing formulation / solve-form fallbacks.
            with contextlib.redirect_stdout(io.StringIO()):
                _,flows,info=ig.solve_equilibrium(env,f,params=params,solver_config=base)
            ok,err=ig.equilibrium_check(info,params=params) if flows is not None else (False,info.get('error','No equilibrium candidate'))
            rec.update(valid=bool(ok),error=err,attempt_history=info.get('attempt_history',''),n_attempts=info.get('n_solver_attempts',0))
            if ok: chosen=dict(info)
        except Exception as exc:
            rec.update(valid=False,error=f'{type(exc).__name__}: {exc}',n_attempts=0)
        history.append(rec)
        if chosen is not None: break
    result=dict(equilibrium_valid=chosen is not None,equilibrium_evaluation_time_s=perf_counter()-start,
                equilibrium_n_attempts=sum(r.get('n_attempts',0) for r in history),
                equilibrium_error='' if chosen is not None else '; '.join(r['error'] for r in history),
                equilibrium_diagnostics=dumps(dict(profiles=history,accepted=chosen)))
    if chosen is not None:
        result.update(equilibrium_objective_per_hour=chosen['objective_per_hour'],
                      equilibrium_passenger_cost_per_hour=3600*chosen['passenger_cost_per_s'],
                      equilibrium_operating_cost_per_hour=3600*chosen['operating_cost_per_s'])
        for k in ('delta_U','delta_U_minimum','delta_L','delta_L_active','fw_gap_relative',
                  'max_OD_flow_error_pax_s','max_section_flow_error_pax_s','solver','solver_status'):
            result['equilibrium_'+k]=chosen.get(k,'')
    return result
