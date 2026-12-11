"""Central differences of the equilibrium-based objective.

Each perturbation starts an independent convex solve. Rejected finite
objectives are retained for diagnostics, never as valid FD components.
"""
from __future__ import annotations
from dataclasses import replace
import json
import math
from time import perf_counter
import numpy as np
from . import convex_solver as cp_solver
from .config import reference_solver_config, IMPLICIT_RECOVERY_LIMITS, ImplicitGradientConfig

# External FD acceptance criteria; not MOSEK internal stopping tolerances.
FD_FEAS_TOL = 1e-8           # pax/s, after recovery
FD_UPPER_GAP_TOL = 5e-5
FD_ACTIVE_LOWER_GAP_TOL = 0.25  # seconds
FD_FW_REL_GAP_TOL = 5e-6
RECOVERY_LIMITS = dict(IMPLICIT_RECOVERY_LIMITS)
MOSEK_ATTEMPTS = ImplicitGradientConfig().mosek_attempts

def fd_accuracy_check(info):
    """Retain the benchmark checks plus explicit FD-specific accuracy criteria."""
    errors = []
    if info.get('solver_status') not in ('optimal', 'optimal_inaccurate'):
        errors.append('no acceptable solver candidate')
    if not info.get('benchmark_check_passed', False):
        errors.append('benchmark check failed')
    limits = {
        'max_OD_flow_error_pax_s': FD_FEAS_TOL,
        'max_section_flow_error_pax_s': FD_FEAS_TOL,
        'delta_U_minimum': FD_UPPER_GAP_TOL,
        'delta_L_active': FD_ACTIVE_LOWER_GAP_TOL,
        'fw_gap_relative': FD_FW_REL_GAP_TOL,
    }
    if not info.get('recovery_applied', False):
        limits.update(raw_max_OD_flow_error_pax_s=FD_FEAS_TOL,
                      raw_max_section_flow_error_pax_s=FD_FEAS_TOL)
    for key, limit in limits.items():
        value = float(info.get(key, float('nan')))
        if not math.isfinite(value) or abs(value) > limit:
            errors.append(f'{key}={value:g} exceeds {limit:g}')
    if not math.isfinite(float(info.get('objective_per_s', float('nan')))):
        errors.append('nonfinite design objective')
    return not errors, '; '.join(errors)


def objective_at_once(env, f, *, config):
    """One independent solve, evaluated with FD-specific accuracy criteria."""
    start = perf_counter()
    try:
        model = cp_solver.FixedFrequencyModel(env, f)
        _, info = cp_solver.solve_convex(env, model, config=config)
        J = float(info['objective_per_s'])
        passed, error = fd_accuracy_check(info)
        fields = ('solver_status','delta_U','delta_U_minimum','delta_L','delta_L_active',
                  'fw_gap_relative','max_OD_flow_error_pax_s','max_section_flow_error_pax_s',
                  'reference_check_passed','benchmark_check_passed','recovery_status',
                  'recovery_reject_reason','potential_function_value','recovery_potential_change',
                  'recovery_applied','raw_max_OD_flow_error_pax_s','raw_max_section_flow_error_pax_s',
                  'recovery_projection_rel_l1','recovery_wardrop_l1_pax_s',
                  'recovery_candidate_feas_pax_s','recovery_candidate_fw_rel_gap',
                  'recovery_candidate_delta_U','recovery_candidate_delta_L',
                  'recovery_candidate_potential_change','raw_fw_gap_relative',
                  'raw_delta_U','raw_delta_L','raw_delta_L_active')
        return dict(J=J, valid=passed, fd_accuracy_check_passed=passed, error=error,
                    time_s=perf_counter()-start, **{k:info.get(k,'') for k in fields})
    except Exception as exc:
        return dict(J=float('nan'), valid=False, error=f'{type(exc).__name__}: {exc}',
                    time_s=perf_counter()-start, solver_status='failed')


def objective_at(env, f, label="", *, config=None):
    """Fixed sequence; return the first independently accepted candidate.

    All attempts keep the same f, potential, and FD thresholds. The first
    attempt is reset on every perturbation. No comparison with AD is used.
    """
    start = perf_counter()
    config = reference_solver_config() if config is None else config
    is_mosek = config.solver.upper() == "MOSEK"
    attempts = MOSEK_ATTEMPTS if is_mosek else ((config.power_formulation, ""),)
    history = []
    last_finite = None
    for i, (formulation, solve_form) in enumerate(attempts, 1):
        attempt_config = replace(config, power_formulation=formulation)
        if is_mosek:
            attempt_config = replace(attempt_config, mosek_params={**config.mosek_params,
                "MSK_IPAR_INTPNT_SOLVE_FORM": solve_form})
        result = objective_at_once(env, f, config=attempt_config)
        result.update(actual_formulation=formulation, actual_solve_form=solve_form,
                      selected_attempt=i)
        history.append(dict(attempt=i, formulation=formulation, solve_form=solve_form,
                            valid=bool(result["valid"]),
                            solver_status=result.get("solver_status", ""),
                            recovery_status=result.get("recovery_status", ""),
                            recovery_reject_reason=result.get("recovery_reject_reason", ""),
                            J=result["J"] if math.isfinite(result["J"]) else None,
                            error=result.get("error", ""), time_s=result["time_s"]))
        if math.isfinite(result["J"]):
            last_finite = result.copy()
        if result["valid"]:
            if i > 1:
                print(f"  {label} Fallback successful: attempt {i}, {formulation}, {solve_form}", flush=True)
            break
        print(f"  {label} Attempt {i}/{len(attempts)} failed: {result['error']}"
              f"; recovery={result.get('recovery_status', '')}"
              f"; {result.get('recovery_reject_reason', '')}", flush=True)
    if not result["valid"]:
        # Keep a finite rejected candidate for diagnostics, never as g_FD.
        if last_finite is not None:
            result = last_finite
        print(f"  {label} ALL ATTEMPTS FAILED (no accepted FD objective)", flush=True)
    result.update(time_s=perf_counter()-start, n_attempts=len(history),
                  fallback_used=len(history)>1, attempt_history=json.dumps(history, allow_nan=False))
    return result

def fd_component(env, f, j, h, *, config=None):
    if not np.isfinite(h) or h <= 0 or f[j]-h <= 0:
        raise ValueError('Central FD requires positive finite perturbed frequencies.')
    plus, minus = f.copy(), f.copy()
    plus[j] += h; minus[j] -= h
    label = f"line {int(env.line_ids[j])}"
    a = objective_at(env, plus, label + " (+)", config=config)
    b = objective_at(env, minus, label + " (-)", config=config)
    g = (a['J']-b['J'])/(2*h)
    valid = bool(a['valid'] and b['valid'] and math.isfinite(g))
    row = dict(line_id=int(env.line_ids[j]), line_index=j, frequency_veh_s=float(f[j]),
               J_difference_per_s=a['J']-b['J'], step_veh_s=h, perturbed_outside_design_bounds=bool(plus[j]>env.f_max[j] or minus[j]<env.f_min[j]),
               g_FD=g if valid else float('nan'), g_FD_candidate=g, valid=valid)
    row.update({f'{k}_plus':v for k,v in a.items()})
    row.update({f'{k}_minus':v for k,v in b.items()})
    return row

