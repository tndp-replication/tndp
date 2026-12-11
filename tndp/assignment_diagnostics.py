"""Float64 postprocessing for standalone ILD assignment experiments.

Computes the potential, equilibrium gaps and physical flow conservation
errors independently of the differentiable graph.
"""
import json
from time import perf_counter
import numpy as np
import torch

def summarize_assignment(env, f, result, eta_u, eta_l, tol_u, tol_l,
                         max_t_u, max_t_l, environment_time, preparation_time,
                         biased, frequency_meta, run_meta):
    """Evaluate the physical potential in float64, consistent with convex_solver.

    Timing includes diagnostic postprocessing, but not CSV I/O, figure creation,
    or the fixed-mode replay of the last lower trajectory.
    """
    start = perf_counter()
    z = {k: a.detach().cpu().double().numpy() for k, a in result['terminal'].items()}
    v, x, pi, psi, p, c = (z[k] for k in ('v', 'x', 'pi', 'psi', 'p', 'c'))
    chi = x[env.strategy_section] * pi
    final = result['history'][-1]
    psi_min = np.full(env.n_section, np.inf)
    np.minimum.at(psi_min, env.strategy_section, psi)
    section_residual = np.bincount(env.strategy_section,
        weights=pi*(psi-psi_min[env.strategy_section]), minlength=env.n_section)
    c_min_strategy = np.asarray(env.Lambda.T @ psi_min).ravel()
    od_min = np.full(env.n_OD, np.inf)
    np.minimum.at(od_min, env.path_od, c_min_strategy)
    delta_u_min = float(p @ (c_min_strategy - od_min[env.path_od]) / (p @ c_min_strategy))
    od_error = float(np.max(np.abs(env.Sigma @ v - env.d)))
    section_error = float(np.max(np.abs(env.Gamma @ chi - env.Lambda @ v)))
    f_np = f.detach().cpu().double().numpy()
    # P(chi) = a^T chi + integrals of boarding and onboard congestion costs.
    # All flows here are in pax/s and frequencies in veh/s; loads are pax/veh.
    M, N = env.frequency_matrices(f_np)
    fe = f_np[env.segment_line]
    b = np.asarray(M @ chi).ravel() / fe
    o = np.asarray(N @ chi).ravel() / fe
    cfg = env.cost
    a = np.asarray(N.T @ env.t).ravel() + cfg.omega / np.asarray(env.A.T @ f_np).ravel()
    potential = float(a @ chi + np.sum(fe * cfg.tau_b * (
        b**2 / 2 + cfg.alpha_b*b**(cfg.beta_b+2)/((cfg.beta_b+2)*cfg.B0**cfg.beta_b)))
        + np.sum(fe * env.t * cfg.alpha_o * o**(cfg.beta_o+1)/((cfg.beta_o+1)*cfg.C0**cfg.beta_o)))
    # Re-evaluate generalized costs with the same physical mapping and precision.
    g = cfg.tau_b*b*(1+cfg.alpha_b*(b/cfg.B0)**cfg.beta_b)
    h = env.t*cfg.alpha_o*(o/cfg.C0)**cfg.beta_o
    psi_exact = a + np.asarray(M.T @ g).ravel() + np.asarray(N.T @ h).ravel()
    passenger_time = float(chi @ psi_exact)
    delta_l_positive = float(section_residual[x > 0].max(initial=0.0))
    postprocess_time = perf_counter() - start
    return dict(network=env.network, seed=env.seed, **frequency_meta, **run_meta,
                eta_U=eta_u, eta_L=eta_l, T_U=result['T_U_actual'], T_L=result['T_L_final'],
                tol_U=tol_u, tol_L_s=tol_l, max_T_U=max_t_u, max_T_L=max_t_l,
                biased_initial_split=int(biased), n_OD=env.n_OD, n_path=env.n_path,
                n_section=env.n_section, n_strategy=env.n_strategy,
                total_demand_pax_h=float(env.demand_hourly.sum()),
                line_ids=json.dumps(env.line_ids.tolist()), frequency_vector_veh_s=json.dumps(f_np.tolist()),
                T_U_actual=result['T_U_actual'], T_L_final=result['T_L_final'],
                lower_calls=result['lower_calls'], total_lower_updates=result['total_lower_updates'],
                total_lower_cost_evaluations=result['total_lower_cost_evaluations'],
                mean_T_L=result['total_lower_updates']/result['lower_calls'],
                max_T_L_actual=max(r['T_L_t'] for r in result['history']),
                delta_U=final['delta_U'], delta_L=final['delta_L'],
                delta_U_weighted=final['delta_U'], delta_U_minimum=delta_u_min,
                delta_L_positive=delta_l_positive,
                max_OD_flow_error_pax_s=od_error, max_section_flow_error_pax_s=section_error,
                potential_function_value=potential,
                total_generalized_travel_cost=passenger_time,
                objective_per_hour=3600*(cfg.theta*passenger_time+float(env.kappa @ f_np)),
                cpu_threads=torch.get_num_threads(), environment_time_s=environment_time,
                preparation_time_s=preparation_time, solve_time_s=result['solve_time_s'],
                postprocess_time_s=postprocess_time,
                assignment_wall_s=preparation_time+result['solve_time_s']+postprocess_time)

