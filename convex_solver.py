"""Fixed-frequency passenger equilibrium via the unified convex program.

The benchmark and reference modes differ in their independent acceptance
criteria. The numerical formulation and guarded recovery are in
`tndp.convex_solver`.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from tndp.config import ConvexSolverConfig
from tndp.costs import FixedFrequencyModel
from tndp.convex_solver import require_conic_solver, solve_convex
from tndp.environment_io import load_environment_module as load_environment, build_sparse_environment as make_env

# Experiment settings.
NETWORK = "Singapore"  # toy / SiouxFalls / Singapore / all / configured
SEED = None      # None: environment.RANDOM_SEED
DATA_DIR = None  # None: environment.DATA_DIR (or colocated input files)
OUTPUT_DIR = Path(__file__).resolve().parent / "runs" / "convex_solver"
HEADWAY_MINUTES = [3, 9, 15]  # None uses the inherited or explicitly supplied frequency
FREQUENCY_OVERRIDE = None

SOLVER_CONFIG = ConvexSolverConfig()


def fixed_frequency(env, headway=None):
    if headway is not None and (not np.isfinite(headway) or headway <= 0):
        raise ValueError("Headway must be positive and finite (minutes).")
    base = (1.0 / (60.0 * headway) if headway is not None else
            env.f0 if FREQUENCY_OVERRIDE is None else FREQUENCY_OVERRIDE)
    f = np.array(base,
                 dtype=np.float64, copy=True)
    if f.ndim == 0:
        f = np.full(env.n_line, float(f))
    if f.shape != (env.n_line,) or not np.all(np.isfinite(f)) or np.any(f <= 0):
        raise ValueError('Frequency must be positive and finite, with one value per line.')
    return f


def frequency_cases(env, headways):
    requested = [None] if headways is None else ([headways] if np.isscalar(headways) else list(headways))
    if not requested:
        raise ValueError('Provide at least one headway, or None.')
    seen = set()
    for h in requested:
        h = None if h is None else float(h)
        f = fixed_frequency(env, h)
        source = 'environment' if h is None and FREQUENCY_OVERRIDE is None else 'override'
        if np.all(f == f[0]):
            rate = float(f[0])
            headway = 1.0/(60.0*rate) if h is None else h
            tag = 'h' + format(headway, '.12g').replace('.', 'p')
            meta = dict(headway_min=headway, frequency_veh_s=rate, frequency_veh_h=3600*rate,
                        frequency_source=source, nonuniform_frequency_vector_veh_s='')
        else:
            tag = 'env_nonuniform' if source == 'environment' else 'override_nonuniform'
            meta = dict(headway_min='', frequency_veh_s='', frequency_veh_h='',
                        frequency_source=source, nonuniform_frequency_vector_veh_s=json.dumps(f.tolist()))
        if tag in seen:
            raise ValueError(f'Duplicate headway scenario: {tag}')
        seen.add(tag)
        yield tag, f, meta


def atomic_csv(path, header, rows):
    temp = path.with_suffix('.csv.tmp')
    try:
        with temp.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        temp.replace(path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def export_results(env, f, r, info, output_dir, tag, frequency_meta):
    output_dir.mkdir(parents=True, exist_ok=True)
    # Same primary cost and gap convention as nested_ILD; the minimum-based
    # equilibrium cost is also available for the exact convex interpretation.
    header = ['network', 'seed', 'solver_status', 'level', 't', 'tau',
              'od_id', 'section_id', 'origin', 'destination', 'path_id',
              'strategy_id', 'components', 'proportion', 'flow_pax_s',
              'flow_pax_h', 'group_flow_pax_h', 'cost_s', 'weighted_cost_s',
              'delta_U', 'delta_L', 'section_residual_s', 'reference_check_passed',
              'minimum_cost_s', 'delta_U_minimum', 'benchmark_check_passed',
              'accuracy_mode', 'converged', 'recovery_applied', 'raw_delta_U', 'raw_delta_L'] + list(frequency_meta)
    prefix = [env.network, env.seed, info['solver_status']]
    def tail(min_cost):
        return [min_cost, info['delta_U_minimum'], info['benchmark_check_passed'],
                info['accuracy_mode'], info['converged'], info['recovery_applied'],
                info['raw_delta_U'], info['raw_delta_L']] + list(frequency_meta.values())
    def rows():
        for i in range(env.n_path):
            w = int(env.path_od[i])
            origin, dest = env.station_ids[env.od_pairs[w]]
            components = ';'.join(str(int(s)+1) for s in env.paths[i])
            flow = r['v'][i]
            yield prefix + ['upper', '', '', w+1, '', int(origin), int(dest),
                            i+1, '', components, r['p'][i], flow, flow*3600,
                            env.d[w]*3600, r['c_weighted'][i], r['c_weighted'][i],
                            info['delta_U'], info['delta_L'], '', info['reference_check_passed']] + tail(r['c'][i])
        for i in range(env.n_strategy):
            sec = int(env.strategy_section[i])
            origin, dest = env.station_ids[env.sections[sec]]
            components = ';'.join(str(int(env.line_ids[l])) for l in env.strategies[i])
            flow = r['chi'][i]
            share = r['pi'][i]
            yield prefix + ['lower', '', '', '', sec+1, int(origin), int(dest),
                            '', i+1, components, share if np.isfinite(share) else '',
                            flow, flow*3600, r['x'][sec]*3600, r['psi'][i], r['psi'][i],
                            info['delta_U'], info['delta_L'],
                            r['lower_gap'][sec] if np.isfinite(share) else '',
                            info['reference_check_passed']] + tail(r['psi'][i])
    dest = output_dir / f'convex_solver_{env.network}_{tag}.csv'
    atomic_csv(dest, header, rows())
    print(f'Saved: {dest} ({env.n_path + env.n_strategy:,} choices)')
    return dest


def run_case(env, f, tag, frequency_meta, environment_time, output_dir, *, config):
    start = perf_counter()
    model = FixedFrequencyModel(env, f)
    mapping_time = perf_counter() - start
    result, info = solve_convex(env, model, config=config)
    info.update(environment_time_s=environment_time,
                cost_mapping_time_s=mapping_time,
                assignment_wall_s=perf_counter()-start,
                tol_U=config.tol_u, tol_L_s=config.tol_l, benchmark_flow_feas_tol_pax_s=config.benchmark_flow_feas_tol,
                reference_upper_gap_tol=config.reference_upper_gap,
                reference_lower_active_gap_tol_s=config.reference_lower_active_gap_s,
                reference_fw_rel_gap_tol=config.reference_fw_rel_gap,
                reference_feas_tol_pax_s=config.reference_feas_pax_s)
    info['potential_recompute_difference'] = info['potential'] - info['solver_objective']
    print(f"Recovery: {info['recovery_status']} | raw lower={info['raw_delta_L']:.3e} s | "
          f"L1 change={info['recovery_l1_pax_s']:.3e} pax/s")
    if info['recovery_reject_reason']:
        print('Recovery rejection:', info['recovery_reject_reason'])
    print(f"Status: {info['solver_status']} | potential={info['potential']:.10g}\n"
          f"Upper gap={info['delta_U']:.3e}, lower gap={info['delta_L']:.3e} s "
          f"(active sections: {info['delta_L_active']:.3e} s)\n"
          f"Relative FW gap={info['fw_gap_relative']:.3e} | Converged={info['converged']}\n"
          f"Assignment wall time={info['assignment_wall_s']:.3f} s | "
          f"solver-reported time={info['solver_time_s']} s")
    dest = export_results(env, f, result, info, output_dir, tag, frequency_meta)
    return dict(network=env.network, seed=env.seed, **frequency_meta, device='cpu',
                n_OD=env.n_OD, n_path=env.n_path, n_section=env.n_section,
                n_strategy=env.n_strategy, n_line=env.n_line, n_segment=env.n_segment,
                total_demand_pax_h=float(env.demand_hourly.sum()),
                line_ids=json.dumps(env.line_ids.tolist()), frequency_vector_veh_s=json.dumps(f.tolist()),
                cost_config=json.dumps(asdict(env.cost)), result_file=dest.name, **info)


def run_network(module, network, seed, data_dir, headways, output_dir, *, config):
    start = perf_counter()
    env = make_env(module, network, seed, data_dir)
    environment_time = perf_counter() - start
    print(f'\n[{env.network}] OD={env.n_OD:,}, paths={env.n_path:,}, '
          f'strategies={env.n_strategy:,}, demand={env.demand_hourly.sum():,.3f} pax/h', flush=True)
    cases = list(frequency_cases(env, headways))
    summaries = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for tag, f, meta in cases:
        print(f"\nFrequency scenario: {tag} | headway={meta['headway_min']} min", flush=True)
        start = perf_counter()
        try:
            summary = run_case(env, f, tag, meta, environment_time, output_dir, config=config)
        except (RuntimeError, FloatingPointError, ArithmeticError) as exc:
            # Preserve a failed scenario in the batch summary rather than
            # misleadingly omitting it or reporting it as a valid equilibrium.
            summary = dict(network=env.network, seed=env.seed, **meta, device='cpu',
                           accuracy_mode=config.accuracy_mode, converged=False, benchmark_check_passed=False,
                           reference_check_passed=False, solver=config.solver, solver_status='failed',
                           assignment_wall_s=perf_counter()-start, error=str(exc), result_file='')
            if config.solver == 'MOSEK':
                summary.update(formulation=config.power_formulation, mosek_params=json.dumps(config.mosek_params))
            stale = output_dir / f'convex_solver_{env.network}_{tag}.csv'
            if stale.exists():
                print(f'  WARNING: previous result file remains unchanged: {stale}; use this summary to identify failure.')
            print(f'  Scenario failed: {exc}', flush=True)
        summaries.append(summary)
        # Save after each case, so a later interruption does not lose completed rows.
        header = list(dict.fromkeys(k for row in summaries for k in row))
        for extra in ('mosek_version', 'mosek_params'):
            if extra in header:
                header.remove(extra)
                header.append(extra)
        path = output_dir / f'summary_{env.network}.csv'
        atomic_csv(path, header, ([row.get(k, '') for k in header] for row in summaries))
    print(f'Saved combined summary: {path}')
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--network', default=NETWORK,
                        choices=['toy', 'SiouxFalls', 'Singapore', 'all', 'configured'])
    parser.add_argument('--solver', default=SOLVER_CONFIG.solver, choices=['MOSEK', 'CLARABEL', 'SLSQP'])
    parser.add_argument('--formulation', default=SOLVER_CONFIG.power_formulation, choices=['atoms', 'power_cone'])
    parser.add_argument('--mode', default=SOLVER_CONFIG.accuracy_mode, choices=['benchmark', 'reference'])
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--headway', '--headways', nargs='+', type=float, default=HEADWAY_MINUTES)
    group.add_argument('--inherit-frequency', action='store_true')
    parser.add_argument('--tol-u', type=float, default=SOLVER_CONFIG.tol_u)
    parser.add_argument('--tol-l', type=float, default=SOLVER_CONFIG.tol_l)
    args = parser.parse_args()
    config = replace(SOLVER_CONFIG, solver=args.solver, power_formulation=args.formulation,
                     accuracy_mode=args.mode, tol_u=args.tol_u, tol_l=args.tol_l)
    if config.solver in ('MOSEK', 'CLARABEL'):
        require_conic_solver(config.solver)
    module = load_environment()
    print('Environment:', module.__file__)
    selected = list(module.NETWORK_CONFIG) if args.network == 'all' else [
        module.NETWORK if args.network == 'configured' else args.network]
    for network in selected:
        run_network(module, network, args.seed, args.data_dir,
                    None if args.inherit_frequency else args.headway, args.output_dir, config=config)


if __name__ == '__main__':
    main()
