"""Run the nested ILD assignment process and plot Wardrop-check figures.

This script reads the current unified environment.py settings (network data,
OD generation, cost parameters, and default algorithmic parameters), runs the
nested ILD assignment process under a fixed frequency vector, and produces TWO
separate figures:

1) upper-level path Wardrop check: path costs and path-flow proportions across
   upper iterations t;
2) lower-level strategy Wardrop check: strategy costs and strategy-flow
   proportions across lower iterations tau, taken from the final upper iterate.

A long-format CSV per network and headway contains the upper path trace and
the terminal lower strategy trace. Figures are saved in runs/nested_ILD/figure/.
Both modes export one summary CSV per network and run, with one row per
headway. The same demand and network are reused across cases. Tolerance
mode exports only the terminal state per headway, using the fixed-mode
long-format schema. No separate convergence CSVs are written.

It is primarily intended for the toy-network assignment illustration, but it
can also be used on SiouxFalls and Singapore. For larger networks, the target
paths/strategies can be chosen automatically or manually through the interfaces
below.

Two modes share the same costs and log-domain ILD updates:
    fixed: fixed-depth traces and Wardrop-check figures;
    tolerance: residual-controlled assignment, no plots, final solution,
               and timing summary.
The tolerance mode keeps uniform lower initialization at every call and
never performs an upper update after a failed lower solve.

Recommended usage:
    python nested_ILD.py --network SiouxFalls --mode tolerance --device cpu --headway 3 9 15
    python nested_ILD.py --network toy
or simply edit the USER SETTINGS block.
"""
from __future__ import annotations

import argparse
import csv
import math
import json
from time import perf_counter
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

# Experiment settings
NETWORK = "Singapore"                     # toy / SiouxFalls / Singapore
MODE = "tolerance"                       # "fixed" or "tolerance"
# None -> inherit env.f0 (preserves the toy baseline); [3, 9, 15] -> batch.
# Values are headways in minutes; each case sets ALL line frequencies to 1/(60*h).
HEADWAY_MINUTES = [3,9,15]               # e.g. [3, 9, 15], [9], or None
# Tolerance mode: ignore T_U/T_L and stop by the actual residuals.
from tndp.config import AssignmentToleranceConfig
_TOLERANCE = AssignmentToleranceConfig()
TOL_U = _TOLERANCE.tol_u
TOL_L = _TOLERANCE.tol_l              # seconds, maximum over all sections
MAX_T_U = _TOLERANCE.max_t_u          # safety limits, NOT prescribed depths
MAX_T_L = _TOLERANCE.max_t_l          # per lower-level call
TIME_LIMIT_S = _TOLERANCE.time_limit_s
# Fixed mode records traces and figures. Tolerance mode saves
# the final full-network solution plus one combined summary.
SEED = None                         # None -> inherit environment.py default
DATA_DIR = None                     # None -> auto-detect ./data or script folder
DEVICE = None                       # None -> inherit environment settings
DTYPE = None                        # None -> inherit environment settings
OUTPUT_DIR = Path(__file__).resolve().parent / "runs" / "nested_ILD"
EXPORT_ALL_CHOICES = True  # False: export only paths/strategies shown in the figures
SAVE_PDF = True
SAVE_PNG = True
DPI = 350
SHOW_FIGURES = False

# If None, use environment.algorithm.eta_U / T_U / eta_L / T_L.
ETA_U_OVERRIDE = None
T_U_OVERRIDE = None
ETA_L_OVERRIDE = None
T_L_OVERRIDE = None

# Whether to bias the initial upper-level path split for the selected OD.
# This is mainly useful for the toy-network illustration.
USE_BIASED_INITIAL_SPLIT = {
    "toy": True,
    "SiouxFalls": False,
    "Singapore": False,
}
P0_BIAS = 0.95
P0_EPS = 1e-4

# Manual selection interfaces, using 1-based IDs as in the paper.
# Leave as None to auto-select.
TARGET_PATH_IDS_1BASED = {
    "toy": (2, 3),      # matches the current unified toy environment
    "SiouxFalls": None,
    "Singapore": None,
}
# If given, STRATEGY IDs take precedence; otherwise SECTION ID is used.
TARGET_STRATEGY_IDS_1BASED = {
    "toy": (1, 2, 3),
    "SiouxFalls": None,
    "Singapore": None,
}
TARGET_SECTION_ID_1BASED = {
    "toy": 1,
    "SiouxFalls": None,
    "Singapore": None,
}

# Plot appearance.
# Figure styling is in plots/nested_ild.py.
# ---------------------------------------------------------------------
# Assignment routines
# ---------------------------------------------------------------------

from tndp.ops import group_log_normalize
from tndp.assignment import run_upper_trace, run_lower_trace, run_tolerance_assignment
from tndp.assignment_diagnostics import summarize_assignment
from tndp.diagnostics import synchronize
from tndp.environment_io import load_environment_module, build_environment


# ---------------------------------------------------------------------
# Target selection and initialization
# ---------------------------------------------------------------------


def paths_by_od(env):
    groups = defaultdict(list)
    for r, w in enumerate(env.path_od):
        groups[int(w)].append(int(r))
    return dict(groups)


def base_path_times(env, frequency=None):
    """Simple free-flow proxy: sum of section times along each path."""
    _, N = env.frequency_matrices(env.f0 if frequency is None else frequency)
    strategy_time = np.asarray(N.T @ env.t).ravel()
    section_time = np.full(env.n_section, np.inf)
    np.minimum.at(section_time, env.strategy_section, strategy_time)
    return np.asarray(env.Lambda.T @ section_time).ravel()


def choose_target_paths(env, manual_ids_1based=None, frequency=None):
    grouped = paths_by_od(env)
    if manual_ids_1based:
        ids = [int(x) - 1 for x in manual_ids_1based]
        if len(ids) < 2:
            raise ValueError('Need at least two target paths for the upper-level figure.')
        for r in ids:
            if not (0 <= r < env.n_path):
                raise ValueError(f'Invalid path ID: {r+1}')
        ods = {int(env.path_od[r]) for r in ids}
        if len(ods) != 1:
            raise ValueError('Target paths must belong to the same OD pair.')
        return int(next(iter(ods))), tuple(ids)

    # Auto-select the OD with the most paths; tie-break by OD demand.
    free_time = base_path_times(env, frequency)
    candidates = [
        (len(rs), float(env.demand_hourly[w]), -min(free_time[r] for r in rs), w, rs)
        for w, rs in grouped.items() if len(rs) >= 2
    ]
    if not candidates:
        raise ValueError('No OD pair with at least two feasible paths exists in this environment.')
    _, _, _, w, rs = max(candidates)
    # Pick the two shortest free-flow paths for a clean comparison.
    rs = sorted(rs, key=lambda r: (free_time[r], r))[:2]
    return int(w), tuple(int(r) for r in rs)


def choose_initial_logp(data, target_od: int, target_paths: Sequence[int], use_bias: bool):
    logp = group_log_normalize(data['p0'].log(), data['path_od'], data['n_OD'])
    if not use_bias:
        return logp

    all_paths = torch.where(data['path_od'] == int(target_od))[0]
    m = int(all_paths.numel())
    if m < 2 or len(target_paths) < 2:
        return logp

    shares = torch.full((m,), 1.0 / m, dtype=logp.dtype, device=logp.device)
    local_index = {int(r.item()): i for i, r in enumerate(all_paths)}
    p1, p2 = int(target_paths[0]), int(target_paths[1])
    if p1 not in local_index or p2 not in local_index:
        return logp
    idx1, idx2 = local_index[p1], local_index[p2]
    shares[:] = P0_EPS
    remainder = 1.0 - P0_BIAS - P0_EPS * (m - 2)
    if remainder <= 0:
        raise ValueError('Choose a smaller P0_EPS or P0_BIAS.')
    shares[idx1] = P0_BIAS
    shares[idx2] = remainder
    logp = logp.clone()
    logp[all_paths] = shares.log()
    return logp


# ---------------------------------------------------------------------
# Nested ILD traces
# ---------------------------------------------------------------------


def choose_target_strategies(env, final_x, final_pi, target_paths, manual_strategy_ids_1based=None,
                             manual_section_id_1based=None):
    if manual_strategy_ids_1based:
        ids = tuple(int(x) - 1 for x in manual_strategy_ids_1based)
        for k in ids:
            if not (0 <= k < env.n_strategy):
                raise ValueError(f'Invalid strategy ID: {k+1}')
        sections = {int(env.strategy_section[k]) for k in ids}
        if len(sections) != 1:
            raise ValueError('Target strategies must belong to the same section.')
        return int(next(iter(sections))), ids

    if manual_section_id_1based is not None:
        section = int(manual_section_id_1based) - 1
        if not (0 <= section < env.n_section):
            raise ValueError(f'Invalid section ID: {section+1}')
        ks = [k for k, s in enumerate(env.strategy_section) if int(s) == section]
        if len(ks) < 2:
            raise ValueError('The chosen section has fewer than two strategies.')
        shares = final_pi[ks].detach().cpu().numpy()
        order = np.argsort(-shares)
        chosen = tuple(int(ks[i]) for i in order[:min(3, len(ks))])
        return section, chosen

    # Auto-select a section from the chosen upper-level paths, if possible.
    preferred_sections = []
    for r in target_paths:
        preferred_sections.extend(int(s) for s in env.paths[r])
    preferred_sections = list(dict.fromkeys(preferred_sections))

    def candidate_list(section_pool):
        out = []
        for s in section_pool:
            ks = [k for k, sec in enumerate(env.strategy_section) if int(sec) == s]
            if len(ks) >= 2:
                out.append((float(final_x[s].item()), len(ks), -min(ks), s, ks))
        return out

    candidates = candidate_list(preferred_sections)
    if not candidates:
        candidates = candidate_list(range(env.n_section))
    if not candidates:
        raise ValueError('No section with at least two strategies exists.')

    _, _, _, section, ks = max(candidates)
    shares = final_pi[ks].detach().cpu().numpy()
    order = np.argsort(-shares)
    chosen = tuple(int(ks[i]) for i in order[:min(3, len(ks))])
    return int(section), chosen


# ---------------------------------------------------------------------
# Lazy plotting imports keep tolerance-mode runs headless.
# ---------------------------------------------------------------------
def setup_fonts():
    from plots.nested_ild import setup_fonts as setup
    return setup()


def plot_upper_wardrop(*args, **kwargs):
    from plots.nested_ild import plot_upper_wardrop as plot
    return plot(*args, save_pdf=SAVE_PDF, save_png=SAVE_PNG, dpi=DPI, **kwargs)


def plot_lower_wardrop(*args, **kwargs):
    from plots.nested_ild import plot_lower_wardrop as plot
    return plot(*args, save_pdf=SAVE_PDF, save_png=SAVE_PNG, dpi=DPI, **kwargs)


# ---------------------------------------------------------------------
# CSV export (one file per network, both levels in long format)
# ---------------------------------------------------------------------

def export_csv(env, upper, lower, target_paths, strategy_ids,
               eta_u, t_u, eta_l, t_l, out_dir, headway_tag, frequency_meta,
               run_meta, terminal_only=False):
    """Record full traces (fixed) or terminal choices (tolerance).

    group_flow_pax_h is the OD demand for a path and the fixed final
    section flow for a strategy. All exported IDs are 1-based (station
    and line IDs use the actual environment IDs). No renormalization of
    proportions is applied. A repeated run replaces only its network/headway CSV.
    """
    dest = out_dir / f'nested_ILD_{env.network}_{headway_tag}.csv'
    temp = dest.with_suffix('.csv.tmp')
    header = ['network', 'seed', 'eta_U', 'T_U', 'eta_L', 'T_L',
              'level', 't', 'tau', 'od_id', 'section_id', 'origin',
              'destination', 'path_id', 'strategy_id', 'components',
              'plotted', 'proportion', 'flow_pax_s', 'flow_pax_h',
              'group_flow_pax_h', 'cost_s', 'delta_U', 'delta_L'] + list(frequency_meta) + list(run_meta)
    path_set, strategy_set = set(target_paths), set(strategy_ids)
    path_ids = range(env.n_path) if terminal_only or EXPORT_ALL_CHOICES else target_paths
    lower_ids = range(env.n_strategy) if terminal_only or EXPORT_ALL_CHOICES else strategy_ids
    upper_times = [t_u] if terminal_only else range(t_u+1)
    lower_times = [t_l] if terminal_only else range(t_l+1)
    x = upper['terminal']['x'].detach().cpu().numpy()
    prefix = [env.network, env.seed, eta_u, t_u, eta_l, t_l]
    # Cache identity fields rather than recomputing the route descriptions
    # for every iteration on large instances.
    pmeta = []
    for r in path_ids:
        w = int(env.path_od[r])
        o, d = env.station_ids[env.od_pairs[w]]
        pmeta.append((r, w+1, int(o), int(d),
                      ';'.join(str(int(s)+1) for s in env.paths[r]),
                      int(r in path_set), float(env.q[r])))
    kmeta = []
    for k in lower_ids:
        sec = int(env.strategy_section[k])
        o, d = env.station_ids[env.sections[sec]]
        kmeta.append((k, sec+1, int(o), int(d),
                      ';'.join(str(int(env.line_ids[l])) for l in env.strategies[k]),
                      int(k in strategy_set), float(x[sec])))
    try:
        with temp.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for i, t in enumerate(upper_times):
                du, dl = upper['delta_u'][i], upper['delta_l'][i]
                for r, w, o, d, comp, shown, q in pmeta:
                    share = float(upper['p'][i, r])
                    flow = q * share
                    writer.writerow(prefix + ['upper', t, '', w, '', o, d,
                                    r+1, '', comp, shown, share, flow, flow*3600,
                                    q*3600, float(upper['c'][i, r]), du, dl] + list(frequency_meta.values()) + list(run_meta.values()))
            for i, tau in enumerate(lower_times):
                dl = lower['delta_l'][i]
                for k, sec, o, d, comp, shown, demand in kmeta:
                    share = float(lower['pi'][i, k])
                    flow = demand * share
                    writer.writerow(prefix + ['lower', t_u, tau, '', sec, o, d,
                                    '', k+1, comp, shown, share, flow, flow*3600,
                                    demand*3600, float(lower['psi'][i, k]), '', dl] + list(frequency_meta.values()) + list(run_meta.values()))
        temp.replace(dest)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    print(f'Saved CSV: {dest} ({len(pmeta)*len(upper_times)+len(kmeta)*len(lower_times):,} data rows)')
    return dest


# ---------------------------------------------------------------------
# Tolerance-controlled assignment (same ILD updates, no full flow history)
# ---------------------------------------------------------------------


def atomic_dict_csv(path, fields, rows):
    temp = path.with_suffix('.csv.tmp')
    try:
        with temp.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def make_run_metadata(f, mode, status, delta_u, delta_l, tol_u, tol_l):
    return dict(mode=mode, device=str(f.device), dtype=str(f.dtype).split('.')[-1],
                status=status, converged=int(math.isfinite(delta_u) and math.isfinite(delta_l)
                                              and delta_u < tol_u and delta_l < tol_l))


def export_tolerance_results(env, f, result, eta_u, eta_l, tol_u, tol_l,
                             max_t_u, max_t_l, environment_time, preparation_time,
                             out_dir, biased, headway_tag, frequency_meta):
    """Reuse the fixed-mode CSV schema, retaining only terminal t and tau."""
    final = result['history'][-1]
    run_meta = make_run_metadata(f, 'tolerance', result['status'], final['delta_U'],
                                 final['delta_L'], tol_u, tol_l)
    summary = summarize_assignment(env, f, result, eta_u, eta_l, tol_u, tol_l,
                                   max_t_u, max_t_l, environment_time, preparation_time,
                                   biased, frequency_meta, run_meta)
    z = result['terminal']
    upper = dict(p=z['p'].detach().cpu().numpy()[None, :],
                 c=z['c'].detach().cpu().numpy()[None, :], terminal=z,
                 delta_u=[final['delta_U']], delta_l=[final['delta_L']])
    lower = dict(pi=z['pi'].detach().cpu().numpy()[None, :],
                 psi=z['psi'].detach().cpu().numpy()[None, :], delta_l=[final['delta_L']])
    export_csv(env, upper, lower, (), (), eta_u, result['T_U_actual'], eta_l,
               result['T_L_final'], out_dir, headway_tag, frequency_meta, run_meta,
               terminal_only=True)
    print(f"Status: {result['status']} | delta_U={final['delta_U']:.6e} | "
          f"delta_L={final['delta_L']:.6e} s")
    print(f"Upper updates={result['T_U_actual']}, lower calls={result['lower_calls']}, "
          f"total lower updates={result['total_lower_updates']}")
    print(f"Assignment wall time: {summary['assignment_wall_s']:.6f} s "
          f"(solver only: {result['solve_time_s']:.6f} s)")
    return summary


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def print_selection_summary(env, target_od, target_paths, section_id, strategy_ids):
    od_pair = tuple(int(x) for x in env.od_pairs[target_od] + 1)
    print('\nSelection summary')
    print('-' * 60)
    print(f'OD pair: {od_pair[0]} -> {od_pair[1]} (OD index {target_od+1})')
    for r in target_paths:
        secs = [s + 1 for s in env.paths[r]]
        print(f'  Path {r+1}: sections={secs}')
    nodes = tuple(int(x) for x in env.sections[section_id] + 1)
    print(f'Section: {section_id+1} ({nodes[0]} -> {nodes[1]})')
    for k in strategy_ids:
        lines = [int(env.line_ids[l]) for l in env.strategies[k]]
        print(f'  Strategy {k+1}: lines={lines}')
    print('-' * 60)


def frequency_cases(env, headways):
    """Return (filename tag, nominal vector, CSV metadata) per scenario.

    No edits to env.f0 or the design bounds. Nonuniform inherited frequencies
    retain their exact vector and leave scalar headway/frequency columns blank.
    """
    if headways is None:
        requested = [None]
    elif isinstance(headways, (int, float)):
        requested = [float(headways)]
    else:
        requested = list(headways)
    if not requested:
        raise ValueError('Provide at least one headway, or None to inherit env.f0.')
    cases = []
    tags = set()
    for h in requested:
        if h is None:
            frequencies = np.asarray(env.f0, dtype=float).copy()
            source = 'environment'
        else:
            h = float(h)
            if not math.isfinite(h) or h <= 0:
                raise ValueError('Headways must be positive and finite (minutes).')
            frequencies = np.full(env.n_line, 1.0 / (60.0 * h), dtype=float)
            source = 'override'
        if not np.all(np.isfinite(frequencies)) or not np.all(frequencies > 0):
            raise ValueError('All frequencies must be positive and finite.')
        if np.all(frequencies == frequencies[0]):
            rate = float(frequencies[0])
            headway = h if h is not None else 1.0 / (60.0 * rate)
            # Decimal points are replaced so Path.with_suffix() works reliably.
            tag = 'h' + format(headway, '.12g').replace('.', 'p')
            meta = dict(headway_min=headway, frequency_veh_s=rate,
                        frequency_veh_h=3600.0 * rate, frequency_source=source,
                        nonuniform_frequency_vector_veh_s='')
        else:
            tag = 'env_nonuniform'
            meta = dict(headway_min='', frequency_veh_s='', frequency_veh_h='',
                        frequency_source=source,
                        nonuniform_frequency_vector_veh_s=json.dumps(frequencies.tolist()))
        if tag in tags:
            raise ValueError(f'Duplicate headway scenario: {tag}')
        tags.add(tag)
        cases.append((tag, frequencies, meta))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--network', default=NETWORK, choices=['toy', 'SiouxFalls', 'Singapore'])
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR,
                        help='separate output directory for runs you want to retain')
    parser.add_argument('--show', action='store_true', help='show figures interactively (fixed mode)')
    parser.add_argument('--mode', default=MODE, choices=['fixed', 'tolerance'])
    headway_group = parser.add_mutually_exclusive_group()
    headway_group.add_argument('--headway', '--headways', nargs='+', type=float,
                               default=HEADWAY_MINUTES, metavar='MIN',
                               help='one or more headways in minutes; overrides HEADWAY_MINUTES')
    headway_group.add_argument('--inherit-frequency', action='store_true',
                               help='use env.f0 regardless of HEADWAY_MINUTES')
    parser.add_argument('--device', default=DEVICE, help='inherit environment by default; cpu / cuda / auto')
    parser.add_argument('--dtype', default=DTYPE, choices=['float32', 'float64'])
    parser.add_argument('--tol-u', type=float, default=TOL_U)
    parser.add_argument('--tol-l', type=float, default=TOL_L)
    parser.add_argument('--max-t-u', type=int, default=MAX_T_U)
    parser.add_argument('--max-t-l', type=int, default=MAX_T_L)
    parser.add_argument('--time-limit', type=float, default=TIME_LIMIT_S)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    env_module = load_environment_module()
    print('Environment:', env_module.__file__)

    # Auto-detect data directory.
    data_dir = args.data_dir
    if data_dir is None:
        configured_dir = Path(getattr(env_module, 'DATA_DIR', root / 'data'))
        data_dir = configured_dir if configured_dir.is_dir() else root

    environment_start = perf_counter()
    env = build_environment(env_module, args.network, args.seed, data_dir, args.device, args.dtype)
    environment_time = perf_counter() - environment_start
    eta_u = float(env.algorithm.eta_U if ETA_U_OVERRIDE is None else ETA_U_OVERRIDE)
    t_u = int(env.algorithm.T_U if T_U_OVERRIDE is None else T_U_OVERRIDE)
    eta_l = float(env.algorithm.eta_L if ETA_L_OVERRIDE is None else ETA_L_OVERRIDE)
    t_l = int(env.algorithm.T_L if T_L_OVERRIDE is None else T_L_OVERRIDE)

    if not (math.isfinite(eta_u) and math.isfinite(eta_l) and eta_u > 0 and eta_l > 0):
        raise ValueError('ILD rates must be positive and finite.')
    cases = frequency_cases(env, None if args.inherit_frequency else args.headway)
    summaries = []
    for headway_tag, frequencies, frequency_meta in cases:
        print(f"\nFrequency scenario: {headway_tag} | "
              f"headway={frequency_meta['headway_min']} min | "
              f"frequency={frequency_meta['frequency_veh_h']} veh/h", flush=True)
        summary = run_case(args, env, environment_time, eta_u, t_u, eta_l, t_l,
                           headway_tag, frequencies, frequency_meta)
        if summary is not None:
            summaries.append(summary)
    if summaries:
        path = args.output_dir / f'summary_{env.network}.csv'
        atomic_dict_csv(path, list(summaries[0]), summaries)
        print(f'Saved combined summary: {path}')


def run_case(args, env, environment_time, eta_u, t_u, eta_l, t_l,
             headway_tag, frequencies, frequency_meta):
    """Run one independent scenario from the prescribed initial shares."""
    if args.mode == 'tolerance':
        if not (math.isfinite(args.tol_u) and math.isfinite(args.tol_l)
                and args.tol_u > 0 and args.tol_l > 0 and args.max_t_u >= 0 and args.max_t_l >= 0):
            raise ValueError('Tolerances must be positive and iteration limits nonnegative.')
        if args.time_limit is not None and not (math.isfinite(args.time_limit) and args.time_limit > 0):
            raise ValueError('Time limit must be positive and finite.')
        args.output_dir.mkdir(parents=True, exist_ok=True)
        # Target selection is unnecessary for uniform initialization; keep the
        # biased initialization for the toy illustration, if enabled.
        biased = USE_BIASED_INITIAL_SPLIT.get(env.network, False)
        if biased:
            target_od, target_paths = choose_target_paths(env, TARGET_PATH_IDS_1BASED.get(env.network), frequencies)
        prep_start = perf_counter()
        data = env.to_torch(device=args.device, dtype=args.dtype)
        f = torch.as_tensor(frequencies, device=data['f0'].device, dtype=data['f0'].dtype).clone()
        if biased:
            logp0 = choose_initial_logp(data, target_od, target_paths, True)
        else:
            logp0 = group_log_normalize(data['p0'].log(), data['path_od'], data['n_OD'])
        synchronize(f.device)
        preparation_time = perf_counter() - prep_start
        print(f'[{env.network}] tolerance mode | {f.device} | {f.dtype} | '
              f'eta_U={eta_u:g}, eta_L={eta_l:g}, tol_U={args.tol_u:g}, tol_L={args.tol_l:g} s', flush=True)
        result = run_tolerance_assignment(data, f, eta_u, eta_l, logp0,
                                          args.tol_u, args.tol_l, args.max_t_u, args.max_t_l,
                                          args.time_limit)
        summary = export_tolerance_results(env, f, result, eta_u, eta_l, args.tol_u, args.tol_l,
                                 args.max_t_u, args.max_t_l, environment_time, preparation_time,
                                 args.output_dir, biased, headway_tag, frequency_meta)
        if result['status'] != 'converged':
            print('WARNING: Both equilibrium tolerances were NOT attained; do not report this time as time to equilibrium.')
        return summary

    if t_u < 1 or t_l < 1:
        raise ValueError('Fixed iteration depths must be at least 1.')
    import matplotlib.pyplot as plt
    setup_fonts()
    figure_dir = args.output_dir / 'figures'
    figure_dir.mkdir(parents=True, exist_ok=True)
    prep_start = perf_counter()
    data = env.to_torch(device=args.device, dtype=args.dtype)
    f = torch.as_tensor(frequencies, device=data['f0'].device, dtype=data['f0'].dtype).clone()

    target_od, target_paths = choose_target_paths(env, TARGET_PATH_IDS_1BASED.get(env.network), frequencies)
    logp0 = choose_initial_logp(
        data, target_od, target_paths,
        USE_BIASED_INITIAL_SPLIT.get(env.network, False),
    )
    synchronize(f.device)
    preparation_time = perf_counter() - prep_start
    start = perf_counter()
    upper_trace = run_upper_trace(data, f, eta_u, t_u, eta_l, t_l, logp0)
    synchronize(f.device)
    solve_time = perf_counter() - start

    terminal = upper_trace['terminal']
    history = [dict(T_L_t=t_l, delta_U=float(du), delta_L=float(dl))
               for du, dl in zip(upper_trace['delta_u'], upper_trace['delta_l'])]
    run_meta = make_run_metadata(f, 'fixed', 'fixed_depth_completed',
                                 history[-1]['delta_U'], history[-1]['delta_L'], args.tol_u, args.tol_l)
    result = dict(terminal=terminal, history=history, T_U_actual=t_u, T_L_final=t_l,
                  lower_calls=t_u+1, total_lower_updates=(t_u+1)*t_l,
                  total_lower_cost_evaluations=(t_u+1)*(t_l+1), solve_time_s=solve_time)
    summary = summarize_assignment(env, f, result, eta_u, eta_l, args.tol_u, args.tol_l,
                                   t_u, t_l, environment_time, preparation_time,
                                   USE_BIASED_INITIAL_SPLIT.get(env.network, False),
                                   frequency_meta, run_meta)
    section_id, strategy_ids = choose_target_strategies(
        env,
        terminal['x'],
        terminal['pi'],
        target_paths,
        TARGET_STRATEGY_IDS_1BASED.get(env.network),
        TARGET_SECTION_ID_1BASED.get(env.network),
    )
    lower_trace = run_lower_trace(
        data, f, terminal['x'], section_id, strategy_ids,
        eta_l, t_l, terminal['logpi0'],
    )

    print(f'Network: {env.network}')
    print(f'Using eta_U={eta_u:g}, T_U={t_u}, eta_L={eta_l:g}, T_L={t_l}')
    print_selection_summary(env, target_od, target_paths, section_id, strategy_ids)

    export_csv(env, upper_trace, lower_trace, target_paths, strategy_ids,
               eta_u, t_u, eta_l, t_l, args.output_dir, headway_tag, frequency_meta, run_meta)
    figs = []
    figs.append(plot_upper_wardrop(env, upper_trace, target_od, target_paths, figure_dir, headway_tag))
    figs.append(plot_lower_wardrop(env, lower_trace, figure_dir, headway_tag))

    print('Saved figures to:', figure_dir)
    if SHOW_FIGURES or args.show:
        plt.show()
    else:
        plt.close('all')
    return summary


if __name__ == '__main__':
    main()
