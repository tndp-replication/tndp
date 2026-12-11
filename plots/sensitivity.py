"""Plot the parameter sensitivity experiment from saved CSV trajectories.

Rows represent upper-level learning rates, columns represent unrolling
depths, and curves represent mirror-descent step sizes. Open circles and
vertical lines identify first convergence; subsequent segments are faded.
The parameter grid is inferred from the recorded experiments.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

# =====================================================================
# Figure settings
# =====================================================================
ROOT = Path(__file__).resolve().parents[1]
CSV_FILE = ROOT / 'runs' / 'sensitivity' / 'sensitivity.csv'
OUTPUT_DIR = None                 # None -> figures/ beside input CSV
NETWORK = 'all'                   # or 'SiouxFalls', 'Singapore', 'toy'
METRICS = ('objective_per_hour',)
X_AXIS = 'elapsed_s'              # or 'design_iteration'
X_LIMITS = None                   # None -> use time_limit_s from CSV for elapsed_s
Y_LIMITS = {
    'objective_per_hour': None,
    'objective': None,
    'delta_U': None,
    'delta_L': None,
    'delta_L_max': None,
    'delta_L_avg': None,
}
LOG_METRICS = {
    'delta_U', 'delta_L', 'delta_L_avg', 'delta_L_max',
    'gradient_norm', 'design_change', 'max_relative_frequency_change'
}
LOG_FLOOR = 1e-12
SHOW_THRESHOLDS = True
SHOW_TITLE = False
SHOW_FIGURES = True
SAVE_PDF = True
SAVE_PNG = True
DPI = 350
FIG_SIZE = (7, 4.51)                   # None -> adapt to grid shape
PANEL_WIDTH = 1.65                # inches
PANEL_HEIGHT = 1.65
FONT_SIZE = 9
AXIS_LABEL_SIZE = 10
TICK_SIZE = 8
LEGEND_SIZE = 9
TITLE_SIZE = 10
LINE_WIDTH = 1.35
LIGHTEN_ALPHA = 0.28              # post-convergence line alpha
VLINE_ALPHA = 0.40
VLINE_WIDTH = 0.85
VLINE_STYLE = (0, (3.5, 2.8))
CIRCLE_SIZE = 18                  # scatter size (points^2)
CIRCLE_LINEWIDTH = 1.0
ANNOTATION_SIZE = 7.5
ANNOTATION_BASE_OFFSET = (3.0, 4.0)  # in points
ANNOTATION_STACK_DY = 8.0         # extra offset per mu-curve to avoid overlap
COLORS = ['#32658A', '#BA7250', '#438674', '#81729F', '#B39A48', '#68747E']
LINE_STYLES = ['-', '--', '-.', ':']
# =====================================================================

METRIC_LABELS = {
    'objective_per_hour': 'Approximate objective ($/h)',
    'objective': 'Approximate objective ($/s)',
    'passenger_cost': 'Passenger cost ($/s)',
    'operating_cost': 'Operating cost ($/s)',
    'delta_U': 'Upper-level equilibrium gap',
    'delta_L': 'Terminal lower-level residual (s)',
    'delta_L_avg': 'Mean lower-level residual (s)',
    'delta_L_max': 'Maximum lower-level residual (s)',
    'gradient_norm': 'Gradient norm',
    'clipped_gradient_norm': 'Clipped gradient norm',
    'clipping_ratio': 'Cumulative clipping ratio',
    'design_change': 'Maximum frequency change (veh/s)',
    'max_relative_frequency_change': 'Maximum relative frequency change',
}
THRESHOLD_COLUMNS = {
    'delta_U': 'upper_gap_tol',
    'delta_L': 'lower_gap_reference',
    'delta_L_avg': 'lower_gap_reference',
    'delta_L_max': 'lower_gap_reference',
}


def setup_fonts():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ('Times New Roman', 'Tinos', 'DejaVu Serif') if f in installed), 'DejaVu Serif')
    if family != 'Times New Roman':
        print(f'NOTE: Times New Roman unavailable; using {family}.')
    plt.rcParams.update({
        'font.family': family,
        'font.size': FONT_SIZE,
        'axes.labelsize': AXIS_LABEL_SIZE,
        'xtick.labelsize': TICK_SIZE,
        'ytick.labelsize': TICK_SIZE,
        'legend.fontsize': LEGEND_SIZE,
        'axes.titlesize': TITLE_SIZE,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.unicode_minus': False,
        'savefig.facecolor': 'white',
        'mathtext.fontset': 'custom',
        'mathtext.rm': family,
        'mathtext.it': family + ':italic',
        'mathtext.bf': family + ':bold',
    })


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else math.nan
    except (TypeError, ValueError):
        return math.nan


def read_data(path: Path, network: str, metrics, x_axis: str):
    required = {
        'network', 'eta_U', 'T_U', 'mu', 'design_iteration', 'elapsed_s',
        'status', 'row_type', 'time_limit_s', 'is_converged', 'has_converged',
        'first_convergence_iteration', 'first_convergence_time_s', x_axis, *metrics
    }
    groups = defaultdict(list)
    # Read plain or gzip-compressed CSV trajectories.
    opener = gzip.open if path.suffix.lower() == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing CSV columns: {sorted(missing)}')
        for row in reader:
            name = row['network']
            if network.lower() != 'all' and name.lower() != network.lower():
                continue
            eta, depth, mu = (number(row[k]) for k in ('eta_U', 'T_U', 'mu'))
            if not all(math.isfinite(v) and v > 0 for v in (eta, depth, mu)) or not depth.is_integer():
                raise ValueError(f'Invalid parameter values at CSV line {reader.line_num}')
            groups[(name, eta, int(depth), mu)].append(row)
    if not groups:
        raise ValueError(f'No parameter combinations for network={network!r} in {path}')

    results = {}
    for key, rows in groups.items():
        run_ids = {r.get('run_id', '') for r in rows}
        if len(run_ids) > 1:
            raise ValueError(f'Multiple runs for {key}: {run_ids}. Plot separate CSVs; repetitions are not automatically pooled.')
        data = [r for r in rows if r.get('row_type', '') == 'iteration']
        data.sort(key=lambda r: number(r.get('design_iteration')))
        it = [number(r.get('design_iteration')) for r in data]
        if any(not math.isfinite(v) for v in it) or len(set(it)) != len(it):
            raise ValueError(f'Invalid or duplicate iteration indices in {key}')
        time_limits = {number(r.get('time_limit_s')) for r in rows}
        time_limits = {v for v in time_limits if math.isfinite(v) and v > 0}
        if len(time_limits) > 1:
            print(f'WARNING: multiple time limits for {key}; using max={max(time_limits):g}')
        results[key] = {
            'data': data,
            'rows': rows,
            'status': rows[-1].get('status', '') or 'unknown',
            'time_limit_s': max(time_limits) if time_limits else math.nan,
            'first_convergence_time_s': number(rows[-1].get('first_convergence_time_s')),
            'first_convergence_iteration': number(rows[-1].get('first_convergence_iteration')),
            'has_converged': int(number(rows[-1].get('has_converged')) == 1),
        }
    return results


def threshold_for(runs, metric):
    col = THRESHOLD_COLUMNS.get(metric)
    if not SHOW_THRESHOLDS or col is None:
        return None
    vals = {number(row.get(col)) for run in runs.values() for row in run['rows']}
    vals = {v for v in vals if math.isfinite(v) and v > 0}
    if len(vals) > 1:
        print(f'WARNING: different {col} values; no common threshold line is drawn.')
        return None
    return next(iter(vals), None)


def limits(values, log=False, include=None):
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if include is not None:
        vals = np.append(vals, include)
    if log:
        vals = vals[vals > 0]
    if not len(vals):
        return (1e-5, 1.0) if log else (0.0, 1.0)
    lo, hi = float(vals.min()), float(vals.max())
    if log:
        return (10**math.floor(math.log10(lo)-0.04), 10**math.ceil(math.log10(hi)+0.04))
    pad = 0.06*(hi-lo) if hi > lo else max(abs(lo)*0.06, 1e-8)
    return lo-pad, hi+pad


def series(run, metric, x_axis):
    x = np.array([number(r.get(x_axis)) for r in run['data']], dtype=float)
    y = np.array([number(r.get(metric)) for r in run['data']], dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if metric in LOG_METRICS:
        valid &= y >= 0
        y = np.maximum(y, LOG_FLOOR)
    return np.where(valid, x, np.nan), np.where(valid, y, np.nan)


def convergence_location(run, x, y, x_axis):
    if not run['has_converged']:
        return None
    t_conv = run['first_convergence_time_s'] if x_axis == 'elapsed_s' else run['first_convergence_iteration']
    if not math.isfinite(t_conv):
        return None
    valid = np.isfinite(x) & np.isfinite(y)
    xv = x[valid]
    yv = y[valid]
    if xv.size == 0:
        return None
    # Locate the recorded convergence point on the available trajectory.
    idx_exact = np.where(np.isclose(xv, t_conv, rtol=0.0, atol=1e-9))[0]
    if idx_exact.size:
        idx = int(idx_exact[0])
    else:
        idx_ge = np.where(xv >= t_conv)[0]
        idx = int(idx_ge[0]) if idx_ge.size else int(np.argmin(np.abs(xv - t_conv)))
    return float(xv[idx]), float(yv[idx]), float(t_conv)


def time_budget_for_network(runs):
    vals = {run['time_limit_s'] for run in runs.values() if math.isfinite(run['time_limit_s']) and run['time_limit_s'] > 0}
    if not vals:
        return None
    if len(vals) > 1:
        print(f'WARNING: multiple time budgets in one network figure: {sorted(vals)}. Using max.')
    return max(vals)


def plot_network(name, runs, metric, x_axis, out_dir, styles):
    etas = sorted({k[1] for k in runs})
    depths = sorted({k[2] for k in runs})
    mus = sorted({k[3] for k in runs})
    nr, nc = len(etas), len(depths)
    width, height = FIG_SIZE or (max(4.0, 0.8 + nc*PANEL_WIDTH), max(2.8, 0.8 + nr*PANEL_HEIGHT + 0.75))
    fig, axes = plt.subplots(nr, nc, figsize=(width, height), squeeze=False, sharex=True, sharey=True)

    threshold = threshold_for(runs, metric)
    traces = {key: series(run, metric, x_axis) for key, run in runs.items()}
    x_all = np.concatenate([x[np.isfinite(x)] for x, y in traces.values() if np.isfinite(x).any()]) if traces else np.array([])
    y_all = np.concatenate([y[np.isfinite(y)] for x, y in traces.values() if np.isfinite(y).any()]) if traces else np.array([])
    log = metric in LOG_METRICS

    if X_LIMITS is not None:
        xlim = X_LIMITS
    elif x_axis == 'elapsed_s':
        budget = time_budget_for_network(runs)
        if budget is None:
            xmax = float(x_all.max()) if x_all.size else 1.0
            xlim = (0.0, max(xmax*1.02, 1e-9))
        else:
            xlim = (0.0, budget)
    else:
        xmax = float(x_all.max()) if x_all.size else 1.0
        xlim = (0.0, max(xmax*1.02, 1e-9))

    ylim = Y_LIMITS.get(metric) or limits(y_all, log, threshold)
    if xlim[1] <= xlim[0] or ylim[1] <= ylim[0] or (log and ylim[0] <= 0):
        raise ValueError(f'Invalid axis limits for {metric}: {xlim}, {ylim}')

    for i, eta in enumerate(etas):
        for j, depth in enumerate(depths):
            ax = axes[i, j]
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', color='0.88', linewidth=0.5)
            ax.set_axisbelow(True)
            if log:
                ax.set_yscale('log')
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                formatter = ScalarFormatter(useMathText=True)
                formatter.set_powerlimits((-3, 4))
                ax.yaxis.set_major_formatter(formatter)
            ax.tick_params(direction='out', length=3, width=0.7, pad=2)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            if x_axis == 'elapsed_s':
                if xlim[1] <= 120:
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=False))
                else:
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=False))
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            if i == 0:
                ax.set_title(rf'$T_U={depth}$', pad=7)
            if j == 0:
                ax.set_ylabel(rf'$\eta_U={eta:g}$', labelpad=5)
            if threshold is not None:
                ax.axhline(threshold, color='0.48', linewidth=0.85, linestyle='--', zorder=1)

            plotted = 0
            for mu_idx, mu in enumerate(mus):
                key = (name, eta, depth, mu)
                if key not in traces:
                    continue
                run = runs[key]
                x, y = traces[key]
                valid = np.isfinite(x) & np.isfinite(y)
                if not valid.any():
                    continue
                color, ls = styles[mu]
                plotted += 1
                loc = convergence_location(run, x, y, x_axis)

                if loc is None:
                    ax.plot(x, y, color=color, linestyle=ls, linewidth=LINE_WIDTH,
                            marker='o' if valid.sum() == 1 else None, markersize=3, zorder=3)
                else:
                    x_conv_plot, y_conv_plot, t_conv = loc
                    # Pre-convergence: full-opacity.
                    x_pre = np.where(valid & (x <= x_conv_plot + 1e-12), x, np.nan)
                    y_pre = np.where(valid & (x <= x_conv_plot + 1e-12), y, np.nan)
                    ax.plot(x_pre, y_pre, color=color, linestyle=ls, linewidth=LINE_WIDTH, zorder=3)
                    # Post-convergence: lighter.
                    x_post = np.where(valid & (x >= x_conv_plot - 1e-12), x, np.nan)
                    y_post = np.where(valid & (x >= x_conv_plot - 1e-12), y, np.nan)
                    ax.plot(x_post, y_post, color=color, linestyle=ls, linewidth=LINE_WIDTH,
                            alpha=LIGHTEN_ALPHA, zorder=2)
                    # Convergence marker.
                    ax.scatter([x_conv_plot], [y_conv_plot], s=CIRCLE_SIZE, facecolors='white',
                               edgecolors=color, linewidths=CIRCLE_LINEWIDTH, zorder=4)
                    # Vertical dashed line.
                    ax.axvline(x_conv_plot, color=color, linewidth=VLINE_WIDTH,
                               linestyle=VLINE_STYLE, alpha=VLINE_ALPHA, zorder=1)
                    # Time annotation.
                    if x_axis == 'elapsed_s':
                        label = f'{t_conv:.1f}s' if t_conv < 100 else f'{t_conv:.0f}s'
                    else:
                        label = f'{int(round(t_conv))}'
                    dx, dy = ANNOTATION_BASE_OFFSET
                    dy = dy + mu_idx*ANNOTATION_STACK_DY
                    ax.annotate(label, xy=(x_conv_plot, y_conv_plot), xytext=(dx, dy),
                                textcoords='offset points', ha='left', va='bottom',
                                fontsize=ANNOTATION_SIZE, color=color, zorder=5,
                                annotation_clip=False)
            if plotted == 0:
                ax.text(0.5, 0.5, 'No valid data', transform=ax.transAxes,
                        ha='center', va='center', color='0.5', fontsize=TICK_SIZE)

    handles = [
        Line2D([0], [0], color=styles[mu][0], linestyle=styles[mu][1],
               linewidth=LINE_WIDTH, label=rf'$\mu={mu:g}$')
        for mu in mus
    ]
    if threshold is not None:
        handles.append(Line2D([0], [0], color='0.48', linestyle='--', linewidth=0.85,
                              label=f'Tolerance: {threshold:g}'))
    handles.extend([
        Line2D([0], [0], color='0.35', linestyle='-',
               linewidth=LINE_WIDTH, alpha=LIGHTEN_ALPHA,
               label='After convergence'),
        Line2D([0], [0], color='0.35', marker='o',
               markerfacecolor='white',
               markeredgecolor='0.35',
               markeredgewidth=CIRCLE_LINEWIDTH,
               linestyle='none', label='First convergence'),
    ])

    ncol = len(handles)
    top_space = 0.54 + (0.27 if SHOW_TITLE else 0)
    fig.subplots_adjust(left=min(0.28, 0.93/width), right=1-0.12/width,
                        bottom=0.47/height, top=1-top_space/height,
                        wspace=0.15, hspace=0.19)
    fig.supxlabel('Computing time (s)' if x_axis == 'elapsed_s' else 'Design iteration',
                  y=0.065/height, fontsize=AXIS_LABEL_SIZE)
    fig.supylabel(METRIC_LABELS.get(metric, metric), x=0.08/width, fontsize=AXIS_LABEL_SIZE)
    if SHOW_TITLE:
        fig.suptitle(name, y=1-0.03/height, fontsize=TITLE_SIZE)
    fig.legend(handles=handles, loc='upper center', ncol=ncol, frameon=False,
               bbox_to_anchor=(0.54, 1-(0.28 if SHOW_TITLE else 0.025)/height),
               columnspacing=1.15, handlelength=2.0, handletextpad=0.45)

    suffix = '' if metric == 'objective_per_hour' else f'_{metric}'
    x_suffix = '_iteration' if x_axis == 'design_iteration' else ''
    stem = out_dir / f'Figure_sensitivity_{name}{suffix}{x_suffix}'
    if SAVE_PDF:
        fig.savefig(stem.with_suffix('.pdf'))
    if SAVE_PNG:
        fig.savefig(stem.with_suffix('.png'), dpi=DPI)

    counts = Counter(run['status'] for run in runs.values())
    expected = nr*nc*len(mus)
    no_data = sum(not np.isfinite(y).any() for x, y in traces.values())
    print(f'{name}, {metric}: {nr} x {nc} panels, {len(mus)} mu values; '
          f'{len(runs)}/{expected} combinations, {no_data} without valid data; {dict(counts)}')
    if len(runs) < expected:
        print('  WARNING: missing combinations are left blank, not interpolated.')
    print(f'  Saved: {stem} (.pdf/.png according to settings)')
    if not SHOW_FIGURES:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=CSV_FILE)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--network', default=NETWORK)
    parser.add_argument('--metrics', nargs='+', default=METRICS)
    parser.add_argument('--x-axis', choices=('elapsed_s', 'design_iteration'), default=X_AXIS)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    global SHOW_FIGURES
    if args.no_show:
        SHOW_FIGURES = False

    # Prefer a locally generated CSV; otherwise use the compressed results.
    if not args.csv.is_file() and args.csv.suffix.lower() == '.csv':
        compressed_csv = args.csv.with_suffix('.csv.gz')
        if compressed_csv.is_file():
            args.csv = compressed_csv

    if not args.csv.is_file():
        raise FileNotFoundError(
            f'CSV not found: {args.csv}. '
            'Run sensitivity.py first or specify --csv.'
        )
    if not SAVE_PDF and not SAVE_PNG and not SHOW_FIGURES:
        raise ValueError('Enable at least one output format or SHOW_FIGURES.')

    setup_fonts()
    runs = read_data(args.csv, args.network, args.metrics, args.x_axis)
    out = args.output_dir or args.csv.parent / 'figures'
    out.mkdir(parents=True, exist_ok=True)

    names = sorted({k[0] for k in runs}, key=lambda n: ({'SiouxFalls': 0, 'Singapore': 1}.get(n, 2), n))
    all_mus = sorted({k[3] for k in runs})
    styles = {
        mu: (COLORS[k % len(COLORS)], LINE_STYLES[(k // len(COLORS)) % len(LINE_STYLES)])
        for k, mu in enumerate(all_mus)
    }

    for name in names:
        subset = {k: v for k, v in runs.items() if k[0] == name}
        for metric in args.metrics:
            plot_network(name, subset, metric, args.x_axis, out, styles)

    if SHOW_FIGURES:
        plt.show()


if __name__ == '__main__':
    main()
