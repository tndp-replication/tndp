"""Plot lower-level equilibrium residuals from the preliminary experiment.

For each network and headway, the figure shows mean residual trajectories
across upper-level iterations, with shaded min–max bands. The horizontal
reference line is set by CONVERGENCE_THRESHOLD (seconds). Curves are faded
at or below this threshold.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter, MultipleLocator

# =============================================================================
# Figure settings
# =============================================================================
ROOT = Path(__file__).resolve().parents[1]
CSV_FILE = ROOT / 'runs' / 'lower_level_preliminary' / 'lower_level_residuals.csv'
OUTPUT_DIR = CSV_FILE.parent / 'figures'

NETWORK = 'all'  # 'all' = all networks present in CSV; or 'SiouxFalls', 'Singapore'
HEADWAYS = (180, 540, 900)  # seconds; f = 1 / headway
ETA_L_VALUES = (0.1, 0.05, 0.01)
MAX_ITERATION = None  # None = use all iterations in CSV; e.g. 50 to display 0..50

COLORS = ['#32658A', '#BA7250', '#438674', '#81729F']
MARKERS = ['o', 's', '^', 'D']
FIG_SIZE = (6.2, 3.45)  # inches; identical for all figures
DPI = 350
BAND_ALPHA = 0.15
MARK_EVERY = 10
X_TICK_STEP = 20
LOG_Y = True
LOG_FLOOR = 1e-8  # s; only protects log(0); CSV is never changed
Y_MIN = 1e-2  # s; fixed default lower y-axis limit for log plots
CONVERGENCE_THRESHOLD = 1e0  # s; horizontal reference line
CONVERGED_ALPHA = 0.30  # opacity of mean curves/markers at or below tolerance
THRESHOLD_COLOR = '#68747E'
SHOW_THRESHOLD_LABEL = True
# 'network': shared y range across the selected headways within each network;
# 'all': shared range across all figures; 'independent': each figure auto-scales.
Y_LIMIT_MODE = 'network'
Y_LIMITS = (1e-2, 1e3)  # Optional explicit (lower, upper), overrides Y_LIMIT_MODE
SHOW_TITLE = False  # Headways are identified by the figure filenames.
SHOW_FIGURES = True


def setup_fonts():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    if 'Times New Roman' in installed:
        family = 'Times New Roman'
    elif 'Tinos' in installed:
        family = 'Tinos'
        print('NOTE: Times New Roman not installed; using Tinos fallback.')
    else:
        family = 'DejaVu Serif'
        print('NOTE: Times New Roman not installed; using DejaVu Serif fallback.')
    plt.rcParams.update({
        'font.family': family,
        'font.size': 13,
        'axes.labelsize': 13.5,
        'xtick.labelsize': 12.5,
        'ytick.labelsize': 12.5,
        'legend.fontsize': 12.5,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.unicode_minus': False,
        'savefig.facecolor': 'white',
        'mathtext.fontset': 'custom',
        'mathtext.rm': family,
        'mathtext.it': family + ':italic',
        'mathtext.bf': family + ':bold',
    })


def read_data(csv_file, network):
    """Load and validate all requested curves before making any figures."""
    required = {'network', 'headway_s', 'eta_L', 'tau', 'T_L',
                'delta_L_avg', 'delta_L_min', 'delta_L_max'}
    groups = {}
    networks = []
    with csv_file.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing CSV columns: {sorted(missing)}')
        for row in reader:
            name = row['network'].strip()
            if network.lower() != 'all' and name.lower() != network.lower():
                continue
            if name not in networks:
                networks.append(name)
            h = float(row['headway_s'])
            eta = float(row['eta_L'])
            headway = next((v for v in HEADWAYS if np.isclose(h, v, rtol=1e-9, atol=1e-12)), None)
            eta_l = next((v for v in ETA_L_VALUES if np.isclose(eta, v, rtol=1e-9, atol=1e-12)), None)
            if headway is None or eta_l is None:
                continue
            tau = int(row['tau'])
            depth = int(row['T_L'])
            avg, lo, hi = (float(row[k]) for k in ('delta_L_avg', 'delta_L_min', 'delta_L_max'))
            groups.setdefault((name, headway, eta_l), []).append((tau, avg, lo, hi, depth))
    if not networks:
        raise ValueError(f'No data for network={network!r} in {csv_file}')
    curves = {}
    for name in networks:
        for headway in HEADWAYS:
            reference_tau = None
            for eta in ETA_L_VALUES:
                key = (name, headway, eta)
                if key not in groups:
                    raise ValueError(f'Missing experiment: {key}. The CSV must contain every selected headway and learning rate.')
                arr = np.asarray(sorted(groups[key]), dtype=float)
                tau, avg, lo, hi, depth = arr.T
                if not np.isfinite(arr).all():
                    raise ValueError(f'Non-finite value in {key}')
                if np.any(depth != depth[0]) or depth[0] < 1 or not np.array_equal(tau, np.arange(int(depth[0]) + 1)):
                    raise ValueError(f'Incomplete or duplicated iteration trajectory in {key}; expected 0..T_L.')
                if np.any(lo < 0) or np.any(avg < 0) or np.any(hi < 0):
                    raise ValueError(f'Negative residual in {key}')
                # Allow only tiny floating-point roundoff in the ordering.
                tol = 1e-12 + 1e-7 * hi
                if np.any(lo > avg + tol) or np.any(avg > hi + tol):
                    raise ValueError(f'Invalid min/avg/max ordering in {key}')
                if MAX_ITERATION is not None:
                    keep = tau <= MAX_ITERATION
                    tau, avg, lo, hi = tau[keep], avg[keep], lo[keep], hi[keep]
                if len(tau) < 2:
                    raise ValueError(f'At least two iterations are required in {key}')
                if reference_tau is not None and not np.array_equal(tau, reference_tau):
                    raise ValueError(f'Iteration grids differ for {name}, headway={headway}')
                reference_tau = tau
                curves[key] = (tau, avg, lo, hi)
    return networks, curves


def display_values(values):
    return np.maximum(values, LOG_FLOOR) if LOG_Y else values


def get_ylim(curves):
    """Use the full min-max range, rather than only mean residuals."""
    if Y_LIMITS is not None:
        lo, hi = Y_LIMITS
        if not np.isfinite([lo, hi]).all() or lo >= hi or (LOG_Y and lo <= 0):
            raise ValueError('Invalid Y_LIMITS')
        return lo, hi
    hi = max(float(display_values(c[3]).max()) for c in curves)
    if LOG_Y:
        # Fixed lower bound: smaller residuals are clipped by the axes,
        # not replaced by Y_MIN. Always keep the tolerance line visible.
        high_exp = np.ceil(np.log10(max(hi, CONVERGENCE_THRESHOLD * 1.1, Y_MIN * 1.1)))
        return Y_MIN, 10.0 ** high_exp
    return 0.0, max(hi * 1.08, CONVERGENCE_THRESHOLD * 1.1)


def split_at_threshold(tau, avg):
    """Insert crossings at the tolerance; return two masked curve segments.

    Interpolate in log coordinates for log plots, preserving the visual
    geometry of Matplotlib's line segments. An upward crossing restores
    full opacity; the test uses the mean residual, not its min/max band.
    """
    y = display_values(avg)
    x_out, y_out = [float(tau[0])], [float(y[0])]
    threshold = CONVERGENCE_THRESHOLD
    for j in range(1, len(tau)):
        y0, y1 = float(y[j-1]), float(y[j])
        if min(y0, y1) < threshold < max(y0, y1):
            if LOG_Y:
                weight = (np.log(threshold) - np.log(y0)) / (np.log(y1) - np.log(y0))
            else:
                weight = (threshold - y0) / (y1 - y0)
            x_out.append(float(tau[j-1] + weight * (tau[j] - tau[j-1])))
            y_out.append(threshold)
        x_out.append(float(tau[j]))
        y_out.append(y1)
    x, y = np.asarray(x_out), np.asarray(y_out)
    return x, np.where(y >= threshold, y, np.nan), np.where(y <= threshold, y, np.nan)


def draw_mean_curve(ax, tau, avg, i):
    x, above, below = split_at_threshold(tau, avg)
    color = COLORS[i]
    for values, alpha in ((below, CONVERGED_ALPHA), (above, 1.0)):
        ax.plot(x, values, color=color, alpha=alpha, linewidth=1.85,
                solid_joinstyle='round', solid_capstyle='round', zorder=3)
    # Keep markers on the original iteration grid, not interpolated crossings.
    indices = np.arange(0, len(tau), MARK_EVERY)
    for reached, alpha in ((True, CONVERGED_ALPHA), (False, 1.0)):
        idx = indices[(avg[indices] <= CONVERGENCE_THRESHOLD) == reached]
        ax.plot(tau[idx], display_values(avg[idx]), linestyle='none',
                color=color, alpha=alpha, marker=MARKERS[i], markersize=5.1,
                markeredgewidth=0.75, markeredgecolor='white', zorder=4)


def make_plot(name, headway, curves, ylim, output_dir):
    fig, ax = plt.subplots(figsize=FIG_SIZE, facecolor='white')
    fig.subplots_adjust(left=0.15, right=0.955, bottom=0.145, top=0.865 if not SHOW_TITLE else 0.81)
    handles = []
    max_tau = 0

    # Draw all shaded bands first, so no band hides another mean curve.
    for i, eta in enumerate(ETA_L_VALUES):
        tau, avg, lo, hi = curves[(name, headway, eta)]
        ax.fill_between(tau, display_values(lo), display_values(hi),
                        color=COLORS[i], alpha=BAND_ALPHA, linewidth=0, zorder=2)
    for i, eta in enumerate(ETA_L_VALUES):
        tau, avg, lo, hi = curves[(name, headway, eta)]
        max_tau = max(max_tau, int(tau[-1]))
        label = rf'$\eta_L={eta:g}$'
        draw_mean_curve(ax, tau, avg, i)
        handles.append(Line2D([0], [0], color=COLORS[i], lw=1.85,
                              marker=MARKERS[i], ms=5.1, markeredgecolor='white',
                              markeredgewidth=0.75, label=label))

    # Use common axis formatting across headways.
    ax.set_xlim(0, max_tau)
    ax.xaxis.set_major_locator(MultipleLocator(X_TICK_STEP))
    ax.set_xlabel(r'Lower-level iteration, $\tau$', labelpad=4)
    ax.set_ylabel('Lower-level equilibrium residual (s)', labelpad=5)
    if LOG_Y:
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=9))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(*ylim)
    ax.axhline(CONVERGENCE_THRESHOLD, color=THRESHOLD_COLOR,
               linestyle=(0, (4, 3)), linewidth=1.0, zorder=2.5)
    if SHOW_THRESHOLD_LABEL and ylim[0] < CONVERGENCE_THRESHOLD < ylim[1]:
        exponent = int(round(np.log10(CONVERGENCE_THRESHOLD)))
        value_label = (rf'$10^{{{exponent}}}$' if np.isclose(CONVERGENCE_THRESHOLD, 10.0 ** exponent)
                       else f'{CONVERGENCE_THRESHOLD:g}')
        ax.annotate('Tolerance: ' + value_label,
                    xy=(0.98, CONVERGENCE_THRESHOLD), xycoords=ax.get_yaxis_transform(),
                    xytext=(0, 4), textcoords='offset points',
                    ha='right', va='bottom', fontsize=12, color=THRESHOLD_COLOR,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.2), zorder=5)
    if SHOW_TITLE:
        ax.set_title(rf'{name}: $f_l=1/{headway}$ veh/s', fontsize=10.5, pad=5)
    ax.grid(axis='y', which='major', color='#D8DEE3', alpha=0.78, linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', which='major', direction='out', length=3.3,
                   width=0.75, color='#4A5660', pad=3)
    ax.tick_params(axis='y', which='minor', length=2, width=0.5, color='#4A5660')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color('#44515D')
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.55, 0.985), columnspacing=1.12,
               handlelength=1.7, handletextpad=0.35)

    # Save the full canvas to preserve the specified dimensions.
    stem = f'Figure_lower_level_{name}_f1_{headway}'
    fig.savefig(output_dir / f'{stem}.png', dpi=DPI)
    fig.savefig(output_dir / f'{stem}.pdf')
    print(f'Saved: {stem}.png and .pdf')
    if LOG_Y and any(np.any(curves[(name, headway, eta)][2] < ylim[0]) for eta in ETA_L_VALUES):
        print(f'  Residuals below {ylim[0]:g} s are outside the displayed y range.')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=CSV_FILE)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--network', default=NETWORK)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    if not HEADWAYS or not ETA_L_VALUES or len(ETA_L_VALUES) > min(len(COLORS), len(MARKERS)):
        raise ValueError('Check HEADWAYS, ETA_L_VALUES, COLORS and MARKERS.')
    if LOG_Y and (not np.isfinite(LOG_FLOOR) or LOG_FLOOR <= 0):
        raise ValueError('LOG_FLOOR must be finite and positive.')
    if not np.isfinite(CONVERGENCE_THRESHOLD) or CONVERGENCE_THRESHOLD <= 0:
        raise ValueError('CONVERGENCE_THRESHOLD must be finite and positive.')
    if LOG_Y and (not np.isfinite(Y_MIN) or not 0 < LOG_FLOOR <= Y_MIN < CONVERGENCE_THRESHOLD):
        raise ValueError('Require 0 < LOG_FLOOR <= Y_MIN < CONVERGENCE_THRESHOLD.')
    if not 0 <= CONVERGED_ALPHA <= 1:
        raise ValueError('CONVERGED_ALPHA must be between 0 and 1.')
    if Y_LIMIT_MODE not in ('network', 'all', 'independent'):
        raise ValueError('Invalid Y_LIMIT_MODE')
    if MARK_EVERY < 1 or X_TICK_STEP <= 0:
        raise ValueError('Invalid marker or tick interval')
    networks, curves = read_data(args.csv, args.network)
    setup_fonts()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in networks:
        for headway in HEADWAYS:
            if Y_LIMIT_MODE == 'all':
                selected = list(curves.values())
            elif Y_LIMIT_MODE == 'network':
                selected = [c for key, c in curves.items() if key[0] == name]
            else:
                selected = [curves[(name, headway, eta)] for eta in ETA_L_VALUES]
            fig = make_plot(name, headway, curves, get_ylim(selected), args.output_dir)
            if args.no_show or not SHOW_FIGURES:
                plt.close(fig)
    print(f'Figures saved to {args.output_dir.resolve()}')
    if SHOW_FIGURES and not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
