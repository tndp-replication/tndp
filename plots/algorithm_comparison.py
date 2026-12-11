"""Plot equilibrium-based objective trajectories for the three design methods.

For each network, generate an early-time view and a full-budget view using
saved, independently evaluated optimization trajectories. Only available
designs within the time budget that pass equilibrium validation are plotted.
No optimization or equilibrium solver is invoked.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

# Plot settings
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'runs' / 'algorithm_comparison'
OUTPUT_DIR = DATA_DIR / 'figures'
NETWORK = 'all'  # 'all', 'SiouxFalls', 'Singapore'

# Set each pair to (left, right), in seconds. None = (0, recorded budget).
X_LIMITS = {
    'SiouxFalls': {'early': (0, 10), 'full': None},
    'Singapore':  {'early': (0, 60), 'full': None},
}
# None = automatic. Explicit values are in dollars/hour, not scaled units.
Y_LIMITS = {
    'SiouxFalls': {'early': None, 'full': None},
    'Singapore':  {'early': None, 'full': None},
}
# Determine the full-panel y-axis limits from the specified later time window.
# None uses the entire visible time window. The underlying curves are unchanged.
FULL_Y_ZOOM_START = {'SiouxFalls': 5., 'Singapore': 20.}

SHOW_FIGURES = True       # True: call plt.show() after saving all figures
SHOW_CONVERGENCE = True    # Proposed's first-convergence marker and guide
FADE_AFTER_CONVERGENCE = False  # optional: fade actual subsequent Proposed data
SAVE_PDF = True
SAVE_PNG = True
DPI = 350
FIG_SIZE = (4.8, 2.85)
LINE_WIDTH = 1.35
COLORS = {'Proposed': '#32658A', 'Implicit': '#438674', 'Surrogate': '#BA7250'}

METHODS = ('Proposed', 'Implicit', 'Surrogate')
T = 'cumulative_time_s'
Y = 'equilibrium_objective_per_hour'
COLUMNS = ['network', 'method', 'iteration', 'record_type', T, 'time_budget_s',
           'within_budget', 'design_available', 'equilibrium_valid', Y,
           'first_convergence']


def setup_fonts():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ('Times New Roman', 'Tinos', 'DejaVu Serif')
                   if f in installed), 'DejaVu Serif')
    plt.rcParams.update({
        'font.family': family, 'font.size': 9, 'axes.labelsize': 10,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 9,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': False,
        'savefig.facecolor': 'white', 'mathtext.fontset': 'custom',
        'mathtext.rm': family, 'mathtext.it': family + ':italic',
        'mathtext.bf': family + ':bold',
    })
    print('Font:', family)


def flag(s):
    return s.astype(str).str.strip().str.lower().isin(('true', '1', '1.0'))


def load(path, network):
    d = pd.read_csv(path, usecols=COLUMNS)
    if set(d['network']) != {network}:
        raise ValueError(f'{path}: unexpected network')
    budgets = d['time_budget_s'].unique()
    if len(budgets) != 1 or not np.isfinite(budgets[0]) or budgets[0] <= 0:
        raise ValueError(f'{path}: inconsistent time budgets')
    budget = float(budgets[0])
    eligible = flag(d['within_budget']) & flag(d['design_available'])
    valid = eligible & flag(d['equilibrium_valid']) & np.isfinite(d[Y]) & np.isfinite(d[T])
    if (eligible & ~valid).any():
        print(f'Warning: {path}: {(eligible & ~valid).sum()} eligible rows lack valid evaluations.')
    d = d.loc[valid].copy()
    d['first_convergence'] = flag(d['first_convergence'])
    if set(d['method']) != set(METHODS):
        raise ValueError(f'{path}: missing or unexpected methods')
    if (d[T] < 0).any() or (d[T] > budget + 1e-8).any():
        raise ValueError(f'{path}: inconsistent eligible times')
    return {m: d[d['method'] == m].sort_values([T, 'iteration']) for m in METHODS}, budget


def checked_limits(limits, default, name):
    lo, hi = default if limits is None else limits
    lo, hi = float(lo), float(hi)
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        raise ValueError(f'{name}: limits must be finite and increasing')
    return lo, hi


def automatic_y_limits(groups, lo, hi):
    # Include the clipped endpoints of the actual line segments for display
    # limits only. No interpolated points are saved or added to the curves.
    values = []
    for d in groups.values():
        t, y = d[T].to_numpy(), d[Y].to_numpy()
        values.extend(y[(t >= lo) & (t <= hi)])
        for b in (lo, hi):
            if t[0] <= b <= t[-1]:
                values.append(np.interp(b, t, y))
    if not values:
        raise ValueError('No evaluated data within selected plotting window')
    low, high = min(values), max(values)
    pad = max((high - low) * .055, 1.)
    return low - pad, high + pad


def plot_one(groups, budget, network, panel, output_dir, show):
    lo, hi = checked_limits(X_LIMITS[network][panel], (0., budget), 'X_LIMITS')
    if lo < 0 or hi > budget + 1e-8:
        raise ValueError(f'{network}/{panel}: x limits must lie in [0, {budget:g}]')
    zoom_start = FULL_Y_ZOOM_START.get(network) if panel == 'full' else None
    y_start = max(lo, float(zoom_start)) if zoom_start is not None else lo
    if y_start >= hi:
        y_start = lo
    yl = Y_LIMITS[network][panel]
    ylim = automatic_y_limits(groups, y_start, hi) if yl is None else checked_limits(yl, None, 'Y_LIMITS')

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='0.88', linewidth=.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    formatter = ScalarFormatter(useMathText=True, useOffset=False)
    formatter.set_powerlimits((-3, 4))
    ax.yaxis.set_major_formatter(formatter)
    ax.tick_params(direction='out', length=3, width=.7, pad=2)

    handles = []
    visible_convergence = False
    for method in METHODS:
        d = groups[method]
        t, y = d[T].to_numpy(), d[Y].to_numpy()
        color = COLORS[method]
        handles.append(Line2D([0], [0], color=color, lw=LINE_WIDTH, label=method))
        k = np.flatnonzero(d['first_convergence'].to_numpy()) if method == 'Proposed' else np.array([], dtype=int)
        if len(k) > 1:
            raise ValueError('Multiple first-convergence records')
        if len(k) and FADE_AFTER_CONVERGENCE:
            i = k[0]
            ax.plot(t[:i+1], y[:i+1], color=color, lw=LINE_WIDTH)
            ax.plot(t[i:], y[i:], color=color, lw=LINE_WIDTH, alpha=.30)
        else:
            ax.plot(t, y, color=color, lw=LINE_WIDTH)
        if SHOW_CONVERGENCE and len(k) and lo <= t[k[0]] <= hi and ylim[0] <= y[k[0]] <= ylim[1]:
            i = k[0]
            visible_convergence = True
            ax.axvline(t[i], color=color, ls='--', lw=.85, alpha=.65, zorder=2)
            ax.plot(t[i], y[i], marker='o', mfc='white', mec=color, mew=1.1,
                    ms=4.8, ls='none', zorder=5)
    if visible_convergence:
        handles.append(Line2D([0], [0], color='.35', marker='o', mfc='white',
                              ls='--', lw=.85, ms=4.5, label='Converged'))
    ax.set_xlim(lo, hi)
    ax.set_ylim(*ylim)
    ax.set_xlabel('Computing time (s)')
    ax.set_ylabel('Equilibrium-based objective ($/h)')
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False,
               columnspacing=.8, handlelength=1.6, handletextpad=.4,
               bbox_to_anchor=(.52, .99))
    fig.subplots_adjust(left=.15, right=.97, bottom=.15, top=.85)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f'Figure_algorithm_comparison_{network}_{panel}'
    if SAVE_PDF:
        fig.savefig(stem.with_suffix('.pdf'))
    if SAVE_PNG:
        fig.savefig(stem.with_suffix('.png'), dpi=DPI)
    print(f'Saved {stem.name}; x={lo:g}–{hi:g} s; y={ylim[0]:g}–{ylim[1]:g} $/h')
    if not show:
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=DATA_DIR)
    p.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    p.add_argument('--network', choices=('all', *X_LIMITS), default=NETWORK)
    p.add_argument('--siouxfalls-csv', type=Path, default=None)
    p.add_argument('--singapore-csv', type=Path, default=None)
    p.add_argument('--show', action=argparse.BooleanOptionalAction, default=SHOW_FIGURES)
    a = p.parse_args()
    setup_fonts()
    for network in (X_LIMITS if a.network == 'all' else (a.network,)):
        override = a.siouxfalls_csv if network == 'SiouxFalls' else a.singapore_csv
        path = override or a.data_dir / f'optimization_{network}.csv'
        groups, budget = load(path, network)
        for panel in ('early', 'full'):
            plot_one(groups, budget, network, panel, a.output_dir, a.show)
    if a.show:
        plt.show()
        plt.close('all')


if __name__ == '__main__':
    main()
