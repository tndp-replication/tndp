"""Plot upper- and lower-level Wardrop trajectories from saved assignment results.

The default input is the toy-network fixed-depth experiment (5 min headway).
The plotting functions also accept in-memory traces from nested_ILD.py.
No assignment solver is invoked when plotting from a CSV file.
"""
import argparse
import csv
from pathlib import Path
from typing import Sequence
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'runs' / 'nested_ILD'
CSV_FILE = DATA_DIR / 'nested_ILD_toy_h5.csv'
OUTPUT_DIR = DATA_DIR / 'figures'
SHOW_FIGURES = True

SAVE_PDF = True
SAVE_PNG = True
DPI = 350
FIG_SIZE = (4.3, 2.45)
TITLE_SIZE = 10
AXIS_LABEL_SIZE = 10.5
TICK_SIZE = 9.5
LEGEND_SIZE = 8.8
LINE_WIDTH = 1.35
MARKER_SIZE = 3.2
MARK_EVERY = 2
COLORS = ['#32658A', '#BA7250', '#438674', '#81729F', '#B39A48']
MARKERS = ['o', 's', '^', 'D', 'v']
AREA_ALPHA = 0.20
BOUNDARY_COLOR = '#808080'
BOUNDARY_LINEWIDTH = 0.65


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
        'font.size': 10,
        'axes.labelsize': AXIS_LABEL_SIZE,
        'xtick.labelsize': TICK_SIZE,
        'ytick.labelsize': TICK_SIZE,
        'legend.fontsize': LEGEND_SIZE,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.unicode_minus': False,
        'savefig.facecolor': 'white',
        'mathtext.fontset': 'custom',
        'mathtext.rm': family,
        'mathtext.it': family + ':italic',
        'mathtext.bf': family + ':bold',
    })


def polish_axes(ax):
    ax.grid(axis='y', color='#D8DEE3', alpha=0.78, linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', which='major', direction='out',
                   length=3.3, width=0.75, color='#4A5660', pad=3)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color('#44515D')


def polish_twin_axes(ax):
    ax.tick_params(axis='y', which='major', direction='out',
                   length=3.3, width=0.75, color='#4A5660', pad=3)
    ax.spines['top'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['right'].set_linewidth(0.8)
    ax.spines['right'].set_color('#44515D')


def plot_upper_wardrop(env, trace, target_od: int, target_paths: Sequence[int], out_dir: Path, headway_tag, *, save_pdf=SAVE_PDF, save_png=SAVE_PNG, dpi=DPI):
    p = trace['p'][:, target_paths]
    c = trace['c'][:, target_paths]
    return _plot_upper(env.network, p, c, target_paths, out_dir, headway_tag,
                       save_pdf=save_pdf, save_png=save_png, dpi=dpi)


def _plot_upper(network, p, c, target_paths, out_dir, headway_tag, *, save_pdf, save_png, dpi):
    grid = np.arange(p.shape[0])

    fig, ax_cost = plt.subplots(figsize=FIG_SIZE, facecolor='white')
    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.165, top=0.86)
    ax_prop = ax_cost.twinx()

    ax_prop.set_zorder(1)
    ax_cost.set_zorder(2)
    ax_cost.patch.set_alpha(0.0)
    ax_prop.patch.set_alpha(0.0)

    handles = []
    cumulative = np.zeros_like(grid, dtype=float)
    for j, r in enumerate(target_paths):
        upper = cumulative + p[:, j]
        patch = ax_prop.fill_between(
            grid, cumulative, upper,
            color=COLORS[j % len(COLORS)], alpha=AREA_ALPHA, linewidth=0.0,
            label=rf'$p_{{{r+1}}}$', zorder=1,
        )
        handles.append(patch)
        cumulative = upper
        if j < len(target_paths) - 1:
            ax_prop.plot(grid, cumulative, color=BOUNDARY_COLOR, lw=BOUNDARY_LINEWIDTH,
                         alpha=0.75, zorder=2)

    if np.any(cumulative < 1.0 - 1e-5):
        handles.append(ax_prop.fill_between(grid, cumulative, 1.0, color='0.65',
                        alpha=AREA_ALPHA, linewidth=0, label='Other choices'))

    for j, r in enumerate(target_paths):
        line, = ax_cost.plot(
            grid, c[:, j],
            color=COLORS[j % len(COLORS)], lw=LINE_WIDTH, ls='-',
            marker=MARKERS[j % len(MARKERS)], ms=MARKER_SIZE, markevery=MARK_EVERY,
            markerfacecolor='white', markeredgewidth=0.8,
            label=rf'$c_{{{r+1}}}$', zorder=4,
        )
        handles.append(line)

    ax_cost.set_xlabel(r'Upper iteration $t$')
    ax_cost.set_ylabel('Path cost (s)')
    ax_prop.set_ylabel('Path proportion')
    ax_cost.set_xlim(0, grid[-1])
    ax_prop.set_ylim(0.0, 1.0)

    polish_axes(ax_cost)
    polish_twin_axes(ax_prop)

    fig.legend(handles=handles, loc='upper center', ncol=min(len(handles), 6),
               frameon=False, bbox_to_anchor=(0.51, 0.995),
               columnspacing=1.0, handlelength=1.7, handletextpad=0.35)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f'Figure_nested_ILD_{network}_{headway_tag}_paths'
    if save_pdf:
        fig.savefig(stem.with_suffix('.pdf'))
    if save_png:
        fig.savefig(stem.with_suffix('.png'), dpi=dpi)
    return fig


def plot_lower_wardrop(env, lower_trace, out_dir: Path, headway_tag, *, save_pdf=SAVE_PDF, save_png=SAVE_PNG, dpi=DPI):
    strategy_ids = lower_trace['strategy_ids']
    pi = lower_trace['pi'][:, strategy_ids]
    psi = lower_trace['psi'][:, strategy_ids]
    return _plot_lower(env.network, pi, psi, strategy_ids, out_dir, headway_tag,
                       save_pdf=save_pdf, save_png=save_png, dpi=dpi)


def _plot_lower(network, pi, psi, strategy_ids, out_dir, headway_tag, *, save_pdf, save_png, dpi):
    grid = np.arange(pi.shape[0])

    fig, ax_cost = plt.subplots(figsize=FIG_SIZE, facecolor='white')
    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.165, top=0.86)
    ax_prop = ax_cost.twinx()

    ax_prop.set_zorder(1)
    ax_cost.set_zorder(2)
    ax_cost.patch.set_alpha(0.0)
    ax_prop.patch.set_alpha(0.0)

    handles = []
    cumulative = np.zeros_like(grid, dtype=float)
    for j, k in enumerate(strategy_ids):
        upper = cumulative + pi[:, j]
        patch = ax_prop.fill_between(
            grid, cumulative, upper,
            color=COLORS[j % len(COLORS)], alpha=AREA_ALPHA, linewidth=0.0,
            label=rf'$\pi_{{{k+1}}}$', zorder=1,
        )
        handles.append(patch)
        cumulative = upper
        if j < len(strategy_ids) - 1:
            ax_prop.plot(grid, cumulative, color=BOUNDARY_COLOR, lw=BOUNDARY_LINEWIDTH,
                         alpha=0.75, zorder=2)

    if np.any(cumulative < 1.0 - 1e-5):
        handles.append(ax_prop.fill_between(grid, cumulative, 1.0, color='0.65',
                        alpha=AREA_ALPHA, linewidth=0, label='Other choices'))

    for j, k in enumerate(strategy_ids):
        line, = ax_cost.plot(
            grid, psi[:, j],
            color=COLORS[j % len(COLORS)], lw=LINE_WIDTH, ls='-',
            marker=MARKERS[j % len(MARKERS)], ms=MARKER_SIZE, markevery=MARK_EVERY,
            markerfacecolor='white', markeredgewidth=0.8,
            label=rf'$\psi_{{{k+1}}}$', zorder=4,
        )
        handles.append(line)

    ax_cost.set_xlabel(r'Lower iteration $\tau$')
    ax_cost.set_ylabel('Strategy cost (s)')
    ax_prop.set_ylabel('Strategy proportion')
    ax_cost.set_xlim(0, grid[-1])
    ax_prop.set_ylim(0.0, 1.0)

    polish_axes(ax_cost)
    polish_twin_axes(ax_prop)

    fig.legend(handles=handles, loc='upper center', ncol=min(len(handles), 6),
               frameon=False, bbox_to_anchor=(0.51, 0.995),
               columnspacing=1.0, handlelength=1.7, handletextpad=0.35)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f'Figure_nested_ILD_{network}_{headway_tag}_strategies'
    if save_pdf:
        fig.savefig(stem.with_suffix('.pdf'))
    if save_png:
        fig.savefig(stem.with_suffix('.png'), dpi=dpi)
    return fig



def load_traces(path, path_ids=None, strategy_ids=None):
    """Read the plotted choices and validate their complete iteration grids."""
    required = {'network', 'mode', 'level', 't', 'tau', 'T_U', 'T_L',
                'path_id', 'strategy_id', 'od_id', 'section_id',
                'plotted', 'proportion', 'cost_s'}
    with path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        rows = list(reader)
    if not rows or {r['mode'] for r in rows} != {'fixed'}:
        raise ValueError(f'{path}: a fixed-depth trajectory is required; '
                         'tolerance-mode results contain only terminal choices.')
    networks = {r['network'] for r in rows}
    if len(networks) != 1:
        raise ValueError(f'{path}: expected one network')
    network = networks.pop()
    prefix = f'nested_ILD_{network}_'
    if not path.stem.startswith(prefix) or not path.stem[len(prefix):]:
        raise ValueError(f'{path}: expected filename {prefix}<headway_tag>.csv')
    tag = path.stem[len(prefix):]

    def extract(level, id_key, group_key, iteration_key, depth_key, requested):
        block = [r for r in rows if r['level'] == level]
        depths = {int(r[depth_key]) for r in block}
        if len(depths) != 1 or min(depths) < 1:
            raise ValueError(f'{path}: invalid {level} iteration depth')
        depth = depths.pop()
        selected = {int(r[id_key]) for r in block
                    if r['plotted'].strip().lower() in ('1', '1.0', 'true')}
        ids = tuple(sorted(selected) if requested is None else requested)
        if not ids or min(ids) < 1 or len(set(ids)) != len(ids):
            raise ValueError(f'{path}: invalid or missing {level} choice IDs')
        chosen = [r for r in block if int(r[id_key]) in ids]
        if len({r[group_key] for r in chosen}) != 1:
            raise ValueError(f'{path}: {level} choices must share one {group_key}')
        values = {}
        for r in chosen:
            key = (int(r[iteration_key]), int(r[id_key]))
            if key in values:
                raise ValueError(f'{path}: duplicate {level} record {key}')
            values[key] = (float(r['proportion']), float(r['cost_s']))
        expected = {(t, k) for t in range(depth + 1) for k in ids}
        if set(values) != expected:
            raise ValueError(f'{path}: incomplete {level} trajectory for IDs {ids}')
        arr = np.array([[values[t, k] for k in ids] for t in range(depth + 1)])
        if not np.isfinite(arr).all():
            raise ValueError(f'{path}: nonfinite {level} trajectory')
        # Exported choice IDs are one-based; the plotting functions use zero-based IDs.
        return tuple(k - 1 for k in ids), arr[:, :, 0], arr[:, :, 1]

    upper = extract('upper', 'path_id', 'od_id', 't', 'T_U', path_ids)
    lower = extract('lower', 'strategy_id', 'section_id', 'tau', 'T_L', strategy_ids)
    return network, tag, upper, lower


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=CSV_FILE,
                        help='saved fixed-depth nested ILD trajectory')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--path-ids', type=int, nargs='+',
                        help='one-based path IDs in the desired plotting order')
    parser.add_argument('--strategy-ids', type=int, nargs='+',
                        help='one-based strategy IDs in the desired plotting order')
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()

    network, tag, upper, lower = load_traces(args.csv, args.path_ids, args.strategy_ids)
    setup_fonts()
    paths, p, c = upper
    strategies, pi, psi = lower
    options = dict(save_pdf=SAVE_PDF, save_png=SAVE_PNG, dpi=DPI)
    figures = [
        _plot_upper(network, p, c, paths, args.output_dir, tag, **options),
        _plot_lower(network, pi, psi, strategies, args.output_dir, tag, **options),
    ]
    print(f'Figures saved to {args.output_dir.resolve()}')
    if SHOW_FIGURES and not args.no_show:
        plt.show()
    for fig in figures:
        plt.close(fig)


if __name__ == '__main__':
    main()
