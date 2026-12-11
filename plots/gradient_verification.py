"""Plot componentwise AD and FD gradients at three representative stages.

The panels compare all line-frequency derivatives for SiouxFalls and
Singapore. Insets magnify the remaining components when one component
dominates the scale of the Singapore panel.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

# =============================================================
# Figure settings
# =============================================================
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'runs' / 'gradient_verification'
SIOUXFALLS_CSV = DATA_DIR / 'gradient_components_SiouxFalls.csv'
SINGAPORE_CSV = DATA_DIR / 'gradient_components_Singapore.csv'
OUTPUT_DIR = DATA_DIR / 'figures'
OUTPUT_NAME = 'Figure_gradient_comparison'
AD_DEPTH = 1
SHOW_ZOOM = True          # Local zoom for panels with a dominant component
ZOOM_RATIO = 5.0          # Largest magnitude / second largest magnitude
FIGSIZE = (10.5, 7.2)
FONT_SIZE = 11
MARKER_SIZE = 23
POINT_COLOR = '#32658A'
POINT_ALPHA = 0.80
SHOW_FIGURE = True
SAVE_PNG = True

STAGES = ('initial', 'intermediate', 'final')
STAGE_TITLES = ('Initial stage', 'Intermediate stage', 'Final stage')


def configure_style():
    for font in ('Times New Roman', 'Tinos', 'Liberation Serif', 'DejaVu Serif'):
        try:
            font_manager.findfont(font, fallback_to_default=False)
            break
        except ValueError:
            continue
    mpl.rcParams.update({
        'font.family': font,
        'font.size': FONT_SIZE,
        'mathtext.fontset': 'stix',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.linewidth': 0.8,
        'axes.labelsize': FONT_SIZE,
        'axes.titlesize': FONT_SIZE + 1,
        'xtick.labelsize': FONT_SIZE - 1,
        'ytick.labelsize': FONT_SIZE - 1,
        'axes.unicode_minus': True,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
    })


def load_components(path, n_lines):
    df = pd.read_csv(path)
    ad_col = f'g_AD_{AD_DEPTH}'
    required = {'stage', 'line_id', 'valid', 'g_FD', ad_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    df['stage'] = df['stage'].astype(str).str.strip().str.lower()
    valid = df['valid'].astype(str).str.strip().str.lower().isin(['true', '1', '1.0'])
    if not valid.all():
        raise ValueError(f'{path}: invalid FD components; do not plot an incomplete reference vector.')
    if set(df['stage']) != set(STAGES):
        raise ValueError(f'{path}: expected stages {STAGES}')
    for stage in STAGES:
        block = df[df['stage'] == stage]
        if len(block) != n_lines or block['line_id'].nunique() != n_lines:
            raise ValueError(f'{path}: {stage} does not contain {n_lines} unique lines')
    df[['g_FD', ad_col]] = df[['g_FD', ad_col]].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(df[['g_FD', ad_col]].to_numpy()).all():
        raise ValueError(f'{path}: nonfinite gradient values')
    return df


def common_limits(x, y):
    # Always use the same x/y limits and include every supplied point.
    lo = float(min(x.min(), y.min()))
    hi = float(max(x.max(), y.max()))
    span = hi - lo
    if span == 0:
        span = max(abs(lo), 1.0)
    pad = 0.065 * span
    return lo - pad, hi + pad


def draw_scatter(ax, x, y, *, small=False):
    lo, hi = common_limits(x, y)
    ax.plot([lo, hi], [lo, hi], '--', color='0.48', linewidth=1.0,
            dashes=(4, 3), zorder=1)
    ax.scatter(x, y, s=MARKER_SIZE * (0.55 if small else 1.0),
               color=POINT_COLOR, alpha=POINT_ALPHA, edgecolors='none', zorder=3)
    ax.set(xlim=(lo, hi), ylim=(lo, hi))
    ax.set_aspect('equal', adjustable='box')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3 if small else 4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3 if small else 4))
    ax.grid(True, color='0.87', linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(direction='out', length=2.5 if small else 3.0,
                   width=0.65, pad=2 if small else 3,
                   labelsize=FONT_SIZE - (4 if small else 1))
    for spine in ax.spines.values():
        spine.set_color('0.35')
        spine.set_linewidth(0.65 if small else 0.8)


def add_zoom(ax, x, y):
    # Identify the dominant component by magnitude, independently of AD–FD agreement.
    magnitude = np.maximum(np.abs(x), np.abs(y))
    order = np.argsort(magnitude)
    if len(order) < 3:
        return
    if magnitude[order[-1]] <= ZOOM_RATIO * max(magnitude[order[-2]], 1e-15):
        return
    keep = np.ones(len(x), dtype=bool)
    keep[order[-1]] = False
    # The main panel retains all components; the inset excludes the dominant one.
    inset = ax.inset_axes([0.12, 0.53, 0.42, 0.42], zorder=5)
    draw_scatter(inset, x[keep], y[keep], small=True)
    inset.set_title(f'Zoom ({keep.sum()} lines)', fontsize=FONT_SIZE - 3, pad=2)


def plot_comparison(sf_csv, sg_csv, output_dir, *, show=True, save_pdf=True):
    configure_style()
    datasets = [
        ('SiouxFalls', load_components(sf_csv, 13)),
        ('Singapore CBD', load_components(sg_csv, 67)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=FIGSIZE)
    fig.subplots_adjust(left=0.135, right=0.98, bottom=0.09, top=0.94,
                        wspace=0.42, hspace=0.43)
    for r, (network, df) in enumerate(datasets):
        for c, stage in enumerate(STAGES):
            ax = axes[r, c]
            block = df[df['stage'] == stage].sort_values('line_id')
            x = block['g_FD'].to_numpy(dtype=float)
            y = block[f'g_AD_{AD_DEPTH}'].to_numpy(dtype=float)
            draw_scatter(ax, x, y)
            ax.set_xlabel('FD gradient')
            ax.set_ylabel('AD gradient')
            if r == 0:
                ax.set_title(STAGE_TITLES[c], pad=9)
            if SHOW_ZOOM and r == 1:
                add_zoom(ax, x, y)
        # Network label, centred vertically relative to its own row.
        pos = axes[r, 0].get_position()
        fig.text(0.025, (pos.y0 + pos.y1) / 2, network, rotation=90,
                 ha='center', va='center', fontsize=FONT_SIZE + 1,
                 fontweight='bold')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_pdf:
        fig.savefig(output_dir / f'{OUTPUT_NAME}.pdf', bbox_inches='tight', pad_inches=0.08)
    if SAVE_PNG:
        fig.savefig(output_dir / f'{OUTPUT_NAME}.png', dpi=300,
                    bbox_inches='tight', pad_inches=0.08)
    if show:
        plt.show()
    plt.close(fig)
    print(f'Figure saved to {output_dir.resolve()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--siouxfalls', type=Path, default=SIOUXFALLS_CSV)
    parser.add_argument('--singapore', type=Path, default=SINGAPORE_CSV)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--no-zoom', action='store_true')
    args = parser.parse_args()
    global SHOW_ZOOM
    if args.no_zoom:
        SHOW_ZOOM = False
    plot_comparison(args.siouxfalls, args.singapore, args.output_dir,
                    show=SHOW_FIGURE and not args.no_show)


if __name__ == '__main__':
    main()
