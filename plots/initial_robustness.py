"""Plot initial-design robustness from saved optimization trajectories.

One figure per network compares initial headways over a common computing
budget. Only saved CSV and JSON results are read; no solver is invoked.

Run from the repository root with python -m plots.initial_robustness.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Support direct script execution as well as package imports.
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from tndp.experiment_io import num, truth, read_csv, case_dir

DATA_DIR = ROOT / 'runs' / 'initial_robustness'
NETWORK = 'all'
INITIAL_HEADWAYS_MIN = (3., 5., 9.)

DPI = 350
FIG_SIZE = (4.2, 2.55)                  # inches; one plot per network
SHOW_FIGURES = True
Y_LIMITS = {'SiouxFalls': None, 'Singapore': None, 'toy': None}
COLORS = ['#32658A', '#BA7250', '#438674', '#81729F', '#B39A48', '#68747E']
LINE_WIDTH = 1.35


def plot_network(network, headways, out, *, figure_dir=None, show=None):
    """One axis per network; one curve per initial headway."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    installed={f.name for f in font_manager.fontManager.ttflist}
    family=next((f for f in ('Times New Roman','Tinos','DejaVu Serif') if f in installed),'DejaVu Serif')
    plt.rcParams.update({'font.family':family,'font.size':9,'axes.labelsize':10,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':9,'axes.titlesize':10,
        'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':False,'savefig.facecolor':'white',
        'mathtext.fontset':'custom','mathtext.rm':family,'mathtext.it':family+':italic','mathtext.bf':family+':bold'})
    runs=[]
    for h in headways:
        folder=case_dir(out,network,h)
        if not (folder/'optimization.csv').is_file():
            print(f'  Missing trajectory: {folder}; skipping curve.',flush=True); continue
        meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        rows=[r for r in read_csv(folder/'optimization.csv') if r.get('method')=='Proposed'
              and truth(r['within_budget']) and truth(r['internal_valid'])
              and math.isfinite(num(r['objective_per_hour']))]
        if rows: runs.append((h,meta,rows))
    if not runs: raise FileNotFoundError(f'No saved Proposed trajectories for {network} in {out}')
    budgets={float(m['budget_s']) for _,m,_ in runs}
    if len(budgets)!=1: raise ValueError(f'{network}: saved budgets differ; rerun with a common budget.')
    budget=budgets.pop()
    fig,ax=plt.subplots(figsize=FIG_SIZE)
    ax.spines[['top','right']].set_visible(False); ax.set_axisbelow(True)
    ax.grid(axis='y',color='0.88',linewidth=.5); ax.set_xlim(0,budget)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5)); ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    formatter=ScalarFormatter(useMathText=True); formatter.set_powerlimits((-3,4)); ax.yaxis.set_major_formatter(formatter)
    ax.tick_params(direction='out',length=3,width=.7,pad=2)
    handles=[]; other_stop=False; any_convergence=False
    for h,meta,rr in runs:
        t=np.array([num(r['cumulative_time_s']) for r in rr]); y=np.array([num(r['objective_per_hour']) for r in rr])
        c=COLORS[list(headways).index(h)%len(COLORS)]
        handles.append(Line2D([0],[0],color=c,lw=LINE_WIDTH,label=rf'$h^0={h:g}$ min'))
        k=next((i for i,r in enumerate(rr) if truth(r['first_convergence'])),None)
        reason=meta['runs']['Proposed'].get('stop_reason','unknown')
        if k is not None:
            any_convergence=True
            ax.plot(t[:k+1],y[:k+1],color=c,lw=LINE_WIDTH)
            # Draw actual post-convergence iterates, not a constant substitute.
            ax.plot(t[k:],y[k:],color=c,lw=LINE_WIDTH,alpha=.30)
            ax.axvline(t[k],color=c,ls='--',lw=.85,alpha=.65,zorder=2)
            ax.plot(t[k],y[k],marker='o',mfc='white',mec=c,mew=1.1,ms=4.8,ls='none',zorder=5)
        else:
            ax.plot(t,y,color=c,lw=LINE_WIDTH,marker='.' if len(t)==1 else None)
        if reason=='time_limit' and t[-1]<budget:
            # Hold the last available evaluated design only over the short
            # remainder before the next (out-of-budget) iteration finishes.
            ax.plot([t[-1],budget],[y[-1],y[-1]],color=c,lw=LINE_WIDTH,
                    alpha=.30 if k is not None else 1.)
        elif reason=='converged':
            print(f'  {network} h={h:g}: trajectory ends at convergence; no post-convergence data available.',flush=True)
        else:
            other_stop=True
            ax.plot(t[-1],y[-1],marker='x',color=c,ms=4.5,ls='none',zorder=5)
    if any_convergence: handles.append(Line2D([0],[0],color='.35',marker='o',mfc='white',ls='--',lw=.85,ms=4.5,label='Converged'))
    if other_stop: handles.append(Line2D([0],[0],color='.35',marker='x',ls='none',ms=4.5,label='Other stop'))
    ax.set_xlabel('Computing time (s)'); ax.set_ylabel('Approximate objective ($/h)')
    if Y_LIMITS.get(network) is not None: ax.set_ylim(*Y_LIMITS[network])
    fig.legend(handles=handles,loc='upper center',ncol=len(handles),frameon=False,
        columnspacing=.8,handlelength=1.6,handletextpad=.4,bbox_to_anchor=(.52,.99))
    fig.subplots_adjust(left=.15,right=.97,bottom=.15,top=.85)
    figure_dir = Path(out) / 'figures' if figure_dir is None else Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    stem = figure_dir / f'Figure_initial_robustness_{network}'
    fig.savefig(stem.with_suffix('.pdf')); fig.savefig(stem.with_suffix('.png'),dpi=DPI)
    if show is None:
        show = SHOW_FIGURES
    if show:
        plt.show()
    plt.close(fig)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Figure directory (default: figures/ under the data directory).')
    parser.add_argument('--network', choices=('all', 'SiouxFalls', 'Singapore', 'toy'),
                        default=NETWORK)
    parser.add_argument('--headways', type=float, nargs='+', default=INITIAL_HEADWAYS_MIN,
                        help='Initial headways in minutes.')
    parser.add_argument('--no-show', action='store_true', help='Save figures without displaying them.')
    args = parser.parse_args()
    headways = tuple(args.headways)
    if len(set(headways)) != len(headways) or any(not math.isfinite(h) or h <= 0 for h in headways):
        parser.error('Headways must be unique, positive and finite.')
    networks = ('SiouxFalls', 'Singapore') if args.network == 'all' else (args.network,)
    figure_dir = args.output_dir or args.data_dir / 'figures'
    for network in networks:
        plot_network(network, headways, args.data_dir, figure_dir=figure_dir,
                     show=SHOW_FIGURES and not args.no_show)
    print(f'Figures saved to {figure_dir.resolve()}')


if __name__ == '__main__':
    main()
