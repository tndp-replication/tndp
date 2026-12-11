"""Initial-design robustness of the proposed frequency optimization only.
Run from the project root; shared algorithms live in tndp/.
Set RUN_OPTIMIZATION and RUN_PLOT independently below.
    python initial_robustness.py
    python initial_robustness.py --network Singapore --headways 3 5 9
    python initial_robustness.py --plot-only
    python initial_robustness.py --no-plot
    python initial_robustness.py --evaluate-only --no-plot
Curves show internal objectives; iterations continue after first convergence
until the computational budget is exhausted. Only final in-budget designs are
evaluated by the independent high-accuracy convex solver. No benchmark optimizer runs.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from tndp.experiment_io import num, truth, read_csv, write_csv, case_dir

ROOT = Path(__file__).resolve().parent
# Experiment settings
NETWORK = 'all'                         # SiouxFalls / Singapore / toy / all
INITIAL_HEADWAYS_MIN = (3., 5., 9.)          # uniform f0 = 1/(60*h) veh/s
TIME_BUDGET = {'SiouxFalls': 10., 'Singapore': 100., 'toy': 10.}
OUTPUT_DIR = ROOT / 'runs' / 'initial_robustness'
USE_MAIN_STATE = True                   # inherit baseline demand seed and AD parameters
MAIN_STATE_DIR = None                   # None: shared main-run output directory
DATA_DIR = None                         # None: existing environment data directory
RUN_OPTIMIZATION = False                # False: reuse existing CSV files
RUN_PLOT = True                         # False: CSV/LaTeX only
# Final evaluation uses the shared ex-post policy, NOT ID optimization settings.
PRINT_EVERY = 20
def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=_scalar), encoding='utf-8')
    tmp.replace(path)


def _scalar(x):
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, Path): return str(x)
    return x


def freq_cols(env, f):
    from tndp.design import freq_cols as columns
    return columns(env, f)


def row_freq(env, r):
    return np.array([float(r[f'f_{int(l)}_veh_s']) if f'f_{int(l)}_veh_s' in r
                     else float(r[f'f_{int(l)}_veh_h'])/3600.
                     for l in env.line_ids], dtype=float)


def setup_case(network, h):
    import torch
    from tndp import main_defaults
    from tndp.environment_io import load_environment_module, build_environment
    from tndp.state_io import load_states
    from tndp.design import environment_fingerprint
    module = load_environment_module()
    sp = Path(MAIN_STATE_DIR or main_defaults.OUTPUT_DIR)/f'states_{network}.npz'
    state = load_states(sp) if USE_MAIN_STATE and sp.is_file() else None
    seed = int(state['metadata']['seed']) if state is not None else main_defaults.SEED
    dd = DATA_DIR if DATA_DIR is not None else main_defaults.DATA_DIR
    if dd is None:
        configured = Path(getattr(module, 'DATA_DIR', ROOT/'data'))
        dd = configured if (configured/f'lines_{network}.txt').is_file() else ROOT
    device, dtype = main_defaults.DEVICE, main_defaults.DTYPE
    if state is not None:
        saved = state['metadata']
        if dtype is None: dtype = saved['dtype'].replace('torch.', '')
        # Respect the configured runtime device (e.g. auto); never
        # require a saved GPU index that is unavailable on the current machine.
    env = build_environment(module, network, seed, dd, device, dtype)
    if state is not None:
        if (state['metadata']['network'] != network
                or state['metadata']['fingerprint'] != environment_fingerprint(env)
                or not np.array_equal(state['line_ids'], env.line_ids)):
            raise ValueError('Saved main state does not match the current environment.')
        params = main_defaults.resolve_parameters(env, **state['metadata']['parameters'])
    else:
        params = main_defaults.resolve_parameters(env, eta_U=main_defaults.ETA_U_OVERRIDE, eta_L=main_defaults.ETA_L_OVERRIDE,
             T_U=main_defaults.T_U_OVERRIDE, T_L=main_defaults.T_L_OVERRIDE, mu=main_defaults.MU_OVERRIDE,
             epsilon1=main_defaults.EPSILON1_OVERRIDE, epsilon2=main_defaults.EPSILON2_OVERRIDE,
             max_design_iterations=main_defaults.MAX_DESIGN_ITERATIONS_OVERRIDE,
             gradient_clip_norm=main_defaults.GRADIENT_CLIP_NORM_OVERRIDE,
             checkpoint_lower=main_defaults.CHECKPOINT_LOWER)
    # Match native Algorithm 5 initialization, including its floating dtype.
    dtype = dtype or env.float_dtype
    from tndp.design import canonical_f
    f0 = canonical_f(env, np.full(env.n_line, 1./(60.*h)))
    f0 = canonical_f(env, torch.as_tensor(f0, dtype=getattr(torch, dtype)).numpy())
    meta = dict(network=network, initial_headway_min=h, seed=int(env.seed),
                data_dir=str(Path(dd).resolve()), fingerprint=environment_fingerprint(env),
                initial_f_veh_s=f0.tolist(), line_ids=np.asarray(env.line_ids).tolist(),
                baseline_state=str(sp) if state is not None else '',
                proposed_parameters=asdict(params),
                device=str(device or env.device), dtype=dtype)
    return env, params, f0, device, dtype, meta


def proposed(env, params, f0, budget, folder, device, dtype):
    """Run the shared Algorithm 5 budget driver and preserve native CSV checkpoints."""
    from tndp.optimization import run_cumulative_frequency_optimization
    return run_cumulative_frequency_optimization(
        env, params, f0, budget, device=device, dtype=dtype,
        print_every=PRINT_EVERY,
        checkpoint=lambda history: write_csv(folder/'native_proposed.csv', history))


def standardize(env, history, method, h, budget):
    rows=[]; first=False
    for r in history:
        t=num(r.get('cumulative_time_s')); j=num(r.get('objective_per_hour'))
        inside=math.isfinite(t) and 0<=t<=budget and truth(r.get('within_budget',True))
        valid=math.isfinite(j)
        f=row_freq(env,r)
        valid &= bool(np.isfinite(f).all())
        conv=inside and valid and truth(r.get('converged',False))
        row=dict(r, network=env.network, seed=int(env.seed), method=method,
                 initial_headway_min=h, time_budget_s=budget, within_budget=inside,
                 internal_valid=valid, converged=conv, first_convergence=conv and not first)
        row.update(freq_cols(env,f))
        first |= conv; rows.append(row)
    return rows


def final_summary(env, rows, method, h, budget, native, f0):
    valid=[r for r in rows if r['within_budget'] and r['internal_valid']]
    conv=next((r for r in valid if r['first_convergence']), None)
    last=valid[-1] if valid else None
    f=row_freq(env,last) if last is not None else f0.copy()
    s=dict(network=env.network, seed=int(env.seed), initial_headway_min=h,
           initial_frequency_veh_h=3600./(60.*h), method=method, time_budget_s=budget,
           stop_reason=native.get('stop_reason','unknown'), error=native.get('error',''),
           optimization_time_s=num(native.get('optimization_time_s')),
           time_to_convergence_s=num(conv['cumulative_time_s']) if conv is not None else math.nan,
           converged=conv is not None, n_completed_evaluations=len(valid),
           final_iteration=last['iteration'] if last else '',
           final_design_time_s=last['cumulative_time_s'] if last else 0.,
           final_design_source='evaluated_design' if last else 'initial_design_no_completed_evaluation',
           objective_per_hour=last['objective_per_hour'] if last else math.nan,
           delta_U=last.get('delta_U',math.nan) if last else math.nan,
           delta_L=last.get('delta_L',math.nan) if last else math.nan,
           )
    s.update(freq_cols(env,f)); return s


def run_case(network, h, budget, out):
    folder=case_dir(out,network,h); folder.mkdir(parents=True,exist_ok=True)
    env, params, f0, device, dtype, meta=setup_case(network,h)
    meta['budget_s']=budget; meta['continue_after_convergence']=True
    meta['iteration_cap_disabled_for_experiment']=True
    meta['runs']={}; write_json(folder/'metadata.json',meta)
    for name in ('optimization.csv','summary_raw.csv','summary.csv','native_proposed.csv'):
        (folder/name).unlink(missing_ok=True)
    print(f'\n[{network} | h={h:g} min] Proposed | {budget:g}s', flush=True)
    result=proposed(env,params,f0,budget,folder,device,dtype)
    rows=standardize(env,result['history'],'Proposed',h,budget)
    summary=final_summary(env,rows,'Proposed',h,budget,result['summary'],f0)
    write_csv(folder/'optimization.csv',rows)
    write_csv(folder/'summary_raw.csv',[summary])
    meta['runs']['Proposed']=dict(stop_reason=summary['stop_reason'],
                                     optimization_time_s=summary['optimization_time_s'])
    write_json(folder/'metadata.json',meta)
    print(f"  Stop: {summary['stop_reason']} | J={num(summary['objective_per_hour']):.6f} | t={num(summary['optimization_time_s']):.3f}s",flush=True)
    del result; gc.collect()
    import torch
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    if summary['stop_reason']=='interrupted': raise KeyboardInterrupt
    evaluate_case(folder,env)


def evaluate_case(folder,env=None,*,policy=None):
    """Evaluate ONLY the last in-budget design (or the available initial f0).
    Use an independent reference-solver configuration.
    Successful evaluations survive an interruption; failed ones can be retried.
    """
    from tndp.config import EquilibriumEvaluationConfig
    from tndp.design import canonical_f, environment_fingerprint
    from tndp.environment_io import load_environment_module, build_environment
    from tndp.reference_evaluation import eval_signature, evaluate_frequency
    policy = EquilibriumEvaluationConfig() if policy is None else policy
    meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    if env is None:
        module=load_environment_module()
        data_dir = Path(meta['data_dir'])
        if not (data_dir/f"lines_{meta['network']}.txt").is_file():
            data_dir = Path(DATA_DIR or module.DATA_DIR)
        env=build_environment(module,meta['network'],meta['seed'],data_dir,'cpu','float64')
    if environment_fingerprint(env)!=meta['fingerprint']:
        raise ValueError('Model/data differ from the saved run; cannot evaluate its frequencies.')
    if not np.array_equal(env.line_ids,meta['line_ids']): raise ValueError('Line ordering mismatch')
    raw=[r for r in read_csv(folder/'summary_raw.csv') if r.get('method')=='Proposed']; path=folder/'summary.csv'
    if len(raw)!=1: raise ValueError(f'Expected one Proposed final design in {folder}')
    previous={r['method']:r for r in read_csv(path) if r.get('method')=='Proposed'} if path.exists() else {}
    result=[]
    signature=json.dumps(eval_signature(policy),sort_keys=True)
    for r in raw:
        old=previous.get(r['method']); f=canonical_f(env,row_freq(env,r))
        if (old and truth(old.get('equilibrium_valid'))
                and old.get('equilibrium_policy_signature')==signature
                and np.array_equal(row_freq(env,old),row_freq(env,r))):
            result.append(old)
        else:
            print(f"  Final convex evaluation: {meta['network']} h={meta['initial_headway_min']:g} {r['method']}",flush=True)
            info=evaluate_frequency(env,f,policy)
            result.append(dict(r,**info,equilibrium_policy_signature=signature))
        # Keep remaining previously saved records if interrupted mid-loop.
        done={q['method'] for q in result}
        write_csv(path,result+[q for m,q in previous.items() if m not in done])
        if not truth(result[-1].get('equilibrium_valid')):
            print('  WARNING: final equilibrium evaluation failed; see equilibrium_error.',flush=True)
    write_csv(path,result)
    return all(truth(r.get('equilibrium_valid')) for r in result)


def plot_network(network, headways, out):
    from plots.initial_robustness import plot_network as plot
    return plot(network, headways, out)


def make_tables(out,networks,headways):
    all_rows=[]; all_history=[]
    for network in networks:
        nr=[]; nh=[]
        for h in headways:
            folder=case_dir(out,network,h)
            for name,target in [('summary.csv',nr),('optimization.csv',nh)]:
                if (folder/name).exists():
                    target.extend(r for r in read_csv(folder/name) if r.get('method')=='Proposed')
        write_csv(Path(out)/f'summary_{network}.csv',nr)
        write_csv(Path(out)/f'optimization_{network}.csv',nh)
        all_rows.extend(nr); all_history.extend(nh)
    write_csv(Path(out)/'summary_all.csv',all_rows)
    write_csv(Path(out)/'optimization_all.csv',all_history)
    def fmt(x,d=2): return f'{num(x):.{d}f}' if math.isfinite(num(x)) else '--'
    tex=[r'\begin{table}[htbp]',r'\centering',r'\caption{Robustness of the proposed algorithm across initial designs.}',
         r'\label{tab:initial_robustness}',r'\small',r'\begin{tabular}{lrrrr}',r'\hline',
         r'Network & $h^0$ (min) & Conv. (s) & Internal obj. & Equilibrium obj. \\',r'\hline']
    last_net=None
    for r in all_rows:
        n=r['network']; new_net=n!=last_net
        if new_net and last_net is not None: tex.append(r'\hline')
        name=('Singapore CBD' if n=='Singapore' else n) if new_net else ''
        tex.append(' & '.join([name,f"{float(r['initial_headway_min']):g}",fmt(r['time_to_convergence_s']),
                    fmt(r['objective_per_hour']),fmt(r.get('equilibrium_objective_per_hour'))
                    if truth(r.get('equilibrium_valid')) else '--'])+r' \\')
        last_net=n
    tex += [r'\hline',r'\end{tabular}',r'\end{table}']
    (Path(out)/'Table_initial_robustness.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    return all_rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--network',choices=['all','toy','SiouxFalls','Singapore'],default=NETWORK)
    p.add_argument('--headways',type=float,nargs='+',default=INITIAL_HEADWAYS_MIN)
    p.add_argument('--time-limit',type=float,default=None)
    p.add_argument('--output-dir',type=Path,default=OUTPUT_DIR)
    p.add_argument('--optimize',action=argparse.BooleanOptionalAction,default=RUN_OPTIMIZATION)
    p.add_argument('--plot',action=argparse.BooleanOptionalAction,default=RUN_PLOT)
    group=p.add_mutually_exclusive_group(); group.add_argument('--plot-only',action='store_true'); group.add_argument('--evaluate-only',action='store_true')
    a=p.parse_args()
    if a.plot_only: a.optimize=False; a.plot=True
    if a.evaluate_only: a.optimize=False
    if not (a.optimize or a.plot or a.evaluate_only):
        print('Both optimization and plotting are disabled. Nothing to do.'); return
    a.output_dir.mkdir(parents=True,exist_ok=True)
    networks=('SiouxFalls','Singapore') if a.network=='all' else (a.network,)
    hs=tuple(a.headways)
    if not hs or len(set(hs))!=len(hs) or any(not math.isfinite(h) or h<=0 for h in hs): p.error('Headways must be unique, positive and finite.')
    if a.optimize or a.evaluate_only:
        # Plot-only mode needs no solver or model imports.
        import torch
        from tndp import main_defaults
        if main_defaults.CPU_THREADS is not None: torch.set_num_threads(main_defaults.CPU_THREADS)
    for n in networks:
        budget=TIME_BUDGET[n] if a.time_limit is None else a.time_limit
        if not math.isfinite(budget) or budget<=0: p.error('Budget must be positive and finite.')
        for h in hs:
            if a.evaluate_only: evaluate_case(case_dir(a.output_dir,n,h))
            elif a.optimize: run_case(n,h,budget,a.output_dir)
        if a.plot: plot_network(n,hs,a.output_dir)
    if a.optimize or a.evaluate_only:
        result=make_tables(a.output_dir,networks,hs)
        if any(not truth(r.get('equilibrium_valid')) for r in result):
            print('Some final equilibrium evaluations failed. Run --evaluate-only to retry.',flush=True)
            raise SystemExit(2)
    print(f'Outputs: {a.output_dir}',flush=True)


if __name__=='__main__':
    main()
