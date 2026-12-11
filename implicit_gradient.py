"""Active-face implicit gradient verification (Appendix C.1).

Replays saved main-run states and optionally compares with existing FD
gradients. Uses sparse feasible tangents and a rank-revealing SVD of the
Hessian factor. At degenerate equilibria the fixed-face derivative is
conditional on the selected active set. Invalid candidates are recorded for
diagnosis but excluded from reported gradient comparison metrics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import multiprocessing as mp
import traceback
from pathlib import Path

import numpy as np
from tndp.diagnostics import RSSMonitor, RSS_POLL_INTERVAL_S
from tndp import implicit_gradient as _core
from tndp.config import ImplicitGradientConfig, IMPLICIT_SOLVER, IMPLICIT_SOLVER_TOL, ConvexSolverConfig, reference_solver_config
from tndp.implicit_gradient import metrics
from tndp.environment_io import load_environment_module, build_environment
from tndp.state_io import load_states
from tndp.design import environment_fingerprint
from tndp.convex_solver import require_conic_solver


ROOT = Path(__file__).resolve().parent
# Experiment settings
NETWORK = 'all'       # toy / SiouxFalls / Singapore / all
DATA_DIR = None
STATE_DIR = ROOT / 'runs' / 'main_optimization'
REFERENCE_DIR = ROOT / 'runs' / 'gradient_verification'
OUTPUT_DIR = ROOT / 'runs' / 'implicit_gradient'
STAGES = ('initial', 'intermediate', 'final')
SOLVER = IMPLICIT_SOLVER
SOLVER_TOL = IMPLICIT_SOLVER_TOL
GRADIENT_CONFIG = ImplicitGradientConfig()
CPU_THREADS = None


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_environment(network,state_path,data_dir):
    state=load_states(state_path); meta=state['metadata']
    if meta['network'] != network:
        raise ValueError('Checkpoint network mismatch.')
    module=load_environment_module()
    if data_dir is None:
        configured=Path(getattr(module,'DATA_DIR',ROOT/'data'))
        data_dir=configured if configured.is_dir() else ROOT
    env=build_environment(module,network,meta['seed'],data_dir,'cpu','float64')
    if environment_fingerprint(env)!=meta['fingerprint'] or not np.array_equal(state['line_ids'],env.line_ids):
        raise ValueError('Checkpoint environment mismatch: restore original input data and cost settings.')
    return env,state


def read_reference(path,state,state_hash,network):
    """Strictly validate FD stage, line ordering, frequency and state identity."""
    with Path(path).open(newline='',encoding='utf-8-sig') as fp:
        rows=list(csv.DictReader(fp))
    out={}
    for stage in STAGES:
        i=list(state['stage']).index(stage)
        r=[row for row in rows if row['stage'].lower()==stage]
        r.sort(key=lambda row:int(row['line_index']))
        if len(r)!=len(state['line_ids']):
            raise ValueError(f'FD reference has wrong number of rows at {stage}.')
        for j,row in enumerate(r):
            if (row['network']!=network or int(row['line_index'])!=j
                or int(row['line_id'])!=int(state['line_ids'][j])
                or int(row['iteration'])!=int(state['iteration'][i])
                or row['state_hash']!=state_hash
                or row['environment_fingerprint']!=state['metadata']['fingerprint']
                or not np.isclose(float(row['frequency_veh_s']),state['f'][i,j],rtol=1e-12,atol=1e-15)):
                raise ValueError(f'FD reference state mismatch: {stage}, line index {j}.')
            if row['valid'].strip().lower() not in ('true','1') or not np.isfinite(float(row['g_FD'])):
                raise ValueError(f'Invalid FD reference: {stage}, line {row["line_id"]}.')
        out[stage]=r
    return out


def worker(job):
    import torch
    if job['cpu_threads'] is not None:
        torch.set_num_threads(job['cpu_threads'])
    env,state=read_environment(job['network'],job['state_path'],job['data_dir'])
    meta=state['metadata']; i=list(state['stage']).index(job['stage'])
    f=np.asarray(state['f'][i],float)
    if job['solver']=='SLSQP' and env.n_path+env.n_strategy>ConvexSolverConfig().slsqp_max_variables:
        raise ValueError('SLSQP intended for small-network tests only.')
    if job['solver']!='SLSQP':
        require_conic_solver(job['solver'])  # exclude imports from timed evaluation
    config = reference_solver_config(job['solver'], job['tol'])
    with RSSMonitor(RSS_POLL_INTERVAL_S) as mem:
        result = _core.evaluate_implicit_gradient(
            env, f, check_support=job['check_support'], params=GRADIENT_CONFIG,
            solver_config=config)
    common=dict(network=env.network,stage=job['stage'],iteration=int(state['iteration'][i]),
                stop_reason=meta['stop_reason'],state_hash=job['state_hash'],
                environment_fingerprint=meta['fingerprint'],n_line=env.n_line)
    summary=dict(result['summary']); summary.update(common,method='Implicit',T_U='',
                solver=job['solver'],solver_tol=job['tol'],device='cpu',dtype='float64',
                memory_type='CPU incremental RSS (sampled)',
                memory_mb=mem.fields()['cpu_incremental_peak_rss_mb'],**mem.fields())
    rows=[]
    for j in range(env.n_line):
        rows.append(dict(**common,line_id=int(env.line_ids[j]),line_index=j,
                         frequency_veh_s=float(f[j]),valid=summary['valid'],
                         selected_active_flow_pax_h=summary['selected_active_flow_pax_h'],
                         g_implicit=float(result['gradient'][j]),g_implicit_candidate=float(result['candidate'][j]),
                         g_implicit_alternate=float(result['alternate'][j]),
                         g_direct=float(result['direct'][j]),g_equilibrium_correction=float(result['correction'][j]),
                         g_implicit_full_rhs=float(result['full_rhs'][j])))
    return summary,rows


def _child(job,conn):
    try:
        conn.send((True,worker(job)))
    except BaseException:
        conn.send((False,traceback.format_exc()))
    finally:
        conn.close()


def isolated(job):
    ctx=mp.get_context('spawn'); recv,send=ctx.Pipe(duplex=False)
    p=ctx.Process(target=_child,args=(job,send)); p.start(); send.close()
    try:
        ok,value=recv.recv()
    except EOFError:
        p.join(); raise RuntimeError(f'Worker exited without result: {p.exitcode}')
    finally:
        recv.close()
    p.join()
    if not ok:
        raise RuntimeError(value)
    return value


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    temp=path.with_suffix('.csv.tmp')
    with temp.open('w',newline='',encoding='utf-8') as fp:
        wr=csv.DictWriter(fp,fieldnames=fields); wr.writeheader(); wr.writerows(rows)
    temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--network',choices=['toy','SiouxFalls','Singapore','all'],default=NETWORK)
    p.add_argument('--data-dir',type=Path,default=DATA_DIR)
    p.add_argument('--state-dir',type=Path,default=STATE_DIR)
    p.add_argument('--reference-dir',type=Path,default=REFERENCE_DIR)
    p.add_argument('--output-dir',type=Path,default=OUTPUT_DIR)
    p.add_argument('--solver',choices=['MOSEK','CLARABEL','SLSQP'],default=SOLVER)
    p.add_argument('--solver-tol',type=float,default=SOLVER_TOL)
    p.add_argument('--cpu-threads',type=int,default=CPU_THREADS)
    p.add_argument('--no-reference',action='store_true',help='Evaluate without existing FD CSV (no E_g/S_g).')
    p.add_argument('--no-support-check',action='store_true',help='Disable optional support comparison (active-face fallback remains enabled).')
    args=p.parse_args()
    if not np.isfinite(args.solver_tol) or args.solver_tol<=0:
        p.error('Solver tolerance must be positive and finite.')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for net in (['SiouxFalls','Singapore'] if args.network=='all' else [args.network]):
        path=args.state_dir/f'states_{net}.npz'
        if not path.is_file():
            raise FileNotFoundError(f'Run main_optimization first: {path}')
        state=load_states(path); digest=file_hash(path)
        ref_path=args.reference_dir/f'gradient_components_{net}.csv'
        reference=None
        if not args.no_reference:
            if not ref_path.is_file():
                raise FileNotFoundError(f'Missing FD reference {ref_path}; use --no-reference for standalone tests.')
            reference=read_reference(ref_path,state,digest,net)
        base=dict(network=net,state_path=str(path),state_hash=digest,data_dir=args.data_dir,
                  solver=args.solver,tol=args.solver_tol,cpu_threads=args.cpu_threads,
                  check_support=GRADIENT_CONFIG.check_support_stability and not args.no_support_check)
        summaries,components=[],[]
        for stage in STAGES:
            print(f'[{net}/{stage}] implicit differentiation',flush=True)
            summary,rows=isolated(dict(**base,stage=stage))
            if reference is not None:
                for r,ref in zip(rows,reference[stage]):
                    r['g_FD']=float(ref['g_FD'])
                    for k in ('g_AD_1','g_AD_5'):
                        if k in ref: r[k]=float(ref[k])
                eg,sg=metrics([r['g_implicit'] for r in rows],[r['g_FD'] for r in rows])
                ce,csim=metrics([r['g_implicit_candidate'] for r in rows],[r['g_FD'] for r in rows])
                summary.update(E_g=eg,S_g=sg,E_g_candidate=ce,S_g_candidate=csim,reference_valid=True)
            else:
                summary.update(E_g='',S_g='',reference_valid=False)
            summaries.append(summary);components.extend(rows)
            write_csv(args.output_dir/f'gradient_components_{net}.csv',components)
            write_csv(args.output_dir/f'summary_{net}.csv',summaries)
            print(f'  valid={summary["valid"]} rank={summary.get("hessian_rank","-")}/'
                  f'{summary.get("tangent_dimension","-")} E_g={summary["E_g"]} S_g={summary["S_g"]} '
                  f'time={summary["time_s"]:.3f}s; {summary.get("error","")}',flush=True)


if __name__=='__main__':
    mp.freeze_support()
    main()
