"""AD and central finite-difference gradient verification (Section 5.3).

Replays the representative states from main_optimization.py. Each FD
perturbation must pass independent equilibrium checks. Each stage and method
is evaluated in a separate process for time and memory measurements.
Frequencies are veh/s; objectives are currency/s.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np
import torch
import environment as env_module
from tndp import convex_solver as cp_solver
from tndp.config import DesignParameters, ConvexSolverConfig, reference_solver_config
from tndp.design import environment_fingerprint
from tndp.state_io import load_states
from tndp.gradients import evaluate_gradient, equilibrium_diagnostics, gradient_metrics
from tndp.diagnostics import RSSMonitor, RSS_POLL_INTERVAL_S
from tndp.finite_difference import (
    FD_FEAS_TOL, FD_UPPER_GAP_TOL, FD_ACTIVE_LOWER_GAP_TOL,
    FD_FW_REL_GAP_TOL, RECOVERY_LIMITS, MOSEK_ATTEMPTS,
    fd_component,
)

ROOT = Path(__file__).resolve().parent
# Experiment settings
NETWORK = "all"       # toy / SiouxFalls / Singapore / all
DATA_DIR = None
STATE_DIR = ROOT / "runs" / "main_optimization"
OUTPUT_DIR = ROOT / "runs" / "gradient_verification"
DEVICE = None                # AD: None replays saved device
DTYPE = None                 # AD: None replays saved dtype
AD_DEPTHS = (1, 5)
STAGES = ("initial", "intermediate", "final")
FD_SOLVER = "MOSEK"
FD_STEP = 1e-5               # veh/s
FD_SOLVER_TOL = 1e-8         # unchanged for every attempt
# If True, stop after saving the first stage containing an invalid FD vector.
# False collects all stages and all diagnostics (not a resume mechanism).
STOP_ON_INVALID_STAGE = False
CPU_THREADS = None            # PyTorch; None keeps default
def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='', encoding='utf-8') as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    temp.replace(path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_signature():
    # Fingerprint the numerical sources used for the FD reference.
    h = hashlib.sha256()
    for name in ('convex_solver.py', 'costs.py', 'config.py', 'finite_difference.py'):
        h.update(name.encode('utf-8'))
        h.update((ROOT / 'tndp' / name).read_bytes())
    return h.hexdigest()


def read_environment(network, state_path, data_dir):
    state = load_states(state_path)
    meta = state['metadata']
    if meta['network'] != network:
        raise ValueError('Checkpoint network does not match requested network.')
    if data_dir is None:
        configured = Path(getattr(env_module, 'DATA_DIR', ROOT/'data'))
        data_dir = configured if configured.is_dir() else ROOT
    env = env_module.construct_env(network=network, seed=int(meta['seed']), data_dir=data_dir, device='cpu', float_dtype='float64')
    if environment_fingerprint(env) != meta['fingerprint']:
        raise ValueError('Checkpoint environment mismatch: restore original network/demand/cost data.')
    if not np.array_equal(state['line_ids'], env.line_ids):
        raise ValueError('Line ordering mismatch.')
    return env, state


def worker(job):
    """One isolated stage/method evaluation. Setup and I/O are untimed."""
    if job['cpu_threads'] is not None:
        torch.set_num_threads(job['cpu_threads'])
    env, state = read_environment(job['network'], job['state_path'], job['data_dir'])
    meta = state['metadata']
    index = list(state['stage']).index(job['stage'])
    f = np.asarray(state['f'][index], dtype=np.float64)
    logp = state['logp0'][index]
    if not np.isfinite(f).all() or np.any(f <= 0):
        raise ValueError('Invalid saved frequency.')
    common = dict(network=env.network, stage=job['stage'], iteration=int(state['iteration'][index]),
                  stop_reason=meta['stop_reason'], state_hash=job['state_hash'],
                  environment_fingerprint=meta['fingerprint'], n_line=env.n_line)
    method = job['method']
    if method == 'AD':
        device = job['device'] or meta['device']
        dtype = job['dtype'] or meta['dtype'].removeprefix('torch.')
        data = env.to_torch(device=device, dtype=dtype)
        ft = torch.as_tensor(f, device=data['f0'].device, dtype=data['f0'].dtype)
        pt = torch.as_tensor(logp, device=ft.device, dtype=ft.dtype)
        params = replace(DesignParameters(**meta['parameters']), T_U=job['depth'])
        # No full-gradient warmup: both AD and FD measure a fresh worker's
        # first evaluation, with imports and state/tensor setup excluded.
        with RSSMonitor(RSS_POLL_INTERVAL_S) as mem:
            out = evaluate_gradient(data, ft, pt, params)
        g = out['gradient'].cpu().numpy().astype(float)
        du, dl = equilibrium_diagnostics(data, out['terminal'])
        summary = dict(**common, method='AD', T_U=params.T_U, T_L=params.T_L,
                       eta_U=params.eta_U, eta_L=params.eta_L, device=str(ft.device), dtype=str(ft.dtype),
                       checkpoint_lower=params.checkpoint_lower, objective_per_s=float(out['terminal']['objective_per_s'].item()),
                       delta_U=float(du.item()), delta_L=float(dl.item()), valid=bool(np.isfinite(g).all()),
                       time_s=out['gradient_time_s'], gpu_peak_allocated_mb=out['gpu_peak_allocated_mb'],
                       gpu_incremental_peak_mb=out['gpu_incremental_peak_mb'],
                       memory_mb=out['gpu_incremental_peak_mb'] if ft.is_cuda else mem.fields()['cpu_incremental_peak_rss_mb'],
                       memory_type='GPU incremental allocated' if ft.is_cuda else 'CPU incremental RSS (sampled)', **mem.fields())
        return dict(summary=summary, gradient=g.tolist())
    if job['solver'] == 'SLSQP' and env.n_path+env.n_strategy > ConvexSolverConfig().slsqp_max_variables:
        raise ValueError('SLSQP is for toy-network testing only.')
    if job['solver'] != 'SLSQP':
        cp_solver.require_conic_solver(job['solver'])  # imports excluded from timing
    config = reference_solver_config(job['solver'], job['tol'])
    with RSSMonitor(RSS_POLL_INTERVAL_S) as mem:
        start = perf_counter()
        rows = []
        for j in range(env.n_line):
            row = fd_component(env, f, j, job['h'], config=config)
            rows.append(row)
            print(f"[{env.network}/{job['stage']}] FD {j+1}/{env.n_line} "
                  f"line={row['line_id']} valid={row['valid']} "
                  f"g={row['g_FD_candidate']:.8g}", flush=True)
        elapsed = perf_counter()-start
    for row in rows:
        row.update(common, solver=job['solver'], formulation='power_cone' if job['solver']=='MOSEK' else config.power_formulation, solver_tol=job['tol'])
    g = np.array([r['g_FD'] for r in rows]); valid = bool(np.isfinite(g).all())
    summary = dict(**common, method='FD', T_U='', device='cpu', dtype='float64',
                   solver=job['solver'], formulation='power_cone' if job['solver']=='MOSEK' else config.power_formulation, solver_tol=job['tol'], step_veh_s=job['h'],
                   valid=valid, fd_parameter_selection='fixed',
                   solver_code_hash=job['solver_code_hash'],
                   recovery_limits=json.dumps(RECOVERY_LIMITS),
                   fallback_sequence=json.dumps(MOSEK_ATTEMPTS) if job['solver']=='MOSEK' else '',
                   fd_feas_tol=FD_FEAS_TOL, fd_upper_gap_tol=FD_UPPER_GAP_TOL,
                   fd_active_lower_gap_tol=FD_ACTIVE_LOWER_GAP_TOL, fd_fw_rel_gap_tol=FD_FW_REL_GAP_TOL, time_s=elapsed,
                   n_solves=2*env.n_line,
                   n_solver_attempts=sum(r['n_attempts_plus']+r['n_attempts_minus'] for r in rows),
                   n_fallback_solves=sum(bool(r[k]) for r in rows for k in ('fallback_used_plus','fallback_used_minus')),
                   n_failed_solves=sum(not r[k] for r in rows for k in ('valid_plus','valid_minus')),
                   gpu_peak_allocated_mb='', gpu_incremental_peak_mb='',
                   memory_mb=mem.fields()['cpu_incremental_peak_rss_mb'], memory_type='CPU incremental RSS (sampled)', **mem.fields())
    return dict(summary=summary, gradient=g.tolist(), rows=rows)


def _child(job, conn):
    try:
        conn.send((True,worker(job)))
    except BaseException:
        conn.send((False,traceback.format_exc()))
    finally:
        conn.close()


def isolated(job):
    ctx=mp.get_context('spawn'); recv, send=ctx.Pipe(duplex=False)
    p=ctx.Process(target=_child,args=(job,send)); p.start(); send.close()
    try:
        ok, value=recv.recv()
    except EOFError:
        p.join(); raise RuntimeError(f'Worker exited without result: {p.exitcode}')
    finally:
        recv.close()
    p.join()
    if not ok:
        raise RuntimeError(value)
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--network', choices=['toy','SiouxFalls','Singapore','all'], default=NETWORK)
    # Accept the full-experiment mode flag for existing run commands.
    p.add_argument('--mode', choices=['full'], default='full', help=argparse.SUPPRESS)
    p.add_argument('--data-dir', type=Path, default=DATA_DIR)
    p.add_argument('--state-dir', type=Path, default=STATE_DIR)
    p.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    p.add_argument('--device', default=DEVICE)
    p.add_argument('--dtype', choices=['float32','float64'], default=DTYPE)
    p.add_argument('--solver', choices=['MOSEK','CLARABEL','SLSQP'], default=FD_SOLVER)
    p.add_argument('--fd-step', type=float, default=FD_STEP)
    p.add_argument('--solver-tol', type=float, default=FD_SOLVER_TOL)
    p.add_argument('--cpu-threads', type=int, default=CPU_THREADS)
    args = p.parse_args()
    if any(not math.isfinite(x) or x <= 0 for x in (args.fd_step, args.solver_tol)):
        p.error('FD step and solver tolerance must be finite and positive.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    networks = ['SiouxFalls','Singapore'] if args.network == 'all' else [args.network]
    for net in networks:
        state_path = args.state_dir / f'states_{net}.npz'
        if not state_path.is_file():
            raise FileNotFoundError(f'Run main_optimization first: missing {state_path}')
        state = load_states(state_path)
        if len(set(state['iteration'].tolist())) < len(STAGES):
            print(f'WARNING: {net} has duplicate stage iterations.', flush=True)
        base = dict(network=net, state_path=str(state_path), data_dir=args.data_dir,
                    state_hash=file_hash(state_path), solver=args.solver,
                    solver_code_hash=config_signature(), cpu_threads=args.cpu_threads,
                    device=args.device, dtype=args.dtype)
        print(f'[{net}] fixed h={args.fd_step:g} veh/s, solver tolerance={args.solver_tol:g}', flush=True)
        components, summaries = [], []
        # Never merge previous runs or silently carry over old components.
        for stage in STAGES:
            print(f'[{net}/{stage}] starting FD', flush=True)
            job = dict(**base, stage=stage)
            fd = isolated(dict(**job, method='FD', h=args.fd_step, tol=args.solver_tol))
            fd['summary'].update(E_g='', S_g='')
            summaries.append(fd['summary'])
            ads = {}
            for depth in AD_DEPTHS:
                ad = isolated(dict(**job, method='AD', depth=depth))
                eg, sg = gradient_metrics(ad['gradient'], fd['gradient'])
                ad['summary'].update(E_g=eg, S_g=sg, reference_valid=fd['summary']['valid'])
                summaries.append(ad['summary'])
                ads[depth] = ad['gradient']
            for j, row in enumerate(fd['rows']):
                for depth, g in ads.items():
                    row[f'g_AD_{depth}'] = g[j]
                components.append(row)
            write_csv(args.output_dir / f'gradient_components_{net}.csv', components)
            write_csv(args.output_dir / f'summary_{net}.csv', summaries)
            print(f'[{net}/{stage}] FD valid={fd["summary"]["valid"]}; '
                  f'failed solves={fd["summary"]["n_failed_solves"]}; '
                  f'attempts={fd["summary"]["n_solver_attempts"]}; saved CSVs', flush=True)
            if not fd['summary']['valid']:
                print('WARNING: incomplete FD vector; E_g/S_g remain NaN.', flush=True)
                if STOP_ON_INVALID_STAGE:
                    break


if __name__ == '__main__':
    mp.freeze_support()
    main()
