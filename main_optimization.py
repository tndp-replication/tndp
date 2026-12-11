"""Fixed-depth differentiable transit-frequency optimization (Algorithm 5).

Run from the repository root. Exports the design trajectory, final assignment,
and three representative pre-forward states for gradient verification.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import torch
from tndp.config import DesignParameters
from tndp.optimization import run_frequency_optimization
from tndp.state_io import _write_csv, _save_states, export_final_assignment
from tndp.environment_io import load_environment_module, build_environment

# Experiment settings (None -> inherit environment.py)
NETWORK = "SiouxFalls"  # toy / SiouxFalls / Singapore / all / configured
from tndp.main_defaults import (
    SEED, DATA_DIR, DEVICE, DTYPE, OUTPUT_DIR, ETA_U_OVERRIDE, ETA_L_OVERRIDE,
    T_U_OVERRIDE, T_L_OVERRIDE, MU_OVERRIDE, EPSILON1_OVERRIDE, EPSILON2_OVERRIDE,
    MAX_DESIGN_ITERATIONS_OVERRIDE, GRADIENT_CLIP_NORM_OVERRIDE, INITIAL_HEADWAY_MIN,
    CHECKPOINT_LOWER, CPU_THREADS, PRINT_EVERY, EXPORT_FINAL_ASSIGNMENT,
    resolve_parameters,
)

def optimize(env, params: DesignParameters, *, output_dir=OUTPUT_DIR, device=None,
             dtype=None, initial_headway_min=None, print_every=PRINT_EVERY,
             export_assignment=EXPORT_FINAL_ASSIGNMENT, save_outputs=True):
    """Run Algorithm 5 and optionally export the design and assignment records."""
    output_dir = Path(output_dir)
    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
    result = run_frequency_optimization(
        env, params, device=device, dtype=dtype,
        initial_headway_min=initial_headway_min, print_every=print_every,
        state_dir=output_dir if save_outputs else None)
    if save_outputs:
        summary, history, stages = result['summary'], result['history'], result['stages']
        f = result['f']
        _write_csv(output_dir/f'optimization_{env.network}.csv', history)
        _write_csv(output_dir/f'summary_{env.network}.csv', [summary])
        _save_states(output_dir/f'states_{env.network}.npz', env, params,
                     stages['f'], stages['logp0'], stages['iteration'],
                     summary['stop_reason'], f.device, f.dtype)
        if export_assignment:
            export_final_assignment(output_dir/f'assignment_{env.network}.csv', env,
                                    result['terminal'], summary['final_iteration'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--network', default=NETWORK, choices=['toy','SiouxFalls','Singapore','all','configured'])
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--device', default=DEVICE)
    parser.add_argument('--dtype', choices=['float32','float64'], default=DTYPE)
    parser.add_argument('--eta-u', type=float, default=ETA_U_OVERRIDE)
    parser.add_argument('--eta-l', type=float, default=ETA_L_OVERRIDE)
    parser.add_argument('--t-u', type=int, default=T_U_OVERRIDE)
    parser.add_argument('--t-l', type=int, default=T_L_OVERRIDE)
    parser.add_argument('--mu', type=float, default=MU_OVERRIDE)
    parser.add_argument('--epsilon1', type=float, default=EPSILON1_OVERRIDE)
    parser.add_argument('--epsilon2', type=float, default=EPSILON2_OVERRIDE)
    parser.add_argument('--max-iterations', type=int, default=MAX_DESIGN_ITERATIONS_OVERRIDE)
    parser.add_argument('--gradient-clip-norm', type=float, default=GRADIENT_CLIP_NORM_OVERRIDE)
    parser.add_argument('--initial-headway', type=float, default=INITIAL_HEADWAY_MIN)
    parser.add_argument('--checkpoint-lower', action=argparse.BooleanOptionalAction, default=CHECKPOINT_LOWER)
    parser.add_argument('--cpu-threads', type=int, default=CPU_THREADS)
    parser.add_argument('--print-every', type=int, default=PRINT_EVERY)
    parser.add_argument('--export-assignment', action=argparse.BooleanOptionalAction, default=EXPORT_FINAL_ASSIGNMENT)
    args = parser.parse_args()
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    root = Path(__file__).resolve().parent
    module = load_environment_module()
    networks = list(module.NETWORK_CONFIG) if args.network=='all' else [module.NETWORK if args.network=='configured' else args.network]
    for network in networks:
        data_dir = args.data_dir
        if data_dir is None:
            configured = Path(getattr(module, 'DATA_DIR', root/'data'))
            data_dir = configured if configured.is_dir() else root
        env = build_environment(module, network, args.seed, data_dir, args.device, args.dtype)
        params = resolve_parameters(env, eta_U=args.eta_u, eta_L=args.eta_l, T_U=args.t_u, T_L=args.t_l,
                                    mu=args.mu, epsilon1=args.epsilon1, epsilon2=args.epsilon2,
                                    max_design_iterations=args.max_iterations, gradient_clip_norm=args.gradient_clip_norm,
                                    checkpoint_lower=args.checkpoint_lower)
        print(f'Environment: {module.__file__}\nNetwork: {env.network} | parameters: {params}', flush=True)
        result = optimize(env, params, output_dir=args.output_dir, device=args.device, dtype=args.dtype,
                          initial_headway_min=args.initial_headway, print_every=args.print_every,
                          export_assignment=args.export_assignment)
        print(f"Stop: {result['summary']['stop_reason']} | saved to {args.output_dir}", flush=True)
        del result


if __name__ == '__main__':
    main()
