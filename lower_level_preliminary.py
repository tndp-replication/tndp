"""Appendix B: lower-level ILD parameter selection (forward runs only).

The common environment supplies demand, costs, incidence indices and initial
choice proportions. The numerical residual trace is implemented in
`tndp.assignment`; this driver only defines the parameter scan and CSV output.

Run all main networks: python lower_level_preliminary.py
Run one: python lower_level_preliminary.py --network Singapore
Use NETWORK from environment.py: python lower_level_preliminary.py --network configured
Output: runs/lower_level_preliminary/lower_level_residuals.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import environment as env_module
from tndp.assignment import run_nested_residual_trace

# Experiment settings (experiment-specific overrides; demand and cost settings
# are read directly from environment.py)
NETWORK = "all"  # "all" = SiouxFalls + Singapore; "configured" = environment.NETWORK
HEADWAYS = (180, 540, 900)  # seconds; all lines use f = 1 / headway
ETA_L_VALUES = (0.1, 0.05, 0.01)
T_L = 100
T_U = 10
ETA_U = 0.01
DEVICE = None  # None inherits environment.DEVICE (including "auto")
DTYPE = None   # None inherits environment.FLOAT_DTYPE; "float64" for precision checks
OUTPUT_DIR = Path(__file__).resolve().parent / "runs" / "lower_level_preliminary"


def run_nested(data, headway, eta_l, t_l=T_L, t_u=T_U, eta_u=ETA_U):
    """Compute the lower-level residual trajectories for a parameter setting."""
    return run_nested_residual_trace(data, headway, eta_l, t_l, t_u, eta_u)


def write_rows(writer, env, data, headway, eta_l, trajectories, lower_times, elapsed):
    for tau in range(trajectories.shape[1]):
        values = trajectories[:, tau]
        row = {
            "network": env.network, "seed": env.seed,
            "headway_s": headway, "frequency_veh_s": 1.0 / headway,
            "eta_L": eta_l, "T_L": trajectories.shape[1] - 1,
            "eta_U": ETA_U, "T_U": trajectories.shape[0], "tau": tau,
            "delta_L_avg": float(values.mean()), "delta_L_min": float(values.min()),
            "delta_L_max": float(values.max()),
            "lower_total_time_s": float(lower_times.sum()),
            "nested_run_time_s": elapsed,
            "total_demand_pax_h": float(env.demand_hourly.sum()),
            "device": str(data["device"]), "dtype": str(data["p0"].dtype).split(".")[-1],
        }
        row.update({f"delta_L_t{t}": float(value) for t, value in enumerate(values)})
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", default=NETWORK,
                        choices=("all", "configured", "toy", "SiouxFalls", "Singapore"))
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--dtype", choices=("float32", "float64"), default=DTYPE)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    networks = (("SiouxFalls", "Singapore") if args.network == "all" else
                (env_module.NETWORK if args.network == "configured" else args.network,))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "lower_level_residuals.csv"
    fields = ["network", "seed", "headway_s", "frequency_veh_s", "eta_L", "T_L",
              "eta_U", "T_U", "tau", "delta_L_avg", "delta_L_min", "delta_L_max"]
    fields += [f"delta_L_t{t}" for t in range(T_U)]
    fields += ["lower_total_time_s", "nested_run_time_s", "total_demand_pax_h", "device", "dtype"]
    if T_L < 1 or T_U < 1 or ETA_U <= 0 or not HEADWAYS or not ETA_L_VALUES:
        raise ValueError("Invalid preliminary settings")
    # Each invocation creates one new CSV; use a different output directory
    # for separate experiments to avoid overwriting a previous run.
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        handle.flush()
        for name in networks:
            env = env_module.construct_env(network=name, data_dir=args.data_dir)
            data = env.to_torch(device=args.device, dtype=args.dtype)
            print(f"\n{name}: {env.n_OD:,} OD, {env.n_path:,} paths, "
                  f"{env.n_strategy:,} strategies, {env.demand_hourly.sum():,.2f} pax/h; "
                  f"{data['device']}, {data['p0'].dtype}", flush=True)
            for headway in HEADWAYS:
                for eta_l in ETA_L_VALUES:
                    trajectory, times, elapsed = run_nested(
                        data, headway, eta_l, t_l=T_L, t_u=T_U, eta_u=ETA_U)
                    write_rows(writer, env, data, headway, eta_l, trajectory, times, elapsed)
                    handle.flush()
                    print(f"  headway={headway:>3} s | eta_L={eta_l:g} | "
                          f"final avg={trajectory[:, -1].mean():.6g} s | "
                          f"final max={trajectory[:, -1].max():.6g} s | "
                          f"{elapsed:.2f} s", flush=True)
            del data, env
    print(f"\nCSV saved: {output.resolve()}")


if __name__ == "__main__":
    main()
