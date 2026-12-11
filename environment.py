"""Unified environment for the fixed-route transit frequency-design experiments.

Run: python environment.py
Or:  python environment.py --network Singapore
Data: data/lines_<network>.txt and data/travel_time_<network>.txt,
relative to this file. Only NumPy and SciPy are needed to construct an
Environment; PyTorch is imported lazily by Environment.to_torch().

External station IDs are 1-based and index the travel-time matrix. All
internal indices are 0-based. Inputs/diagnostics use pax/h; mathematical
flow arrays (d, q) use pax/s. Frequencies are veh/s; times are seconds.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import argparse
import numpy as np
from scipy.sparse import csr_matrix


# Shared settings (defined in tndp/config.py)
from tndp.config import (NETWORK, DATA_DIR, RANDOM_SEED, DEVICE, FLOAT_DTYPE,
                         NetworkConfig, NETWORK_CONFIG, CostConfig, COST_CONFIG,
                         AlgorithmConfig, ALGORITHM_CONFIG)

# 2. DATA STRUCTURE
@dataclass
class Environment:
    network: str
    seed: int
    config: NetworkConfig
    cost: CostConfig
    algorithm: AlgorithmConfig
    device: str
    float_dtype: str
    # Original IDs and human-readable network data (internal station indices).
    station_ids: np.ndarray
    line_ids: np.ndarray
    routes: tuple[tuple[int, ...], ...]
    travel_time: np.ndarray
    od_pairs: np.ndarray                 # W x 2, zero-based station indices
    sections: np.ndarray                 # S x 2, zero-based station indices
    paths: tuple[tuple[int, ...], ...]    # section indices
    strategies: tuple[tuple[int, ...], ...]  # line indices
    # Demand and basic design data.
    demand_hourly: np.ndarray            # W, pax/h
    OD_hourly: np.ndarray                # N x N, pax/h, excluded OD = 0
    d: np.ndarray                        # W, pax/s
    q: np.ndarray                        # R, pax/s
    t: np.ndarray                        # E, seconds
    line_distance: np.ndarray            # L, meters
    kappa: np.ndarray                    # L, $/vehicle trip
    f0: np.ndarray                       # L, veh/s
    f_min: np.ndarray
    f_max: np.ndarray
    p0: np.ndarray                       # R, strictly positive uniform by OD
    pi0: np.ndarray                      # K, strictly positive uniform by section
    # Sparse relation matrices, same orientations as the manuscript.
    Sigma: csr_matrix                    # W x R
    Lambda: csr_matrix                   # S x R
    Gamma: csr_matrix                    # S x K
    A: csr_matrix                        # L x K
    B: csr_matrix                        # K x N
    Xi: csr_matrix                       # E x K
    # Matrix-free grouped-reduction indices for assignment.py.
    path_od: np.ndarray                  # R -> W
    path_index: np.ndarray               # each path-section occurrence -> R
    path_section: np.ndarray             # each path-section occurrence -> S
    strategy_section: np.ndarray         # K -> S
    segment_line: np.ndarray             # E -> L
    segment_from: np.ndarray             # E -> N
    segment_to: np.ndarray               # E -> N
    segment_position: np.ndarray         # E -> position within its line
    # One membership per (strategy, constituent line). Each membership
    # has one boarding segment and possibly several onboard segments.
    member_strategy: np.ndarray          # H -> K
    member_line: np.ndarray              # H -> L
    boarding_segment: np.ndarray         # H -> E
    onboard_member: np.ndarray           # Q -> H
    onboard_segment: np.ndarray          # Q -> E
    # Reachability counts before positive-demand filtering.
    reachable_od_count: int
    reachable_origin_count: int

    @property
    def n_station(self): return len(self.station_ids)
    @property
    def n_line(self): return len(self.line_ids)
    @property
    def n_OD(self): return len(self.od_pairs)
    @property
    def n_section(self): return len(self.sections)
    @property
    def n_path(self): return len(self.paths)
    @property
    def n_strategy(self): return len(self.strategies)
    @property
    def n_segment(self): return len(self.t)

    def frequency_matrices(self, f):
        """NumPy/SciPy M(f), N(f) for reference solvers; NOT for AutoDiff."""
        f = np.asarray(f, dtype=float)
        if f.shape != (self.n_line,) or not np.all(np.isfinite(f)) or np.any(f <= 0):
            raise ValueError("f must be a positive finite vector of length n_line")
        raw = f[self.member_line]
        denominator = np.bincount(self.member_strategy, weights=raw,
                                  minlength=self.n_strategy)
        weights = raw / denominator[self.member_strategy]
        M = csr_matrix((weights, (self.boarding_segment, self.member_strategy)),
                       shape=(self.n_segment, self.n_strategy))
        N = csr_matrix((weights[self.onboard_member],
                        (self.onboard_segment, self.member_strategy[self.onboard_member])),
                       shape=(self.n_segment, self.n_strategy))
        return M, N

    def to_torch(self, device=None, dtype=None):
        """Return tensor dictionary for sparse/grouped PyTorch implementation.

        Does not densify or transfer the SciPy relation matrices. Compute M,N
        weights from the CURRENT differentiable f in assignment.py, not from
        frequency_matrices(), which is for CPU reference use only.
        """
        import torch
        device = self.device if device is None else device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = self.float_dtype if dtype is None else dtype
        if isinstance(dtype, str):
            if dtype not in ("float32", "float64"):
                raise ValueError("dtype must be float32 or float64")
            dtype = getattr(torch, dtype)
        result = {"network": self.network, "cost": self.cost,
                  "algorithm": self.algorithm, "device": torch.device(device)}
        for name in ("d", "q", "t", "kappa", "f0", "f_min", "f_max", "p0", "pi0",
                     "demand_hourly", "line_distance"):
            result[name] = torch.as_tensor(getattr(self, name), dtype=dtype, device=device)
        for name in ("path_od", "path_index", "path_section", "strategy_section",
                     "segment_line", "segment_from", "segment_to", "segment_position",
                     "member_strategy", "member_line", "boarding_segment",
                     "onboard_member", "onboard_segment", "od_pairs", "sections"):
            result[name] = torch.as_tensor(getattr(self, name), dtype=torch.long, device=device)
        for name in ("n_station", "n_line", "n_OD", "n_section", "n_path", "n_strategy", "n_segment"):
            result[name] = getattr(self, name)
        return result

    def statistics(self):
        """Statistics for manuscript tables and reproducibility checks."""
        counts = np.bincount(self.strategy_section, minlength=self.n_section)
        # All nonempty subsets are enumerated, so 2^m - 1 strategies imply m lines.
        common = np.rint(np.log2(counts + 1)).astype(int)
        lengths = np.array([len(p) for p in self.paths])
        return {
            "network": self.network,
            "stations": self.n_station, "lines": self.n_line,
            "all_od_pairs": self.n_station * (self.n_station - 1),
            "reachable_od_pairs": self.reachable_od_count,
            "reachable_origins": self.reachable_origin_count,
            "valid_od_pairs": self.n_OD,
            "active_origins": len(np.unique(self.od_pairs[:, 0])),
            "total_demand_pax_per_hour": float(self.demand_hourly.sum()),
            "reachable_od_ratio": self.reachable_od_count / max(1, self.n_station * (self.n_station - 1)),
            "sections": self.n_section, "paths": self.n_path,
            "strategies": self.n_strategy, "line_segments": self.n_segment,
            "max_common_lines_per_section": int(common.max()),
            "avg_common_lines_per_section": float(common.mean()),
            "max_strategies_per_section": int(counts.max()),
            "avg_strategies_per_section": float(counts.mean()),
            "max_sections_per_path": int(lengths.max()),
            "avg_sections_per_path": float(lengths.mean()),
            "min_used_segment_time_s": float(self.t.min()),
            "max_used_segment_time_s": float(self.t.max()),
        }


# 3. NETWORK CONSTRUCTION HELPERS
def _read_network(network, data_dir):
    time_file = data_dir / f"travel_time_{network}.txt"
    line_file = data_dir / f"lines_{network}.txt"
    time = np.loadtxt(time_file, dtype=float, ndmin=2)
    if (time.ndim != 2 or time.shape[0] != time.shape[1] or
            not np.all(np.isfinite(time)) or np.any(time < 0) or
            not np.allclose(np.diag(time), 0)):
        raise ValueError(f"{time_file}: expected square finite nonnegative seconds matrix with zero diagonal")
    n = time.shape[0]
    all_routes = {}
    for row, text in enumerate(line_file.read_text(encoding="utf-8-sig").splitlines(), 1):
        text = text.split("#", 1)[0].strip()
        if not text:
            continue
        parts = [int(x) for x in text.split()]
        line, *raw = parts
        if line in all_routes or len(raw) < 2:
            raise ValueError(f"{line_file}:{row}: duplicate line ID or fewer than two stops")
        if not all(1 <= x <= n for x in raw):
            raise ValueError(f"{line_file}:{row}: station ID outside 1..{n}")
        # The supplied routes have no repeated stops. Fail explicitly on loops
        # because an origin-destination pair could then identify several rides.
        if len(set(raw)) != len(raw):
            raise ValueError(f"{line_file}:{row}: repeated station in line {line}; split looping routes first")
        route = tuple(x - 1 for x in raw)
        if any(time[i, j] <= 0 for i, j in zip(route, route[1:])):
            raise ValueError(f"{line_file}:{row}: nonpositive time on a used line segment")
        all_routes[line] = route
    if not all_routes:
        raise ValueError("No transit lines found")
    return time, np.array(list(all_routes), dtype=np.int64), tuple(all_routes.values())


def _segments_and_sections(routes, time):
    # Each physical line has its own directed segments, even on shared roads.
    segment_line, segment_from, segment_to, segment_position, t = [], [], [], [], []
    section_rides = defaultdict(dict)
    for l, route in enumerate(routes):
        start = len(t)
        for j, (o, d) in enumerate(zip(route, route[1:])):
            segment_line.append(l); segment_from.append(o); segment_to.append(d)
            segment_position.append(j); t.append(time[o, d])
        # Each line serving the endpoints contributes its contiguous segment range.
        for i, o in enumerate(route[:-1]):
            for j in range(i + 1, len(route)):
                section_rides[o, route[j]][l] = (start + i, start + j)
    return (section_rides, np.array(segment_line, dtype=np.int64),
            np.array(segment_from, dtype=np.int64), np.array(segment_to, dtype=np.int64),
            np.array(segment_position, dtype=np.int64), np.array(t, dtype=float))


def _enumerate_paths(n, section_rides, max_sections):
    """All paths up to max_sections; no repeated transfer endpoints.

    No distance/time/detour filtering. Interior stops of rides are not
    transfer endpoints and are not part of the visited-endpoint test.
    """
    if not isinstance(max_sections, int) or max_sections < 1:
        raise ValueError("max_sections must be a positive integer")
    section_keys = tuple(sorted(section_rides))
    outgoing = [[] for _ in range(n)]
    for s, (o, d) in enumerate(section_keys):
        outgoing[o].append((s, d))
    by_od = defaultdict(list)
    def visit(origin, current, visited, path):
        if path:
            by_od[origin, current].append(path)
        if len(path) == max_sections:
            return
        for s, dest in outgoing[current]:
            if dest not in visited:
                visit(origin, dest, visited | {dest}, path + (s,))
    for origin in range(n):
        visit(origin, origin, {origin}, ())
    return section_keys, by_od


def _generate_demand(by_od, n, config, seed):
    """Reachability is computed BEFORE assigning demand. Returned values are pax/h."""
    rng = np.random.default_rng(seed)
    reachable = sorted(by_od)
    if not reachable:
        raise ValueError("No reachable OD pairs")
    demand = {}
    if config.demand_mode == "explicit":
        for i, j, value in config.od_demand:
            od = (i - 1, j - 1)
            if not np.isfinite(value) or value < 0 or od in demand:
                raise ValueError(f"Invalid or duplicate explicit demand ({i}, {j})")
            if not (0 <= od[0] < n and 0 <= od[1] < n) or i == j:
                raise ValueError(f"Invalid explicit OD ({i}, {j})")
            if value > 0 and od not in by_od:
                raise ValueError(f"Positive explicit OD ({i}, {j}) is unreachable")
            if value > 0:
                demand[od] = float(value)
    elif config.demand_mode == "random_od":
        if not (0 < config.demand_min <= config.demand_max):
            raise ValueError("Expected 0 < demand_min <= demand_max")
        vals = rng.integers(config.demand_min, config.demand_max + 1, size=len(reachable))
        demand = dict(zip(reachable, map(float, vals)))
    elif config.demand_mode == "fixed_origin_total":
        if not np.isfinite(config.origin_demand) or config.origin_demand <= 0:
            raise ValueError("origin_demand must be positive")
        destinations = defaultdict(list)
        for i, j in reachable:
            destinations[i].append(j)
        for i, js in destinations.items():
            weights = rng.random(len(js)) + np.finfo(float).eps
            vals = config.origin_demand * weights / weights.sum()
            # Remove the tiny floating-point summation discrepancy.
            vals[-1] += config.origin_demand - vals.sum()
            demand.update({(i, j): float(v) for j, v in zip(js, vals)})
    else:
        raise ValueError(f"Unknown demand mode: {config.demand_mode}")
    if not demand:
        raise ValueError("No positive-demand OD pairs")
    return dict(sorted(demand.items()))


def _incidence(rows, cols, shape):
    return csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=shape)


# 4. PUBLIC CONSTRUCTOR
def construct_env(network=None, seed=None, data_dir=None, *,
                  network_config=None, cost_config=None,
                  algorithm_config=None, device=None, float_dtype=None):
    """Build a full network. Optional overrides leave global settings unchanged.

    None for network/seed/data_dir uses the shared configuration.
    Only reachable, positive-demand OD pairs enter the assignment.
    """
    network = NETWORK if network is None else network
    names = {x.lower(): x for x in NETWORK_CONFIG}
    if str(network).lower() not in names:
        raise ValueError(f"Unknown network {network!r}; choose {list(NETWORK_CONFIG)}")
    network = names[str(network).lower()]
    seed = RANDOM_SEED if seed is None else seed
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    data_dir = Path(DATA_DIR if data_dir is None else data_dir)
    cfg = NETWORK_CONFIG[network] if network_config is None else network_config
    cost = COST_CONFIG if cost_config is None else cost_config
    alg = ALGORITHM_CONFIG[network] if algorithm_config is None else algorithm_config
    device = DEVICE if device is None else device
    dtype = FLOAT_DTYPE if float_dtype is None else float_dtype
    if dtype not in ("float32", "float64"):
        raise ValueError("float_dtype must be float32 or float64")
    if not 0 < cost.f_min <= cost.f_initial <= cost.f_max or cost.bus_speed <= 0:
        raise ValueError("Invalid positive frequency bounds, initialization or bus speed")
    if (min(cost.B0, cost.C0) <= 0 or min(cost.tau_b, cost.alpha_b, cost.alpha_o,
            cost.omega, cost.theta, cost.cost_per_meter) < 0 or min(cost.beta_b, cost.beta_o) < 1):
        raise ValueError("Invalid cost parameters; beta >= 1 ensures C1 costs at zero flow")
    if min(alg.eta_U, alg.eta_L, alg.mu) <= 0 or min(alg.T_U, alg.T_L, alg.max_design_iterations) < 1:
        raise ValueError("Invalid algorithm parameters")

    time, original_line_ids, routes = _read_network(network, data_dir)
    n, L = time.shape[0], len(routes)
    rides, seg_line, seg_from, seg_to, seg_pos, t = _segments_and_sections(routes, time)
    all_sections, by_od = _enumerate_paths(n, rides, cfg.max_sections)
    demand = _generate_demand(by_od, n, cfg, seed)
    od_pairs = np.asarray(list(demand), dtype=np.int64)
    W = len(od_pairs)
    hourly = np.asarray(list(demand.values()), dtype=float)
    OD_hourly = np.zeros((n, n), dtype=float)
    OD_hourly[od_pairs[:, 0], od_pairs[:, 1]] = hourly
    d = hourly / 3600.0

    # Keep only sections appearing in positive-demand paths.
    old_paths, path_od = [], []
    for w, od in enumerate(demand):
        ps = by_od[od]
        old_paths.extend(ps)
        path_od.extend([w] * len(ps))
    old_ids = sorted({s for p in old_paths for s in p})
    new_id = {old: new for new, old in enumerate(old_ids)}
    paths = tuple(tuple(new_id[s] for s in p) for p in old_paths)
    sections = np.array([all_sections[s] for s in old_ids], dtype=np.int64)
    S, R = len(sections), len(paths)
    path_od = np.asarray(path_od, dtype=np.int64)
    path_index = np.repeat(np.arange(R, dtype=np.int64), [len(p) for p in paths])
    path_section = np.fromiter((s for p in paths for s in p), dtype=np.int64)
    q = d[path_od]
    p0 = 1.0 / np.bincount(path_od, minlength=W)[path_od]

    # All nonempty subsets of the lines serving each retained section.
    strategies, strategy_section = [], []
    member_strategy, member_line, boarding_segment = [], [], []
    onboard_member, onboard_segment = [], []
    for s, key in enumerate(map(tuple, sections)):
        line_rides = rides[key]
        lines = sorted(line_rides)
        for size in range(1, len(lines) + 1):
            for strategy in combinations(lines, size):
                k = len(strategies)
                strategies.append(strategy)
                strategy_section.append(s)
                for l in strategy:
                    h = len(member_line)
                    first, end = line_rides[l]
                    member_strategy.append(k); member_line.append(l)
                    boarding_segment.append(first)
                    onboard_segment.extend(range(first, end))
                    onboard_member.extend([h] * (end - first))
    K, E = len(strategies), len(t)
    (strategy_section, member_strategy, member_line, boarding_segment,
     onboard_member, onboard_segment) = tuple(np.asarray(x, dtype=np.int64) for x in
        (strategy_section, member_strategy, member_line, boarding_segment,
         onboard_member, onboard_segment))
    pi0 = 1.0 / np.bincount(strategy_section, minlength=S)[strategy_section]
    Sigma = _incidence(path_od, np.arange(R), (W, R))
    Lambda = _incidence(path_section, path_index, (S, R))
    Gamma = _incidence(strategy_section, np.arange(K), (S, K))
    A = _incidence(member_line, member_strategy, (L, K))
    B = _incidence(np.arange(K), sections[strategy_section, 0], (K, n))
    Xi = _incidence(onboard_segment, member_strategy[onboard_member], (E, K))
    line_distance = cost.bus_speed * np.bincount(seg_line, weights=t, minlength=L)
    env = Environment(
        network=network, seed=int(seed), config=cfg, cost=cost, algorithm=alg,
        device=device, float_dtype=dtype, station_ids=np.arange(1, n + 1),
        line_ids=original_line_ids, routes=routes, travel_time=time, od_pairs=od_pairs,
        sections=sections, paths=paths, strategies=tuple(strategies),
        demand_hourly=hourly, OD_hourly=OD_hourly, d=d, q=q, t=t,
        line_distance=line_distance, kappa=cost.cost_per_meter * line_distance,
        f0=np.full(L, cost.f_initial), f_min=np.full(L, cost.f_min), f_max=np.full(L, cost.f_max),
        p0=p0, pi0=pi0, Sigma=Sigma, Lambda=Lambda, Gamma=Gamma, A=A, B=B, Xi=Xi,
        path_od=path_od, path_index=path_index, path_section=path_section,
        strategy_section=strategy_section, segment_line=seg_line,
        segment_from=seg_from, segment_to=seg_to, segment_position=seg_pos,
        member_strategy=member_strategy, member_line=member_line,
        boarding_segment=boarding_segment, onboard_member=onboard_member,
        onboard_segment=onboard_segment, reachable_od_count=len(by_od),
        reachable_origin_count=len({i for i, _ in by_od}),
    )
    validate_env(env)
    return env


def validate_env(env):
    """Check feasibility and indexing without solving the assignment."""
    if not np.allclose(env.Sigma @ env.p0, 1.0) or not np.allclose(env.Gamma @ env.pi0, 1.0):
        raise RuntimeError("Initial choice proportions are not normalized")
    v = env.q * env.p0
    x = env.Lambda @ v
    chi = (env.Gamma.T @ x) * env.pi0
    if not np.allclose(env.Sigma @ v, env.d) or not np.allclose(env.Gamma @ chi, x):
        raise RuntimeError("Passenger-flow conservation failed")
    if not np.allclose(env.OD_hourly.sum(), env.d.sum() * 3600):
        raise RuntimeError("OD unit conversion failed")
    if env.config.demand_mode == "fixed_origin_total":
        totals = env.OD_hourly.sum(axis=1)
        if not np.allclose(totals[totals > 0], env.config.origin_demand):
            raise RuntimeError("Origin-demand conservation failed")
    for mat in (env.Sigma, env.Lambda, env.Gamma, env.A, env.B, env.Xi):
        if not np.all(mat.data == 1):
            raise RuntimeError("A binary incidence matrix contains duplicate entries")
    M, N = env.frequency_matrices(env.f0)
    if not np.allclose(np.asarray(M.sum(axis=0)).ravel(), 1) or np.any(N.data <= 0):
        raise RuntimeError("Invalid frequency-share mapping")


def print_statistics(env):
    print("\n" + "=" * 60)
    for key, value in env.statistics().items():
        shown = f"{value:,.6g}" if isinstance(value, float) else f"{value:,}" if isinstance(value, int) else value
        print(f"{key:<34} {shown}")
    print("=" * 60)
    print("Demand in assignment:", env.d.sum(), "pax/s")
    print("Algorithm trial settings:", env.algorithm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", default=NETWORK, choices=[*NETWORK_CONFIG, "all"])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    selected = NETWORK_CONFIG if args.network == "all" else (args.network,)
    for name in selected:
        env = construct_env(name, args.seed, args.data_dir)
        print_statistics(env)
