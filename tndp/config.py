"""Network, demand, cost and numerical configuration for TNDP experiments."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from pathlib import Path
import math

import numpy as np

NETWORK = "SiouxFalls"                     # "toy", "SiouxFalls", "Singapore"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RANDOM_SEED = 1
DEVICE = "auto"                     # "auto", "cpu", "cuda", "cuda:0", ...
FLOAT_DTYPE = "float32"             # "float64" for high-accuracy reference tests


@dataclass(frozen=True)
class NetworkConfig:
    max_sections: int
    demand_mode: str
    od_demand: tuple[tuple[int, int, float], ...] = ()
    demand_min: int = 10             # inclusive, pax/h (random_od)
    demand_max: int = 50             # inclusive, pax/h (random_od)
    origin_demand: float = 300.0     # pax/h per reachable origin


NETWORK_CONFIG = {
    "toy": NetworkConfig(
        max_sections=2, demand_mode="explicit",
        od_demand=((1, 2, 500.0), (2, 3, 300.0), (1, 3, 400.0)),
    ),
    "SiouxFalls": NetworkConfig(
        max_sections=3, demand_mode="random_od",
        demand_min=5, demand_max=15,
    ),
    "Singapore": NetworkConfig(
        max_sections=4, demand_mode="fixed_origin_total",
        origin_demand=300.0,
    ),
}


@dataclass(frozen=True)
class CostConfig:
    # Design objective, per second when d is in pax/s and f in veh/s.
    theta: float = 0.004              # $/s of passenger generalized time
    cost_per_meter: float = 0.003     # $/m per vehicle
    bus_speed: float = 8.0            # m/s; infer length from base time
    f_min: float = 1.0 / 900.0        # veh/s
    f_max: float = 1.0 / 60.0
    f_initial: float = 1.0 / 300.0
    # Eq. (7)/(8): waiting, boarding congestion, onboard crowding.
    omega: float = 1.0
    tau_b: float = 3.0                 # s/pax
    B0: float = 20.0                   # pax/vehicle, reference boarding load
    alpha_b: float = 0.5
    beta_b: float = 1.0
    C0: float = 80.0                   # pax/vehicle, reference onboard load
    alpha_o: float = 0.5
    beta_o: float = 2.0


COST_CONFIG = CostConfig()


@dataclass(frozen=True)
class AlgorithmConfig:
    # Defaults; network-specific paper settings are specified below.
    eta_U: float = 0.01
    eta_L: float = 0.01
    T_U: int = 5
    T_L: int = 50
    mu: float = 0.05
    epsilon1: float = 1e-3            # upper equilibrium gap
    epsilon2: float = 1e-5            # design change (veh/s)
    max_design_iterations: int = 2000
    gradient_clip_norm: float | None = None  # disabled unless explicitly chosen
    # Interfaces for high-accuracy reference assignment / diagnostics.
    reference_gap_tol: float = 1e-8    # dimensionless; use float64 for reference
    reference_lower_tol: float = 1e-6  # seconds (max section residual)
    reference_max_iterations: int = 10000
    error_control_epsilon0: float = 1.0  # seconds, delta_L^t <= eps0/(t+1)^power
    error_control_power: float = 3.0      # >2 for Theorem 2 sufficient condition
    finite_difference_step: float = 1e-6  # veh/s; check sensitivity in experiments


ALGORITHM_CONFIG = {
    "toy": AlgorithmConfig(eta_U=0.01, eta_L=0.01, T_U=20, T_L=20, mu=0.05),
    "SiouxFalls": AlgorithmConfig(eta_U=0.005, eta_L=0.05, T_U=1, T_L=20, mu=0.05),
    "Singapore": AlgorithmConfig(eta_U=0.005, eta_L=0.05, T_U=1, T_L=40, mu=0.05),
}


@dataclass(frozen=True)
class AssignmentToleranceConfig:
    """Standalone ILD tolerance-mode policy (seconds for tol_l)."""
    tol_u: float = 1e-3
    tol_l: float = 1.0
    max_t_u: int = 10000
    max_t_l: int = 10000
    time_limit_s: float | None = None


@dataclass(frozen=True)
class ConvexSolverConfig:
    """Numerical policy for the unified convex equilibrium solver.

    Defaults define the convex assignment benchmark. Use dataclasses.replace
    to select another solver or numerical profile. Each instance owns its
    option dictionaries. All flow tolerances are in pax/s and time tolerances
    in seconds unless otherwise specified.
    """

    # Solver backend and exact conic formulation.
    solver: str = "MOSEK"
    power_formulation: str = "power_cone"  # atoms / power_cone
    verbose: bool = True
    # Clarabel backend only.
    solver_options: dict = field(default_factory=lambda: {
        "tol_gap_abs": 1e-8,
        "tol_gap_rel": 1e-8,
        "tol_feas": 1e-8,
        "max_iter": 500,
    })
    # MOSEK backend only. The default thread count is inherited from MOSEK.
    mosek_params: dict = field(default_factory=lambda: {
        "MSK_DPAR_INTPNT_CO_TOL_REL_GAP": 1e-8,
        "MSK_DPAR_INTPNT_CO_TOL_PFEAS": 1e-8,
        "MSK_DPAR_INTPNT_CO_TOL_DFEAS": 1e-8,
        "MSK_DPAR_INTPNT_CO_TOL_MU_RED": 1e-8,
        "MSK_IPAR_INTPNT_MAX_ITERATIONS": 500,
        "MSK_DPAR_INTPNT_CO_TOL_NEAR_REL": 1.0,
        "MSK_IPAR_INTPNT_SOLVE_FORM": "MSK_SOLVE_DUAL",
    })
    mosek_accept_unknown: bool = False  # FD/ID may explicitly enable this.
    # SLSQP is an independent small-network cross-check only.
    slsqp_options: dict = field(default_factory=lambda: {
        "ftol": 1e-12, "maxiter": 1000, "disp": True,
    })
    slsqp_max_variables: int = 2000

    # Benchmark and reference acceptance (not backend solver tolerances).
    accuracy_mode: str = "benchmark"  # benchmark / reference
    tol_u: float = 1e-3
    tol_l: float = 1.0
    benchmark_flow_feas_tol: float = 1e-7
    reference_upper_gap: float = 1e-6
    reference_lower_active_gap_s: float = 1e-3
    reference_fw_rel_gap: float = 1e-7
    reference_feas_pax_s: float = 1e-8

    # Guarded recovery: these limit perturbations, not solver accuracy.
    recover_numerical_flows: bool = True
    recovery_max_raw_feas_pax_s: float = 1e-6
    recovery_max_projection_rel_l1: float = 1e-5
    recovery_max_wardrop_l1_pax_s: float = 1e-7
    recovery_max_wardrop_rounds: int = 5
    recovery_max_fw_rel_gap: float = 1e-6
    recovery_max_rel_potential_change: float = 1e-6

    # Numerical diagnostics only; no positive-flow cutoff is applied.
    active_section_threshold_pax_h: float = 1e-3
    negative_flow_tol_pax_s: float = 1e-8
    feasibility_warning_tol_pax_s: float = 1e-7


@dataclass(frozen=True)
class DPParameters:
    """Double-projection numerical parameters (flows pax/h, costs minutes)."""
    alpha: float = 5.0
    delta: float = 0.9
    xi: float = 0.8
    sigma_min: float = 0.2
    e_tol: float = 1e-3
    inner_iterations: int = 20
    max_iterations: int = 10000
    max_column_rounds: int = 1000
    time_limit_s: float | None = None
    tol_u: float | None = None
    tol_l: float | None = None
    max_backtracks: int = 60
    min_alpha: float = 1e-14
    print_every: int = 0

    def validate(self):
        if not (np.isfinite(self.alpha) and self.alpha > 0 and 0 < self.delta < 1
                and 0 < self.xi < 1 and self.sigma_min >= 0 and 0 <= self.e_tol < 1):
            raise ValueError('Invalid DP step size or equilibrium tolerance.')
        if min(self.inner_iterations, self.max_iterations, self.max_column_rounds,
               self.max_backtracks) < 1 or not 0 < self.min_alpha <= self.alpha:
            raise ValueError('Invalid iteration or backtracking settings.')
        if self.time_limit_s is not None and self.time_limit_s <= 0:
            raise ValueError('time_limit_s must be positive or None.')
        for tol in (self.tol_u, self.tol_l):
            if tol is not None and (not np.isfinite(tol) or tol <= 0):
                raise ValueError('Optional gap tolerances must be positive.')


@dataclass(frozen=True)
class SurrogateParameters:
    search_seed: int = 42
    n_initial: int | None = None
    n_candidates: int = 512
    n_local_starts: int = 6
    local_maxiter: int = 80
    perturb_scales: tuple = (0.02, 0.10, 0.25)
    value_weights: tuple = (0.3, 0.5, 0.8, 0.95)
    min_sample_distance: float = 1e-6

    def validate(self, dim):
        n = dim + 1 if self.n_initial is None else self.n_initial
        if not isinstance(n, (int, np.integer)) or n < dim+1:
            raise ValueError('Cubic RBF with linear tail requires >= d+1 initial points.')
        if min(self.n_candidates, self.n_local_starts, self.local_maxiter) < 1:
            raise ValueError('Candidate and local-search sizes must be positive.')
        if not self.perturb_scales or not all(np.isfinite(s) and s > 0 for s in self.perturb_scales):
            raise ValueError('Invalid perturbation scales.')
        if not self.value_weights or not all(0 <= w <= 1 for w in self.value_weights):
            raise ValueError('Invalid acquisition weights.')
        if not 0 < self.min_sample_distance < 0.1:
            raise ValueError('Invalid minimum sample distance.')
        return int(n)


@dataclass(frozen=True)
class ImplicitGradientConfig:
    """Active-face selection and validation; defaults match the gradient experiment."""
    feas_tol: float = 1e-8
    upper_gap_tol: float = 5e-5
    active_lower_gap_tol: float = 0.25
    fw_rel_gap_tol: float = 5e-6
    mosek_attempts: tuple = (
        ('power_cone', 'MSK_SOLVE_DUAL'),
        ('power_cone', 'MSK_SOLVE_PRIMAL'),
        ('atoms', 'MSK_SOLVE_DUAL'),
        ('atoms', 'MSK_SOLVE_PRIMAL'),
    )
    active_flow_candidates_pax_h: tuple = (1e-3, 1e-2, 5e-2)
    active_flow_pax_h: float = 1e-3
    check_support_stability: bool = True
    support_rel_tol: float = 0.02
    support_cos_tol: float = 0.999
    face_projection_rel_l1_tol: float = 1e-4
    active_path_cost_gap_s: float = 1.0
    active_strategy_cost_gap_s: float = 0.25
    weak_cost_gap_s: float = 0.01
    svd_rcond: float = 1e-9
    mixed_null_rel_tol: float = 1e-5
    mixed_null_abs_tol: float = 1e-4
    adjoint_rel_tol: float = 1e-6
    max_dense_elements: int = 20_000_000


# FD/ID reference profile: separate from the standalone convex benchmark.
IMPLICIT_SOLVER = "MOSEK"
IMPLICIT_SOLVER_TOL = 1e-8
IMPLICIT_RECOVERY_LIMITS = dict(
    RECOVERY_MAX_RAW_FEAS_PAX_S=1e-5,
    RECOVERY_MAX_PROJECTION_REL_L1=1e-4,
    RECOVERY_MAX_WARDROP_L1_PAX_S=1e-5,
    RECOVERY_MAX_WARDROP_ROUNDS=10,
    RECOVERY_MAX_FW_REL_GAP=5e-6,
    RECOVERY_MAX_REL_POTENTIAL_CHANGE=1e-5,
)


def reference_solver_config(solver=IMPLICIT_SOLVER, tol=IMPLICIT_SOLVER_TOL, *, base=None):
    """FD/ID reference profile with independent solver options."""
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('Solver tolerance must be positive and finite.')
    base = ConvexSolverConfig() if base is None else base
    cfg = replace(base, solver=solver.upper(), power_formulation='power_cone',
                  accuracy_mode='benchmark', verbose=False, tol_u=1e-3, tol_l=1.0,
                  recover_numerical_flows=True,
                  **{k.lower(): v for k, v in IMPLICIT_RECOVERY_LIMITS.items()})
    if cfg.solver == 'MOSEK':
        options = dict(cfg.mosek_params)
        for key in ('REL_GAP', 'PFEAS', 'DFEAS', 'MU_RED'):
            options['MSK_DPAR_INTPNT_CO_TOL_'+key] = tol
        options['MSK_DPAR_INTPNT_CO_TOL_NEAR_REL'] = 1.0
        options['MSK_IPAR_INTPNT_SOLVE_FORM'] = 'MSK_SOLVE_DUAL'
        return replace(cfg, mosek_params=options, mosek_accept_unknown=True)
    if cfg.solver == 'CLARABEL':
        return replace(cfg, solver_options={**cfg.solver_options,
                       'tol_gap_abs': tol, 'tol_gap_rel': tol, 'tol_feas': tol})
    if cfg.solver == 'SLSQP':
        return replace(cfg, slsqp_options={**cfg.slsqp_options, 'ftol': tol, 'disp': False})
    raise ValueError(f'Unsupported solver {solver}')


@dataclass(frozen=True)
class DesignParameters:
    eta_U: float
    eta_L: float
    T_U: int
    T_L: int
    mu: float
    epsilon1: float
    epsilon2: float
    max_design_iterations: int
    gradient_clip_norm: float | None = None
    checkpoint_lower: bool = False


def resolve_parameters(env, **overrides):
    """Read environment defaults; keyword overrides are useful for sensitivity."""
    a = env.algorithm
    values = {k: getattr(a, k) for k in (
        'eta_U', 'eta_L', 'T_U', 'T_L', 'mu', 'epsilon1', 'epsilon2',
        'max_design_iterations', 'gradient_clip_norm')}
    values['checkpoint_lower'] = False
    values.update({k: v for k, v in overrides.items() if v is not None})
    if values['gradient_clip_norm'] == 0:
        values['gradient_clip_norm'] = None
    cfg = DesignParameters(**values)
    for k in ('eta_U', 'eta_L', 'mu', 'epsilon1', 'epsilon2'):
        if not math.isfinite(getattr(cfg, k)) or getattr(cfg, k) <= 0:
            raise ValueError(f'{k} must be positive and finite')
    for k in ('T_U', 'T_L', 'max_design_iterations'):
        if not isinstance(getattr(cfg, k), (int, np.integer)) or getattr(cfg, k) < 1:
            raise ValueError(f'{k} must be a positive integer')
    if cfg.gradient_clip_norm is not None and (not math.isfinite(cfg.gradient_clip_norm) or cfg.gradient_clip_norm <= 0):
        raise ValueError('gradient_clip_norm must be positive or disabled')
    return cfg


@dataclass(frozen=True)
class EquilibriumEvaluationConfig:
    """Ex-post evaluation policy for comparison and robustness."""
    solver: str = 'MOSEK'
    tol: float = 1e-8
    feas_tol: float = 1e-8
    upper_gap_tol: float = 5e-5
    active_lower_gap_tol: float = 0.25
    fw_rel_gap_tol: float = 5e-6
    near_rel: tuple = (1., 10., 100.)
    last_solver_tol: float = 1e-7
    clarabel_fallback: bool = True
