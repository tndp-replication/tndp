"""Frequency-dependent cost mappings (Eqs. 6–8, 11, 30)."""
import numpy as np
from scipy import sparse

from .ops import group_sum, group_cost_gaps

class FrequencyCosts:
    """Differentiable strategy costs for a fixed frequency tensor.

    Strategy members receive first-arrival shares proportional to frequency.
    Boarding and onboard incidence maps aggregate segment flows before the
    congestion and crowding costs are mapped back to strategies.
    """
    def __init__(self, data, f):
        self.data = data
        self.cost = data['cost']
        self.K = data['n_strategy']
        self.E = data['n_segment']
        self.S = data['n_section']
        self.ms = data['member_strategy']
        self.bs = data['boarding_segment']
        self.os = data['onboard_segment']
        self.om = data['onboard_member']
        self.ok = self.ms[self.om]
        self.ss = data['strategy_section']

        raw = f[data['member_line']]
        frequency_sum = group_sum(raw, self.ms, self.K)
        self.weight = raw / frequency_sum[self.ms]
        self.onboard_weight = self.weight[self.om]
        self.segment_f = f[data['segment_line']]
        self.base = (
            self.cost.omega / frequency_sum
            + group_sum(self.onboard_weight * data['t'][self.os], self.ok, self.K)
        )

    def strategy_cost(self, x, pi):
        """Map section demand x (pax/s) and strategy shares pi to costs (s)."""
        c = self.cost
        chi = x[self.ss] * pi
        member_flow = self.weight * chi[self.ms]
        vb = group_sum(member_flow, self.bs, self.E)
        vo = group_sum(member_flow[self.om], self.os, self.E)
        # Divide flow rates by service frequency to obtain load per vehicle.
        b = vb / self.segment_f
        o = vo / self.segment_f
        g = c.tau_b * b * (1.0 + c.alpha_b * (b / c.B0).pow(c.beta_b))
        h = self.data['t'] * c.alpha_o * (o / c.C0).pow(c.beta_o)
        return (
            self.base
            + group_sum(self.weight * g[self.bs], self.ms, self.K)
            + group_sum(self.onboard_weight * h[self.os], self.ok, self.K)
        )

    def section_cost_and_residual(self, pi, psi):
        # Equivalent to u_s - min(psi_k) since sum(pi_k)=1. Computing
        # the weighted cost differences avoids subtractive cancellation.
        minimum, gaps = group_cost_gaps(pi, psi, self.ss, self.S)
        return minimum + gaps, gaps.max()


def _sparse_frequency_matrices(env, f):
    """Build the common float64 sparse boarding/onboard maps."""
    return tuple(sparse.csr_matrix(m, dtype=np.float64)
                 for m in env.frequency_matrices(f))


def _sparse_congestion_costs(c, t, b, o):
    """Equation (30), for the existing float64 CPU backends."""
    g = c.tau_b * b * (1.0 + c.alpha_b * (b / c.B0) ** c.beta_b)
    h = t * c.alpha_o * (o / c.C0) ** c.beta_o
    return g, h


# Sparse float64 backend for the unified convex program.
class FixedFrequencyModel:
    """Exact potential and its strategy-flow gradient at a fixed f.

    Let b = M chi / f_e and o = N chi / f_e (pax/vehicle). Then the
    integral terms are f_e times the primitives of the load-cost functions.
    This algebraic change of variables is exact, not a model approximation.
    """
    def __init__(self, env, f):
        self.env = env
        self.f = f
        self.M, self.N = _sparse_frequency_matrices(env, f)
        self.fe = f[env.segment_line]
        self.t = np.asarray(env.t, dtype=np.float64)
        self.cfg = c = env.cost
        self.a = np.asarray(self.N.T @ self.t).ravel() + c.omega / np.asarray(env.A.T @ f).ravel()
        # Coefficients of the quadratic and power terms in load space.
        self.cb2 = self.fe * c.tau_b / 2
        self.cbpow = self.fe * c.tau_b * c.alpha_b / ((c.beta_b + 2) * c.B0 ** c.beta_b)
        self.copow = self.fe * self.t * c.alpha_o / ((c.beta_o + 1) * c.C0 ** c.beta_o)
        self.pb = c.beta_b + 2
        self.po = c.beta_o + 1

    def evaluate(self, chi):
        """Return potential, strategy costs, boarding and onboard flows."""
        vb = np.asarray(self.M @ chi).ravel()
        vo = np.asarray(self.N @ chi).ravel()
        b, o = vb / self.fe, vo / self.fe
        c = self.cfg
        g, h = _sparse_congestion_costs(c, self.t, b, o)
        psi = self.a + np.asarray(self.M.T @ g).ravel() + np.asarray(self.N.T @ h).ravel()
        potential = float(self.a @ chi + self.cb2 @ (b ** 2)
                          + self.cbpow @ (b ** self.pb) + self.copow @ (o ** self.po))
        return potential, psi, vb, vo


class DoubleProjectionCosts:
    """Sparse DP costs; CSR transpose products and diagnostic-only potential."""
    def __init__(self, env, f):
        self.env = env
        self.f = np.asarray(f, dtype=float).copy()
        if self.f.shape != (env.n_line,) or not np.isfinite(self.f).all() or np.any(self.f <= 0):
            raise ValueError('Expected positive frequencies (veh/s), one per line.')
        self.M, self.N = _sparse_frequency_matrices(env, self.f)
        self.MT, self.NT = self.M.T.tocsr(), self.N.T.tocsr()
        self.fe = self.f[env.segment_line]
        self.t = np.asarray(env.t, dtype=float)
        self.cfg = env.cost
        self.base = self.NT @ self.t + self.cfg.omega / (env.A.T @ self.f)

    def evaluate(self, chi):
        """chi: pax/s; return strategy costs (s), boarding/onboard flows (pax/s)."""
        vb, vo = self.M @ chi, self.N @ chi
        b, o = vb / self.fe, vo / self.fe
        c = self.cfg
        g, h = _sparse_congestion_costs(c, self.t, b, o)
        psi = self.base + self.MT @ g + self.NT @ h
        if not np.isfinite(psi).all():
            raise FloatingPointError('Nonfinite strategy costs.')
        return psi, vb, vo

    def potential(self, chi, vb, vo):
        """Diagnostic only: not minimized by this implementation."""
        c = self.cfg
        b, o = vb / self.fe, vo / self.fe
        return float(self.base @ chi + np.sum(self.fe * c.tau_b * (
            b*b/2 + c.alpha_b * b**(c.beta_b+2)/((c.beta_b+2)*c.B0**c.beta_b)))
            + np.sum(self.fe*self.t*c.alpha_o*o**(c.beta_o+1)/((c.beta_o+1)*c.C0**c.beta_o)))
