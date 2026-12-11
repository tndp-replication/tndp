"""Expanded-path double-projection assignment (Tian et al., 2021).

The numerical implementation uses the shared network and cost model, but
never invokes ILD or a convex optimizer. Internal DP flows are pax/h and
costs are minutes; input frequencies and returned flows/costs retain the
original veh/s, pax/s, seconds convention.
"""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy import sparse

from .config import DPParameters
from .costs import DoubleProjectionCosts as FrequencyCosts


def grouped_min(x, groups, n):
    out = np.full(n, np.inf)
    np.minimum.at(out, groups, x)
    return out


def grouped_argmin(x, groups, n):
    """Deterministic minimum; break exact ties by original index."""
    m = grouped_min(x, groups, n)
    ids = np.arange(len(x), dtype=np.int64)
    best = np.full(n, len(x), dtype=np.int64)
    np.minimum.at(best, groups, np.where(x == m[groups], ids, len(x)))
    if np.any(best == len(x)):
        raise ValueError('Empty group or nonfinite costs.')
    return m, best


class SimplexProjector:
    """Euclidean projection onto the product of OD flow simplexes.

    Sorting/threshold algorithm, mathematically equivalent to the iterative
    linear projection in Tian et al. Groups need not be contiguous.
    """
    def __init__(self, od, demand):
        self.od = np.asarray(od, dtype=np.int64)
        self.demand = np.asarray(demand, dtype=float)
        self.W = len(demand)
        self.count = np.bincount(self.od, minlength=self.W)
        if np.any(self.count == 0) or np.any(self.demand <= 0):
            raise ValueError('Each positive-demand OD needs a column.')
        self.start = np.cumsum(self.count) - self.count
        self.rank = np.arange(len(od)) - np.repeat(self.start, self.count) + 1

    def __call__(self, x):
        # A common shift within each simplex does not affect its projection.
        xmax = np.full(self.W, -np.inf)
        np.maximum.at(xmax, self.od, x)
        x = x - xmax[self.od]
        order = np.lexsort((-x, self.od))
        group = self.od[order]
        u = x[order]
        # Ignore entries too far below the maximum to receive any flow.
        # This also limits cumulative-sum cancellation for huge costs.
        u = np.maximum(u, -2.0 * self.demand[group])
        prefix = np.cumsum(u)
        before = np.zeros(self.W)
        before[1:] = prefix[self.start[1:] - 1]
        local_sum = prefix - before[group]
        thresholds = (local_sum - self.demand[group]) / self.rank
        active = u > thresholds
        last = np.full(self.W, -1, dtype=np.int64)
        np.maximum.at(last, group, np.where(active, np.arange(len(u)), -1))
        if np.any(last < 0):
            raise FloatingPointError('Simplex projection failed.')
        v = np.maximum(x - thresholds[last][self.od], 0.0)
        # Correct only floating-point summation error, not the projection rule.
        sums = np.bincount(self.od, weights=v, minlength=self.W)
        if np.any(sums <= 0) or np.any(np.abs(sums-self.demand) > 1e-7 * np.maximum(1., self.demand)):
            raise FloatingPointError('Excessive simplex projection residual.')
        return v * (self.demand / sums)[self.od]


class ExpandedColumns:
    """Sparse strategy incidence for generated expanded paths only."""
    def __init__(self, problem):
        self.problem = problem
        self.keys = set()
        self.physical = []
        self.strategies = []
        self.od_list = []

    def add_shortest(self, path_ids, cheapest_strategy):
        added = 0
        for r in path_ids:
            r = int(r)
            ks = tuple(int(cheapest_strategy[s]) for s in self.problem.env.paths[r])
            key = (r, ks)
            if key not in self.keys:
                self.keys.add(key)
                self.physical.append(r)
                self.strategies.append(ks)
                self.od_list.append(int(self.problem.od[r]))
                added += 1
        if added:
            self.rebuild()
        return added

    def rebuild(self):
        self.od = np.asarray(self.od_list, dtype=np.int64)
        self.path = np.asarray(self.physical, dtype=np.int64)
        lengths = np.asarray([len(ks) for ks in self.strategies], dtype=np.int64)
        cols = np.repeat(np.arange(len(lengths)), lengths)
        rows = np.fromiter((k for ks in self.strategies for k in ks), dtype=np.int64)
        self.D = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                   shape=(self.problem.env.n_strategy, len(lengths)))
        self.DT = self.D.T.tocsr()
        self.project = SimplexProjector(self.od, self.problem.demand_h)

    def __len__(self):
        return len(self.physical)


class DoubleProjectionProblem:
    """Reusable network preprocessing; solve(f) starts a fresh AON assignment."""
    def __init__(self, env):
        self.env = env
        self.od = np.asarray(env.path_od, dtype=np.int64)
        self.sec = np.asarray(env.strategy_section, dtype=np.int64)
        self.LT = env.Lambda.T.tocsr()
        self.demand_h = np.asarray(env.d, dtype=float) * 3600.0
        self.W = env.n_OD
        if self.W == 0 or np.any(self.demand_h <= 0):
            raise ValueError('Expected positive-demand ODs.')

    def shortest(self, psi):
        """Exact pricing over the common physical-path set, not all walks."""
        u, k = grouped_argmin(psi, self.sec, self.env.n_section)
        c = self.LT @ u
        m, r = grouped_argmin(c, self.od, self.W)
        return u, k, c, m, r

    def excess_fraction(self, v_h, costs_min, od, mincost_min, sigma_min):
        # mincost_min is over ALL allowed expanded paths in the global check.
        bad = costs_min - mincost_min[od] > sigma_min
        shares = np.bincount(od, weights=v_h * bad, minlength=self.W) / self.demand_h
        return float(shares.max(initial=0.0))

    def diagnostics(self, columns, v_h, model, psi, vb, vo, shortest, params):
        env = self.env
        u, k, cmin, od_min, _ = shortest
        chi = columns.D @ (v_h / 3600.0)
        v = np.bincount(columns.path, weights=v_h/3600.0, minlength=env.n_path)
        x = env.Lambda @ v
        chi_sum = env.Gamma @ chi
        pi = np.divide(chi, chi_sum[self.sec], out=np.zeros_like(chi), where=chi_sum[self.sec]>0)
        pi[k[chi_sum == 0]] = 1.0
        lower = np.bincount(self.sec, weights=pi*(psi-u[self.sec]), minlength=env.n_section)
        uw = u + lower
        cw = self.LT @ uw
        p = v / env.q
        cwm = grouped_min(cw, self.od, self.W)
        du = float(p @ (cw-cwm[self.od]) / max(float(p @ cw), np.finfo(float).tiny))
        du_min = float(p @ (cmin-od_min[self.od]) / max(float(p @ cmin), np.finfo(float).tiny))
        dl = float(lower[chi_sum>0].max(initial=0.0))
        e = self.excess_fraction(v_h, (columns.DT @ psi)/60., columns.od, od_min/60., params.sigma_min)
        tt = float(chi @ psi)
        P = model.potential(chi, vb, vo)
        fw = tt - float(env.d @ od_min)
        pc, oc = env.cost.theta * tt, float(env.kappa @ model.f)
        feas_od = float(np.max(np.abs(env.Sigma @ v-env.d)))
        feas_s = float(np.max(np.abs(x-chi_sum)))
        info = dict(e=e, delta_U=du, delta_U_minimum=du_min, delta_L=dl,
                    potential_function_value=P, potential=P, fw_gap=fw,
                    fw_gap_relative=fw/max(abs(P), np.finfo(float).tiny),
                    total_generalized_travel_cost=tt, passenger_cost_per_s=pc,
                    operating_cost_per_s=oc, objective_per_s=pc+oc,
                    objective_per_hour=3600*(pc+oc), passenger_cost_per_hour=3600*pc,
                    operating_cost_per_hour=3600*oc,
                    max_OD_flow_error_pax_s=feas_od, max_section_flow_error_pax_s=feas_s,
                    benchmark_check_passed=bool(du<1e-3 and dl<1 and max(feas_od,feas_s)<1e-8))
        return dict(v=v, chi=chi, x=x, p=p, pi=pi, psi=psi, vb=vb, vo=vo,
                    c=cmin, c_weighted=cw, u=u, u_weighted=uw, lower_gap=lower, info=info)

    def solve(self, f, params=None, *, store_history=False, time_limit_s=None):
        """Evaluate a design without convex optimization or ILD.

        Returns arrays, expanded columns, and result['info'] (including
        converged/stop_reason and assignment_wall_s). No nonconverged result
        is silently declared an equilibrium. Budget is checked between updates.
        """
        params = DPParameters() if params is None else params
        if time_limit_s is not None:
            params = replace(params, time_limit_s=time_limit_s)
        params.validate()
        start = perf_counter()
        deadline = np.inf if params.time_limit_s is None else start+params.time_limit_s
        model = FrequencyCosts(self.env, f)
        columns = ExpandedColumns(self)
        calls = 0
        def eval_cost(v_h):
            nonlocal calls
            calls += 1
            return model.evaluate(columns.D @ (v_h / 3600.0))
        # AON using unloaded costs: one shortest expanded path per OD.
        empty_psi, _, _ = model.evaluate(np.zeros(self.env.n_strategy))
        calls += 1
        _, best_k, _, _, best_r = self.shortest(empty_psi)
        columns.add_shortest(best_r, best_k)
        v_h = self.demand_h[columns.od].copy()
        psi, vb, vo = eval_cost(v_h)
        updates = rounds = backtracks = 0
        alpha = params.alpha
        history = []
        reason = 'max_column_rounds'
        # Global pricing and stopping check after every restricted DP batch.
        while True:
            shortest = self.shortest(psi)
            result = self.diagnostics(columns, v_h, model, psi, vb, vo, shortest, params)
            info = result['info']
            ok = (info['e'] <= params.e_tol and
                  (params.tol_u is None or info['delta_U'] < params.tol_u) and
                  (params.tol_l is None or info['delta_L'] < params.tol_l) and
                  max(info['max_OD_flow_error_pax_s'],info['max_section_flow_error_pax_s']) < 1e-8)
            if store_history:
                history.append(dict(column_round=rounds, iteration=updates, n_expanded_paths=len(columns),
                                    alpha=alpha, time_s=perf_counter()-start, **info))
            if params.print_every and rounds % params.print_every == 0:
                print(f'[{self.env.network}] round={rounds} DP={updates} columns={len(columns)} '
                      f'e={info["e"]:.4g} du={info["delta_U"]:.3g} dl={info["delta_L"]:.3g} '
                      f'J={info["objective_per_hour"]:.4f}', flush=True)
            if ok:
                reason = 'converged'; break
            if perf_counter() >= deadline:
                reason = 'time_limit'; break
            if updates >= params.max_iterations:
                reason = 'max_iterations'; break
            if rounds >= params.max_column_rounds:
                reason = 'max_column_rounds'; break
            _, best_k, _, _, best_r = shortest
            added = columns.add_shortest(best_r, best_k)
            if added:
                v_h = np.pad(v_h, (0, added))
            rounds += 1
            # Algorithm 1 starts DP at alpha0 in each outer iteration.
            alpha = params.alpha
            c0 = (columns.DT @ psi) / 60.0
            stalled = False
            for _ in range(min(params.inner_iterations, params.max_iterations-updates)):
                if perf_counter() >= deadline:
                    break
                # Center by OD for numerical stability; Euclidean projection unchanged.
                base = grouped_min(c0, columns.od, self.W)
                c0_center = c0 - base[columns.od]
                accepted = False
                for _bt in range(params.max_backtracks):
                    if perf_counter() >= deadline:
                        break
                    pred = columns.project(v_h-alpha*c0_center)
                    dx = float(np.linalg.norm(pred-v_h))
                    if dx <= 1e-13 * max(1.0, float(np.linalg.norm(v_h))):
                        stalled = True; break
                    pred_psi, _, _ = eval_cost(pred)
                    cp = (columns.DT @ pred_psi)/60.0
                    dc = float(np.linalg.norm(c0-cp))
                    if alpha*dc <= params.delta*dx:
                        accepted = True; break
                    backtracks += 1
                    alpha = min(params.xi*alpha, params.delta*dx/dc)
                    if alpha < params.min_alpha:
                        stalled = True; break
                if not accepted:
                    stalled = True
                    break
                # Correction uses the ORIGINAL flow, not the prediction point.
                cp_center = cp - grouped_min(cp, columns.od, self.W)[columns.od]
                v_h = columns.project(v_h-alpha*cp_center)
                psi, vb, vo = eval_cost(v_h)
                c0 = (columns.DT @ psi)/60.0
                updates += 1
                # Return to global pricing if restricted paths are near equilibrium.
                # With additional gap criteria, do not stop the batch solely on e.
                if params.tol_u is None and params.tol_l is None:
                    restricted_min = grouped_min(c0, columns.od, self.W)
                    if self.excess_fraction(v_h, c0, columns.od, restricted_min, params.sigma_min) <= params.e_tol:
                        break
            # Next round re-evaluates the entire path set, even when no new
            # column was added. If a zero projection persists and no column
            # is available, the independent final check will report failure.
            if stalled and perf_counter() < deadline:
                nxt = self.shortest(psi)
                if all((int(r), tuple(int(nxt[1][s]) for s in self.env.paths[int(r)])) in columns.keys for r in nxt[4]):
                    shortest = nxt
                    result = self.diagnostics(columns, v_h, model, psi, vb, vo, shortest, params)
                    info = result['info']
                    ok = (info['e'] <= params.e_tol and
                          (params.tol_u is None or info['delta_U'] < params.tol_u) and
                          (params.tol_l is None or info['delta_L'] < params.tol_l) and
                          max(info['max_OD_flow_error_pax_s'],info['max_section_flow_error_pax_s']) < 1e-8)
                    reason = 'converged' if ok else 'projection_stalled'
                    break
        result['info'].update(converged=reason=='converged', stop_reason=reason,
                              n_expanded_paths=len(columns), column_rounds=rounds,
                              dp_iterations=updates, cost_evaluations=calls, backtracks=backtracks,
                              final_alpha=alpha, alpha_initial=params.alpha, delta=params.delta, xi=params.xi,
                              sigma_min=params.sigma_min, e_tol=params.e_tol, tol_U=params.tol_u, tol_L=params.tol_l,
                              assignment_wall_s=perf_counter()-start)
        result.update(f=model.f.copy(), expanded_path=columns.path.copy(),
                      expanded_od=columns.od.copy(), expanded_strategies=tuple(columns.strategies),
                      expanded_flow=v_h/3600., expanded_cost=columns.DT @ psi,
                      history=history)
        return result


def solve_assignment(env, f, params=None, *, problem=None, store_history=False, time_limit_s=None):
    """Convenient public interface for surrogate_optimization.py."""
    problem = DoubleProjectionProblem(env) if problem is None else problem
    if problem.env is not env:
        raise ValueError('Reusable problem must correspond to the supplied environment.')
    return problem.solve(f, params, store_history=store_history, time_limit_s=time_limit_s)
