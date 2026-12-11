"""Sequential RBF surrogate frequency search (SO-DP).

Every objective sample is evaluated by double projection. The search uses
anchored Latin hypercube sampling, a cubic RBF with affine tail and a
value-distance acquisition rule.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.linalg import solve, LinAlgWarning
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from .config import DPParameters, SurrogateParameters
from .double_projection import DoubleProjectionProblem

SEARCH_SEED = SurrogateParameters().search_seed


def default_dp_parameters():
    """DP parameters used for surrogate objective evaluations."""
    return DPParameters()


def anchored_lhs(n, x0, rng):
    """Latin hypercube including the shared initial point exactly.

    Reserve the stratum occupied by x0 in each coordinate. Reject designs
    whose linear polynomial matrix is rank-deficient.
    """
    d = len(x0)
    for _ in range(100):
        X = np.empty((n, d)); X[0] = x0
        for j in range(d):
            reserved = min(n-1, int(np.floor(n*x0[j])))
            strata = np.delete(np.arange(n), reserved)
            X[1:,j] = (rng.permutation(strata)+rng.random(n-1))/n
        if np.linalg.matrix_rank(np.column_stack((np.ones(n), X))) == d+1:
            return X
    raise RuntimeError('Could not construct a full-rank anchored LHS.')


class CubicRBF:
    """Exact cubic RBF interpolation with affine tail in normalized space."""
    def __init__(self, X, y):
        self.X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = self.X.shape
        P = np.column_stack((np.ones(n), self.X))
        if n < d+1 or np.linalg.matrix_rank(P) < d+1:
            raise np.linalg.LinAlgError('RBF affine tail is rank deficient.')
        self.offset = float(np.mean(y))
        self.scale = max(float(np.ptp(y)), 1e-12)
        ys = (y-self.offset)/self.scale
        A = np.block([[cdist(self.X,self.X)**3, P],
                      [P.T, np.zeros((d+1,d+1))]])
        with warnings.catch_warnings():
            warnings.simplefilter('error', LinAlgWarning)
            sol = solve(A, np.r_[ys, np.zeros(d+1)], assume_a='sym')
        if not np.isfinite(sol).all():
            raise np.linalg.LinAlgError('Nonfinite RBF coefficients.')
        self.weights, self.tail = sol[:n], sol[n:]
        err = np.max(np.abs(self.predict_scaled(self.X)-ys))
        if err > 1e-6:
            raise np.linalg.LinAlgError(f'RBF interpolation residual {err:g}')

    def predict_scaled(self, X):
        X = np.atleast_2d(X)
        return cdist(X,self.X)**3 @ self.weights + self.tail[0] + X @ self.tail[1:]

    def predict(self, X):
        return self.offset + self.scale*self.predict_scaled(X)

    def value_grad(self, x):
        diff = x-self.X
        r = np.linalg.norm(diff,axis=1)
        val = (r**3) @ self.weights + self.tail[0] + x @ self.tail[1:]
        grad = 3*(self.weights*r) @ diff + self.tail[1:]
        return float(val), grad


def scale01(a):
    a = np.asarray(a, dtype=float)
    span = float(np.ptp(a))
    return (a-a.min())/span if span > 1e-14 else np.zeros_like(a)


class SurrogateOptimizer:
    """Stateful sequential optimizer, suitable for algorithm_comparison.py.

    Instantiate with the shared env and f0. step(time_limit_s=remaining)
    performs at most one objective evaluation. The returned incumbent is
    the best completed, accepted DP sample, never a surrogate prediction.
    cumulative_time_s includes one-time search/DP setup, all failed attempts,
    RBF search and DP, but not file writing or progress messages.
    """
    def __init__(self, env, f0=None, params=None, dp_params=None):
        start = perf_counter()
        self.env = env
        self.params = SurrogateParameters() if params is None else params
        self.dp_params = default_dp_parameters() if dp_params is None else dp_params
        self.dp_params.validate()
        self.lo = np.asarray(env.f_min,dtype=float).copy()
        self.hi = np.asarray(env.f_max,dtype=float).copy()
        f = np.asarray(env.f0 if f0 is None else f0,dtype=float).copy()
        if (f.shape != (env.n_line,) or not np.isfinite(f).all() or
                np.any(self.lo<=0) or np.any(self.hi<self.lo) or
                np.any(f<self.lo-1e-9) or np.any(f>self.hi+1e-9)):
            raise ValueError('Invalid initial design or bounds.')
        self.f0 = np.clip(f,self.lo,self.hi)
        self.free = self.hi > self.lo
        self.dim = int(self.free.sum())
        self.span = (self.hi-self.lo)[self.free]
        self.n_initial = self.params.validate(self.dim)
        self.rng = np.random.default_rng(self.params.search_seed)
        self.initial = anchored_lhs(self.n_initial,self.normalize(self.f0),self.rng)
        self.problem = DoubleProjectionProblem(env)
        self.attempted = []
        self.samples = []
        self.values = []
        self.evaluations = []
        self.history = []
        self.incumbent = None
        self.incumbent_eval = None
        self.incumbent_f = None
        self.incumbent_x = None
        self.incumbent_objective = math.inf
        self.incumbent_time_s = None
        self.cumulative_time_s = perf_counter()-start
        self.setup_time_s = self.cumulative_time_s
        self.stop_reason = None

    def normalize(self,f):
        return np.clip((np.asarray(f)[self.free]-self.lo[self.free])/self.span,0,1)

    def denormalize(self,x):
        f = self.lo.copy(); f[self.free] += self.span*np.asarray(x)
        return f

    def _distance(self, X):
        if not self.attempted:
            return np.full(len(X),np.inf)
        return cdist(X,np.asarray(self.attempted)).min(axis=1)

    def _maximin(self):
        X = self.rng.random((self.params.n_candidates,self.dim))
        ds = self._distance(X)
        i = int(np.argmax(ds))
        if ds[i] <= self.params.min_sample_distance:
            return None
        return X[i].copy()

    def _select(self, deadline):
        i = len(self.attempted)
        if i < len(self.initial):
            return self.initial[i].copy(), 'initial' if i==0 else 'lhs', math.nan, ''
        if self.dim == 0:
            return None, 'fixed_design', math.nan, ''
        X = np.asarray(self.samples).reshape(-1,self.dim)
        y = np.asarray(self.values)
        if len(y) < self.n_initial or np.linalg.matrix_rank(np.column_stack((np.ones(len(X)),X))) < self.dim+1:
            return self._maximin(), 'initial_replacement', math.nan, ''
        try:
            rbf = CubicRBF(X,y)
        except (np.linalg.LinAlgError, LinAlgWarning, ValueError) as exc:
            # Do not pretend that a failed fit produced an RBF candidate.
            return self._maximin(), 'rbf_fit_fallback', math.nan, str(exc)
        # Find a bounded approximate minimizer of the RBF using multistart.
        # All starts/candidates are cheap surrogate evaluations, not DP.
        glob = self.rng.random((self.params.n_candidates,self.dim))
        glob_values = rbf.predict_scaled(glob)
        best_x = X[int(np.argmin(y))].copy()
        order = np.argsort(glob_values)
        starts = np.vstack((best_x,glob[order[:max(1,self.params.n_local_starts-1)]]))[:self.params.n_local_starts]
        xstar = glob[order[0]].copy(); valstar = float(glob_values[order[0]])
        for x in starts:
            if perf_counter() >= deadline:
                break
            def fun(z):
                if perf_counter() >= deadline:
                    raise TimeoutError('RBF candidate search exhausted budget.')
                return rbf.value_grad(z)
            try:
                sol = minimize(fun,x,jac=True,method='L-BFGS-B',bounds=[(0.,1.)]*self.dim,
                               options={'maxiter':self.params.local_maxiter,'ftol':1e-10})
            except TimeoutError:
                break
            if np.isfinite(sol.fun) and np.isfinite(sol.x).all() and sol.fun < valstar:
                xstar = np.clip(sol.x,0,1); valstar=float(sol.fun)
        # Perturb the surrogate minimizer and best evaluated design. Include
        # global samples for exploration. Random-coordinate perturbations
        # avoid changing every frequency simultaneously in high dimension.
        blocks = [glob,xstar[None,:],best_x[None,:]]
        count = max(1,self.params.n_candidates//(2*len(self.params.perturb_scales)))
        for center in (xstar,best_x):
            for s in self.params.perturb_scales:
                noise = self.rng.normal(0,s,(count,self.dim))
                mask = self.rng.random((count,self.dim)) < min(1.,10/self.dim)
                mask[np.arange(count),self.rng.integers(0,self.dim,count)] = True
                blocks.append(np.clip(center+noise*mask,0,1))
        candidates = np.vstack(blocks)
        distance = self._distance(candidates)
        keep = distance > self.params.min_sample_distance
        candidates, distance = candidates[keep], distance[keep]
        if not len(candidates):
            return self._maximin(), 'duplicate_fallback', math.nan, ''
        pred = rbf.predict_scaled(candidates)
        w = self.params.value_weights[(i-self.n_initial)%len(self.params.value_weights)]
        score = w*scale01(pred)+(1-w)*(1-scale01(distance))
        j = int(np.argmin(score))
        return candidates[j].copy(),'rbf',float(rbf.offset+rbf.scale*pred[j]),''

    def _freq_columns(self,f,prefix='f'):
        return {f'{prefix}_{int(l)}_veh_h':float(v)*3600 for l,v in zip(self.env.line_ids,f)}

    def step(self, *, time_limit_s=None):
        """One sequential sample; time_limit_s is remaining time, not total.

        Returns a dict with evaluation row, incumbent history row, accepted
        assignment (if any) and current incumbent f. A candidate completed
        beyond the supplied deadline is logged but excluded from samples and
        incumbent. A DP failure is not convergence and does not stop search.
        """
        if self.stop_reason is not None:
            return None
        if time_limit_s is not None and (not np.isfinite(time_limit_s) or time_limit_s<=0):
            self.stop_reason='time_limit'; return None
        start=perf_counter()
        deadline=math.inf if time_limit_s is None else start+time_limit_s
        x, phase, predicted, search_error = self._select(deadline)
        search_time=perf_counter()-start
        if x is None or perf_counter()>=deadline:
            self.cumulative_time_s += perf_counter()-start
            self.stop_reason='search_exhausted' if x is None else 'time_limit'
            return None
        f = self.denormalize(x)
        index=len(self.attempted)
        self.attempted.append(x.copy())
        remaining = deadline-perf_counter()
        dp_cap = self.dp_params.time_limit_s
        if np.isfinite(remaining):
            dp_cap = remaining if dp_cap is None else min(dp_cap,remaining)
        result=None; info={}; error=''
        dp_start=perf_counter()
        try:
            if dp_cap is not None and dp_cap<=0:
                info={'converged':False,'stop_reason':'time_limit'}
            else:
                result=self.problem.solve(f,replace(self.dp_params,time_limit_s=dp_cap),store_history=False)
                info=dict(result['info'])
        except (FloatingPointError, np.linalg.LinAlgError, RuntimeError) as exc:
            error=f'{type(exc).__name__}: {exc}'
            info={'converged':False,'stop_reason':'assignment_error'}
        dp_time=perf_counter()-dp_start
        J=float(info.get('objective_per_hour',math.nan))
        # A converged DP sample must be feasible and finite. Do not train RBF
        # on an incomplete assignment or use it to replace an incumbent.
        assignment_ok=(bool(info.get('converged',False)) and np.isfinite(J)
                       and max(info.get('max_OD_flow_error_pax_s',math.inf),
                               info.get('max_section_flow_error_pax_s',math.inf))<1e-8)
        # Completion timestamp, before output/logging or Python row assembly.
        finished=perf_counter()
        within=finished<=deadline
        elapsed=finished-start
        accepted=bool(assignment_ok and within)
        improved=bool(accepted and J<self.incumbent_objective)
        if accepted:
            self.samples.append(x.copy()); self.values.append(J)
        if improved:
            self.incumbent=result; self.incumbent_eval=index
            self.incumbent_f=f.copy(); self.incumbent_x=x.copy()
            self.incumbent_objective=J
        self.cumulative_time_s+=elapsed
        if improved: self.incumbent_time_s=self.cumulative_time_s
        # All candidate diagnostics, including failures and out-of-budget samples.
        ev=dict(network=self.env.network,seed=int(self.env.seed),search_seed=self.params.search_seed,
                iteration=index,evaluation=index,phase=phase,rbf_prediction_per_hour=predicted,
                **info)
        ev.update(candidate_valid=accepted,within_budget=within,assignment_converged=bool(info.get('converged',False)),
                  improved=improved,error=error,search_error=search_error,
                  search_time_s=search_time,assignment_time_s=dp_time,iteration_time_s=elapsed,
                  cumulative_time_s=self.cumulative_time_s,n_valid_samples=len(self.samples),
                  incumbent_evaluation=self.incumbent_eval)
        ev.update(self._freq_columns(f))
        self.evaluations.append(ev)
        # The common optimization trajectory contains the *evaluated incumbent*,
        # not the rejected/unevaluated frequency. Invalid samples leave it unchanged.
        inc_info={} if self.incumbent is None else self.incumbent['info']
        row=dict(network=self.env.network,seed=int(self.env.seed),search_seed=self.params.search_seed,
                 iteration=index,evaluation=index,phase=phase,incumbent_valid=self.incumbent is not None,
                 candidate_valid=accepted,within_budget=within,improved=improved,
                 incumbent_evaluation=self.incumbent_eval,incumbent_time_s=self.incumbent_time_s,
                 candidate_objective_per_hour=J,rbf_prediction_per_hour=predicted,
                 search_time_s=search_time,assignment_time_s=dp_time,iteration_time_s=elapsed,
                 cumulative_time_s=self.cumulative_time_s,n_valid_samples=len(self.samples),
                 assignment_converged=bool(info.get('converged',False)),
                 assignment_stop_reason=info.get('stop_reason','unknown'),error=error,
                 converged=False)  # no design-convergence criterion for SO
        for key in ('objective_per_s','objective_per_hour','passenger_cost_per_hour',
                    'operating_cost_per_hour','total_generalized_travel_cost','delta_U','delta_L','e'):
            row[key]=inc_info.get(key,math.nan)
        row.update(self._freq_columns(self.incumbent_f if self.incumbent_f is not None else np.full(self.env.n_line,np.nan)))
        self.history.append(row)
        if not within or (time_limit_s is not None and elapsed>=time_limit_s):
            self.stop_reason='time_limit'
        elif self.dim==0:
            self.stop_reason='fixed_design'
        return dict(evaluation=ev,history_row=row,incumbent_f=None if self.incumbent_f is None else self.incumbent_f.copy(),
                    incumbent=self.incumbent,stop_reason=self.stop_reason)


def run_search(run, *, time_limit_s, max_evaluations=None, on_step=None):
    """Advance an initialized optimizer, within a fixed search-time budget.

    on_step receives each completed step outside measured search time. The
    caller may use it for progress or checkpointing; no output is required.
    """
    if not np.isfinite(time_limit_s) or time_limit_s<=0:
        raise ValueError('Time limit must be positive and finite.')
    if max_evaluations is not None and max_evaluations<1:
        raise ValueError('max_evaluations must be positive or None.')
    try:
        while run.stop_reason is None:
            remaining=time_limit_s-run.cumulative_time_s
            if remaining<=0:
                run.stop_reason='time_limit'; break
            if max_evaluations is not None and len(run.evaluations)>=max_evaluations:
                run.stop_reason='max_evaluations'; break
            step_start=perf_counter()
            before=run.cumulative_time_s
            try:
                step=run.step(time_limit_s=remaining)
            except KeyboardInterrupt:
                if run.cumulative_time_s==before:
                    run.cumulative_time_s+=perf_counter()-step_start
                raise
            if step is None: break
            if on_step is not None: on_step(step)
    except KeyboardInterrupt:
        run.stop_reason='interrupted'
    return run
