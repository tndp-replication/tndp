"""Fixed-budget method comparison using the shared numerical kernels.

Keep its timing, candidate journals, and stopping rules distinct from standalone
optimization. The common environment and ex-post solves are not timed here.
"""
from __future__ import annotations
from dataclasses import replace
import math
from time import perf_counter
import numpy as np
import torch
from . import implicit_gradient as ig, surrogate_optimization as so
from .assignment import initial_logp
from .gradients import synchronize
from .optimization import design_step
from .implicit_optimization import implicit_mirror_step
from .config import reference_solver_config
from .comparison_io import (METHODS, BASE_FIELDS, freq_fields, common_row,
                            Journal, dumps, num, write_json)

def optimize_methods(env, params, f0, budget, pp, meta, *, device, dtype, solver, tol,
                     search_seed, continue_after, print_every,
                     gradient_config, solver_base, recovery_limits, check_support, mixed_null_rel_tol):
    """Use the existing per-step algorithms, not subprocess termination."""
    fields=BASE_FIELDS+freq_fields(env)
    for k in ('history','candidates','summary'):
        pp[k].unlink(missing_ok=True)
    main=Journal(pp['raw'],fields); candidates=Journal(pp['candidates_raw'],fields)
    runs={}
    try:
        for method in METHODS:
            print(f'\n[{env.network}] {method} | budget={budget:g}s',flush=True)
            # Identical initial feasible frequency, available at t=0. Internal
            # objective has not yet been evaluated; do not invent a value.
            main.add(common_row(env,method,-1,budget,0.,0.,f0,valid=False,kind='initial'))
            first=None; elapsed_total=0.; i=0; reason='time_limit'; error=''
            start=perf_counter(); active_start=start
            try:
                if method=='Proposed':
                    data=env.to_torch(device=device,dtype=dtype)
                    f=torch.as_tensor(f0,device=data['f0'].device,dtype=data['f0'].dtype).clone()
                    logp=initial_logp(data).detach()
                    synchronize(f.device)
                elif method=='Implicit':
                    solver_config = reference_solver_config(solver, tol, base=solver_base)
                    solver_config = replace(solver_config, **{k.lower(): v for k,v in recovery_limits.items()})
                    id_config = replace(gradient_config, mixed_null_rel_tol=mixed_null_rel_tol)
                    data={k:torch.as_tensor(np.asarray(getattr(env,k)),dtype=torch.float64,device='cpu') for k in ('f_min','f_max')}
                    f=torch.as_tensor(f0,dtype=torch.float64).clone()
                else:
                    optimizer=so.SurrogateOptimizer(env,f0,params=so.SurrogateParameters(search_seed=search_seed),dp_params=so.default_dp_parameters())
                elapsed_total=perf_counter()-start; active_start=None
                while elapsed_total<budget:
                    t0=perf_counter(); active_start=t0
                    if method=='Proposed':
                        f_np=f.detach().cpu().numpy().astype(float)
                        r=design_step(data,f,logp,params)
                        terminal=r['terminal']
                        obj=float(terminal['objective_per_s'].item())*3600
                        d=dict(objective_per_hour=obj,passenger_cost_per_hour=float(terminal['passenger_cost_per_s'].item())*3600,
                               operating_cost_per_hour=float(terminal['operating_cost_per_s'].item())*3600,
                               **{k:r[k] for k in ('delta_U','delta_L','design_change_veh_s','gradient_norm','clip_scale','converged')})
                        valid=math.isfinite(obj); available=valid
                        diag={k:r[k] for k in ('gradient_time_s','gpu_peak_allocated_mb','gpu_incremental_peak_mb')}
                        synchronize(f.device)
                    elif method=='Implicit':
                        f_np=f.numpy().copy()
                        r = ig.evaluate_implicit_gradient(
                            env, f_np,
                            check_support=check_support,
                            strict_validation=False, params=id_config, solver_config=solver_config
                        )
                        diag=dict(r['summary']); g=np.asarray(r['gradient'],float)
                        obj=num(diag.get('objective_per_hour'))
                        available=bool(diag.get('equilibrium_valid',False)) and math.isfinite(obj)
                        valid=available and bool(diag.get('valid',False)) and g.shape==f_np.shape and np.isfinite(g).all()
                        d=dict(objective_per_hour=obj,passenger_cost_per_hour=3600*num(diag.get('passenger_cost_per_s')),
                               operating_cost_per_hour=3600*num(diag.get('operating_cost_per_s')),
                               delta_U=diag.get('delta_U'),delta_L=diag.get('delta_L'),converged=False)
                        if valid:
                            fn,norm,scale,df,valid=implicit_mirror_step(data,f,g,params)
                            d.update(design_change_veh_s=df,gradient_norm=norm,clip_scale=scale,converged=valid and df<params.epsilon2)
                        if not valid: error=diag.get('error') or 'Invalid implicit gradient/update.'
                    else:
                        r=optimizer.step(time_limit_s=budget-elapsed_total)
                        if r is None:
                            elapsed_total+=perf_counter()-t0; active_start=None
                            reason=optimizer.stop_reason or 'search_exhausted'; break
                        ev=dict(r['evaluation']); h=dict(r['history_row'])
                        f_np=r['incumbent_f'] if r['incumbent_f'] is not None else f0
                        available=r['incumbent_f'] is not None
                        valid=available and math.isfinite(num(h.get('objective_per_hour')))
                        d={k:h.get(k) for k in ('objective_per_hour','passenger_cost_per_hour','operating_cost_per_hour','delta_U','delta_L','improved','candidate_valid','incumbent_evaluation')}
                        d['converged']=False; diag=h
                    step_time=perf_counter()-t0; elapsed_total+=step_time; active_start=None
                    within=elapsed_total<=budget
                    conv=bool(d.get('converged',False)) and within and valid
                    first_flag=conv and first is None
                    if first_flag: first=elapsed_total
                    row=common_row(env,method,i,budget,elapsed_total,step_time,f_np,available=available,
                                   valid=(available if method=='Implicit' else valid),first_convergence=first_flag,
                                   error=error,gradient_valid=(valid if method!='Surrogate' else ''),diagnostics=dumps(diag),**d)
                    # A failed ID gradient can still have an evaluated, feasible current design.
                    main.add(row)
                    if method=='Surrogate':
                        # Reconstruct the exact evaluated candidate from its normalized
                        # coordinates, rather than round-tripping via veh/h.
                        cf=optimizer.denormalize(optimizer.attempted[-1])
                        cv=bool(ev.get('candidate_valid',False)) and within
                        candidate=common_row(env,method,i,budget,elapsed_total,step_time,cf,available=cv,valid=cv,
                            kind='candidate',objective_per_hour=ev.get('objective_per_hour'),
                            passenger_cost_per_hour=ev.get('passenger_cost_per_hour'),operating_cost_per_hour=ev.get('operating_cost_per_hour'),
                            delta_U=ev.get('delta_U'),delta_L=ev.get('delta_L'),candidate_valid=cv,improved=bool(ev.get('improved',False)) and within,
                            error=ev.get('error',''),diagnostics=dumps(ev))
                        candidates.add(candidate)
                    if (print_every and i%print_every==0) or first_flag or not within or (method=='Implicit' and not valid):
                        print(f'  i={i} J={num(d.get("objective_per_hour")):.6f}/h t={elapsed_total:.3f}s within={within} first_conv={first_flag}',flush=True)
                    i+=1
                    if not within: reason='time_limit'; break
                    if method=='Implicit' and not valid:
                        reason='implicit_gradient_failed' if available else 'equilibrium_failed'; break
                    if method=='Proposed' and not valid: reason='invalid_objective'; break
                    if conv and not continue_after: reason='converged'; break
                    if method=='Proposed': f=r['f_next']; logp=terminal['logp'].detach()
                    elif method=='Implicit': f=fn.detach()
                    elif optimizer.stop_reason is not None: reason=optimizer.stop_reason; break
                if method=='Proposed':
                    del data,f,logp
                    if 'terminal' in locals(): del terminal
                    if 'r' in locals(): del r
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
            except KeyboardInterrupt:
                if active_start is not None: elapsed_total+=perf_counter()-active_start
                reason='interrupted'; error='KeyboardInterrupt'
            except Exception as exc:
                if active_start is not None: elapsed_total+=perf_counter()-active_start
                reason='algorithm_error'; error=f'{type(exc).__name__}: {exc}'
                print(f'  {reason}: {error}',flush=True)
            runs[method]=dict(stop_reason=reason,error=error,first_convergence_time_s=first,
                              optimization_time_s=elapsed_total,n_recorded_iterations=i)
            meta['runs']=runs; write_json(pp['meta'],meta)
            print(f'  Stop: {reason}; time={elapsed_total:.3f}s',flush=True)
            if reason=='interrupted': break
    finally:
        main.close(); candidates.close()
    return runs


