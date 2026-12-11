"""Comparison journals, exact-frequency SQLite cache and CSV exports.

Ex-post work is outside the optimizers' measured time.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
import sqlite3
import numpy as np
from .design import freq_cols, canonical_f, environment_fingerprint
from .reference_evaluation import dumps

METHODS = ('Proposed', 'Implicit', 'Surrogate')

def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(dumps(value), encoding='utf-8'); tmp.replace(path)


def write_csv(path, rows, fields):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)


class Journal:
    """Flush every completed step, so a manual interruption preserves history."""
    def __init__(self, path, fields):
        self.fh = path.open('w', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.fh, fieldnames=fields, extrasaction='ignore')
        self.writer.writeheader(); self.fh.flush()
    def add(self, row):
        self.writer.writerow(row); self.fh.flush()
    def close(self): self.fh.close()


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def truth(v): return str(v).lower() in ('true', '1', '1.0')


def num(v, default=math.nan):
    try: return float(v)
    except (TypeError, ValueError): return default


def freq_fields(env):
    return [f'f_{int(l)}_veh_s' for l in env.line_ids] + [f'f_{int(l)}_veh_h' for l in env.line_ids]


def freq_from_row(env, row):
    return np.array([float(row[f'f_{int(l)}_veh_s']) for l in env.line_ids], dtype=np.float64)


BASE_FIELDS = ['network','seed','method','iteration','record_type','cumulative_time_s',
    'iteration_time_s','time_budget_s','within_budget','design_available','internal_valid','gradient_valid',
    'objective_per_hour','passenger_cost_per_hour','operating_cost_per_hour','delta_U','delta_L',
    'design_change_veh_s','gradient_norm','clip_scale','converged','first_convergence',
    'improved','candidate_valid','incumbent_evaluation','error','diagnostics']
EVAL_FIELDS = ['equilibrium_valid','equilibrium_objective_per_hour','equilibrium_passenger_cost_per_hour',
    'equilibrium_operating_cost_per_hour','equilibrium_delta_U','equilibrium_delta_U_minimum',
    'equilibrium_delta_L','equilibrium_delta_L_active','equilibrium_fw_gap_relative',
    'equilibrium_max_OD_flow_error_pax_s','equilibrium_max_section_flow_error_pax_s',
    'equilibrium_solver','equilibrium_solver_status','equilibrium_evaluation_time_s',
    'equilibrium_n_attempts','equilibrium_error','equilibrium_diagnostics','equilibrium_cache_hit']


def paths(out, name):
    return {k:out/f'{v}_{name}{ext}' for k,v,ext in [
        ('raw','optimization_raw','.csv'),('candidates_raw','evaluations_raw','.csv'),
        ('history','optimization','.csv'),('candidates','evaluations','.csv'),
        ('summary','summary','.csv'),('meta','metadata','.json'),('cache','equilibrium_cache','.sqlite3')]}


def common_row(env, method, i, budget, t, elapsed, f, *, available=True, valid=True,
               kind='iteration', **kwargs):
    return dict(network=env.network, seed=int(env.seed), method=method, iteration=i,
                record_type=kind,cumulative_time_s=t,iteration_time_s=elapsed,time_budget_s=budget,
                within_budget=t<=budget,design_available=available,internal_valid=valid,
                **freq_cols(env,f),**kwargs)


def offline_evaluate(env,pp,meta,solver,tol,all_candidates,print_every, *, evaluate_frequency, eval_signature):
    """One durable SQLite entry per exact frequency, independent of method.

    Failed entries are retried on the next evaluate-only run, not silently
    reused. CSVs are regenerated from the journal/cache after each pass.
    """
    raw=read_csv(pp['raw']); candidates=read_csv(pp['candidates_raw'])
    signature=dumps(dict(fingerprint=environment_fingerprint(env),policy=eval_signature(solver,tol)))
    key_prefix=hashlib.sha256(signature.encode()).digest()
    conn=sqlite3.connect(pp['cache']); conn.execute('CREATE TABLE IF NOT EXISTS evaluations (key TEXT PRIMARY KEY, value TEXT NOT NULL)'); conn.commit()
    def key_for(row):
        f=canonical_f(env,freq_from_row(env,row)); return hashlib.sha256(key_prefix+f.tobytes()).hexdigest(),f
    def eligible(row,is_candidate):
        return truth(row.get('within_budget')) and (not is_candidate or all_candidates)
    # First evaluate trajectory frequencies, then candidate-only frequencies.
    unique={}
    for collection,is_candidate in ((raw,False),(candidates,True)):
        for row in collection:
            if eligible(row,is_candidate):
                k,f=key_for(row); unique.setdefault(k,f)
    print(f'\n[{env.network}] Offline evaluation: {len(unique)} unique in-budget frequencies (not charged to optimization).',flush=True)
    n_failed=0; n_new=0; n_cached=0; interrupted=False; cached_keys=set()
    try:
        for j,(k,f) in enumerate(unique.items(),1):
            old=conn.execute('SELECT value FROM evaluations WHERE key=?',(k,)).fetchone()
            if old and json.loads(old[0]).get('equilibrium_valid'):
                n_cached+=1; cached_keys.add(k); continue
            res=evaluate_frequency(env,f,solver,tol); n_new+=1
            conn.execute('INSERT OR REPLACE INTO evaluations VALUES (?,?)',(k,dumps(res))); conn.commit()
            if not res['equilibrium_valid']: n_failed+=1
            if (print_every and j%print_every==0) or not res['equilibrium_valid'] or j==len(unique):
                print(f'  equilibrium {j}/{len(unique)} valid={res["equilibrium_valid"]} J={num(res.get("equilibrium_objective_per_hour")):.6f}/h',flush=True)
    except KeyboardInterrupt:
        interrupted=True; print('Offline evaluation interrupted; cached results preserved.',flush=True)
    finally:
        records={k:json.loads(v) for k,v in conn.execute('SELECT key,value FROM evaluations') if k in unique}
        conn.close()
    def enrich(collection,is_candidate):
        out=[]; seen=set()
        for row in collection:
            row=dict(row)
            if eligible(row,is_candidate):
                k,_=key_for(row); res=records.get(k)
                if res is not None: row.update(res,equilibrium_cache_hit=(k in seen or k in cached_keys))
                else: row.update(equilibrium_valid=False,equilibrium_error='not yet evaluated')
                seen.add(k)
            else: row.update(equilibrium_valid=False,equilibrium_error='outside budget or candidate evaluation disabled')
            out.append(row)
        return out
    history=enrich(raw,False); evals=enrich(candidates,True)
    fields=BASE_FIELDS+freq_fields(env)+EVAL_FIELDS
    write_csv(pp['history'],history,fields); write_csv(pp['candidates'],evals,fields)
    missing=sum(not records.get(k,{}).get('equilibrium_valid',False) for k in unique)
    summary=[]
    for method in METHODS:
        rows=[r for r in history if r['method']==method and truth(r['within_budget']) and truth(r['design_available'])]
        if not rows: continue
        accepted=[r for r in rows if truth(r.get('equilibrium_valid'))]
        last=rows[-1]; best=min(accepted,key=lambda r:num(r['equilibrium_objective_per_hour'])) if accepted else None
        info=meta.get('runs',{}).get(method,{})
        # metadata.json is written with sorted keys. Restore the prescribed
        # optimization-time column order on evaluate-only replays as well.
        run_fields=('stop_reason','error','first_convergence_time_s',
                    'optimization_time_s','n_recorded_iterations')
        info={k:info[k] for k in dict.fromkeys((*run_fields,*info)) if k in info}
        summary.append(dict(network=env.network,method=method,budget_s=meta['budget_s'],
            **info,n_in_budget_design_records=len(rows),n_equilibrium_valid=len(accepted),
            all_trajectory_evaluations_valid=len(rows)==len(accepted),
            last_internal_objective_per_hour=last.get('objective_per_hour',''),
            final_equilibrium_objective_per_hour=last.get('equilibrium_objective_per_hour',''),
            final_design_time_s=last['cumulative_time_s'],
            best_ex_post_objective_per_hour=best['equilibrium_objective_per_hour'] if best else '',
            best_ex_post_time_s=best['cumulative_time_s'] if best else '',
            **{k:last[k] for k in freq_fields(env)}))
    fields_summary=list(dict.fromkeys(k for r in summary for k in r))
    write_csv(pp['summary'],summary,fields_summary)
    meta['evaluation']=dict(policy=eval_signature(solver,tol),unique_frequencies=len(unique),valid=len(unique)-missing,
                            missing=missing,new=n_new,cached=n_cached,interrupted=interrupted,
                            all_evaluations_valid=missing==0)
    write_json(pp['meta'],meta)
    print(f'Offline evaluation: {len(unique)-missing}/{len(unique)} valid; new={n_new}, cached={n_cached}.',flush=True)
    if missing:
        print('WARNING: incomplete high-accuracy evaluation. Do not treat missing values as validated objectives. Run --phase evaluate to retry.',flush=True)
    return missing==0


