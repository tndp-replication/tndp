"""Streaming CSV export of upper, lower, and expanded-path assignments."""
import csv
from pathlib import Path

def atomic_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    it = iter(rows)
    first = next(it, None)
    if first is None and fields is None:
        return
    fields = list(first) if fields is None else fields
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as out:
        w = csv.DictWriter(out,fieldnames=fields)
        w.writeheader()
        if first is not None: w.writerow(first)
        w.writerows(it)
    tmp.replace(path)


def export_assignment(env, result, path, headway):
    info = result['info']
    prefix = dict(network=env.network, seed=env.seed, headway_min=headway,
                  converged=info['converged'], stop_reason=info['stop_reason'],
                  delta_U=info['delta_U'], delta_L=info['delta_L'], e=info['e'])
    def row(level, od='', sec='', path_id='', strategy_id='', expanded_id='', components='', flow=0., cost=0., share='', weighted_cost=''):
        return dict(**prefix, level=level, od_id=od, section_id=sec, path_id=path_id,
                    strategy_id=strategy_id, expanded_path_id=expanded_id, components=components,
                    proportion=share, flow_pax_s=flow, flow_pax_h=3600*flow, cost_s=cost,
                    weighted_cost_s=weighted_cost)
    def rows():
        for r in range(env.n_path):
            yield row('upper', od=int(env.path_od[r])+1, path_id=r+1,
                      components=';'.join(str(s+1) for s in env.paths[r]), flow=result['v'][r],
                      cost=result['c'][r], share=result['p'][r], weighted_cost=result['c_weighted'][r])
        for k in range(env.n_strategy):
            yield row('lower', sec=int(env.strategy_section[k])+1, strategy_id=k+1,
                      components=';'.join(str(env.line_ids[l]) for l in env.strategies[k]),
                      flow=result['chi'][k],cost=result['psi'][k],share=result['pi'][k])
        for j,(r,w,ks,v,c) in enumerate(zip(result['expanded_path'],result['expanded_od'],result['expanded_strategies'],result['expanded_flow'],result['expanded_cost'])):
            yield row('expanded', od=int(w)+1,path_id=int(r)+1,expanded_id=j+1,
                      components=';'.join(str(k+1) for k in ks),flow=v,cost=c,share=v/env.d[w])
    atomic_csv(path, rows())
