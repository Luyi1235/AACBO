"""Paired first-decision audit. No response-based scale calibration."""
from dataclasses import replace
import csv
import json
from pathlib import Path


def models(domain, km):
    from examples.otter import problem
    from examples.trend_otter import trend_graph
    from examples.residual_otter import residual_graph
    from examples.layer2_otter import fixed_terminal_pair
    from examples.aacbo_v1 import designs, scale_rule
    from aacbo import Graph
    base = problem('private', grid=True, domain=domain)
    raw = trend_graph(base, km, basis='free')
    g = fixed_terminal_pair(residual_graph(raw, structure='fallback', scale='quadratic'))
    spec = g.specs['terminal']
    sd = tuple(scale_rule(g, designs(domain))['scaled'])
    family = spec.effects
    common, local = [replace(o, sd=sd) for o in family.options]
    independent = replace(local, share=(0.,)*len(sd))
    def build(names, opts):
        effects = replace(family, names=names, options=opts, prior=(1/len(opts),)*len(opts))
        node = replace(spec, effects=effects)
        return Graph(g.space, {b:[node if n.name=='terminal' else n for n in path]
                               for b,path in g.paths.items()}, g.objective,g.constraints)
    return {'cold':build(family.names,(common,local)), 'shared':build(('shared',),(common,)),
            'residual':build(('residual',),(local,)), 'private':build(('private',),(independent,))}


def run():
    from experiments.launch_v010 import bind
    bind('first model decision')
    from experiments.five_v1 import AIR,OUT
    from experiments.validate_v011 import data
    from aacbo import Config,Optimizer
    rows=[]
    for km in AIR:
        base,points,bank,lookup,_,valid=data(km)
        dims=base.space.branches
        first=next(iter(dims.values()))
        domain=(tuple((b,d['parallel']) for b,d in dims.items()),first['speed'],first['climb'])
        gs=models(domain,km)
        for seed in range(4100,4124):
            ref=json.loads((OUT/f'block_{km}_{seed}.json').read_text())['runs']
            init=ref['AACBO']['ids'][:4]
            assert all(r['ids'][:4]==init for r in ref.values())
            ids={m:r['ids'][4] for m,r in ref.items()}
            for name,g in gs.items():
                opt=Optimizer(g,Config(initial=4,budget=16,seed=seed,draws=128,refine=0,strata_limit=80),revision='demo-cold-1')
                for j in init:
                    req=opt.ask()
                    assert lookup[g.space.key(req['design'])]==j
                    opt.tell(req['id'],**bank[j])
                ids[name]=lookup[g.space.key(opt.ask()['design'])]
                assert ids[name] not in init
            threshold=1.005*min(valid.values())
            early=any(valid.get(i,float('inf'))<=threshold for i in init)
            rows.append(dict(km=km,seed=seed,early=int(early),**{m:int(valid.get(i,float('inf'))<=threshold) for m,i in ids.items()},**{'id_'+m:i for m,i in ids.items()}))
    assert len(rows)==144
    path=OUT.parent/'cold_first.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    live=[r for r in rows if not r['early']]
    print('eligible',len(live))
    for m in ids:print(m,sum(r[m] for r in live),sum(r[m]>r['cold'] for r in live),sum(r[m]<r['cold'] for r in live))

if __name__=='__main__':run()
