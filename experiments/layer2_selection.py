"""Development screen: equal covariance split vs equal predictive mixture."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

if __name__ == "__main__":
    from experiments.launch_v010 import bind
    bind("layer2-selection")

from aacbo import Config, Graph, Optimizer
from experiments.residual_only import (OUT as SOURCE, SUITES, setup, read, write,
                                       _worker_init, _score, s17, s18, terminal_variant)

OUT = SOURCE.parent/"layer2_selection"


def half_kernel(pair):
    spec = pair.specs["terminal"]
    shared, private = spec.effects.options
    if replace(shared,residual_share=0.)!=private or shared.residual_share!=1.:
        raise ValueError("Expected identical trend priors and opposite residual endpoints")
    f = replace(spec.effects,names=("half",),prior=(1.,),
                options=(replace(shared,residual_share=.5),),evidence_power=None)
    node = replace(spec,effects=f)
    return Graph(pair.space,{b:[node if n.name=="terminal" else n for n in path]
                             for b,path in pair.paths.items()},pair.objective,pair.constraints)


@lru_cache(None)
def models(suite,task):
    pair = setup(suite,task)[-1]
    return dict(half=half_kernel(pair),fixed=terminal_variant(pair,True),
                residual=terminal_variant(pair))


def config(suite,seed):
    if suite=="air":
        return Config(seed=seed,initial=4,budget=12,draws=128,refine=0,strata_limit=84)
    return (s17 if suite=="v017" else s18).config(seed)


def block(row):
    suite,task,seed = row["suite"],row["task"],row["seed"]
    pts,bank,lookup,valid,*_ = setup(suite,task)
    cfg = config(suite,seed)
    if cfg.budget!=row["budget"] or min(valid.values())!=row["optimum"]:
        raise ValueError("Mismatched task")
    for name,graph in models(suite,task).items():
        if name!="half" and seed!=SUITES[suite][1][0]:
            continue
        opt = Optimizer(graph,cfg,revision="layer2-selection")
        ids = []
        while len(ids)<cfg.budget:
            q = opt.ask()
            i = lookup[graph.space.key(q["design"])]
            assert q["detail"]["candidates"]==len(pts)-len(ids) and i not in ids
            opt.tell(q["id"],**bank[i])
            assert opt.history[-1]["feasible"]==(i in valid)
            ids.append(i)
            if len(ids)>=4 and _score(ids,valid,row["optimum"],cfg.budget)["exact"]<=len(ids):
                break
        if name=="half":
            row["runs"][name]=dict(ids=ids,**_score(ids,valid,row["optimum"],cfg.budget))
        elif ids!=row["runs"][name]["ids"][:len(ids)]:
            raise ValueError(("Replication mismatch",suite,task,seed,name))
    for r in row["runs"].values():
        ids = r["ids"]
        assert ids[:4]==row["runs"]["fixed"]["ids"][:4] and len(ids)==len(set(ids))
        assert _score(ids,valid,row["optimum"],cfg.budget)=={k:v for k,v in r.items() if k!="ids"}
    return row


if __name__=="__main__":
    with ProcessPoolExecutor(2,initializer=_worker_init) as pool:
        for suite,(tasks,seeds) in SUITES.items():
            rows = read(SOURCE/f"{suite}.json")
            assert [(r["task"],r["seed"]) for r in rows]==[(t,s) for t in tasks for s in seeds]
            done = list(pool.map(block,rows))
            write(OUT/f"{suite}.json",done)
            print(suite,len(done),flush=True)
