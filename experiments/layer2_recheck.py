"""Fresh initialization check on the two previously identified failure tasks."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

if __name__=="__main__":
    from experiments.launch_v010 import bind
    bind("layer2-recheck")

from experiments.layer2_selection import OUT, config, models, setup, Optimizer, _worker_init, _score, write


def replay(job):
    task,seed = job
    pts,bank,lookup,valid,*_ = setup("v017",task)
    cfg = config("v017",seed)
    runs = {}
    for name,g in models("v017",task).items():
        opt = Optimizer(g,cfg,revision="layer2-recheck")
        opt.run(lambda x,i:bank[lookup[g.space.key(x)]])
        ids = [lookup[g.space.key(h["design"])] for h in opt.history]
        assert len(set(ids))==cfg.budget and all(
            h["detail"]["candidates"]==len(pts)-j and h["feasible"]==(ids[j] in valid)
            for j,h in enumerate(opt.history))
        runs[name]=dict(ids=ids,**_score(ids,valid,min(valid.values()),cfg.budget))
    assert len({tuple(r["ids"][:4]) for r in runs.values()})==1
    return dict(task=task,seed=seed,runs=runs)


if __name__=="__main__":
    tasks = ("climb_efficiency","mixed_constraints")
    with ProcessPoolExecutor(2,initializer=_worker_init) as pool:
        rows = list(pool.map(replay,product(tasks,range(5100,5112))))
    write(OUT/"recheck.json",rows)
    for task in tasks:
        for name in rows[0]["runs"]:
            vals = [r["runs"][name]["within005"] for r in rows if r["task"]==task]
            print(task,name,sum(vals)/len(vals),sum(t<=16 for t in vals))
