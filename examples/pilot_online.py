"""A fresh continuous mission integration check, separate from the 108 km replay."""
import json
import sys

from aacbo import Config, Optimizer, Real
from examples.otter import ROOT, adapt, parameters, problem
from examples.pilot_grid import OUT, PACKS


def run():
    km = 107
    directory = OUT/"online107"
    directory.mkdir(exist_ok=True, parents=True)
    graph = problem("reserve", domain=(PACKS.items(), Real(56.,66.), Real(2.,3.)))
    cfg = Config(budget=10, initial=4, seed=310, refine=1, pool=6, draws=128)

    def restore():
        return Optimizer(graph,cfg,revision="v05-continuous-107",checkpoint=directory/"optimizer.json")

    sys.path.insert(0,str(ROOT/"experiments"))
    from electric import record
    opt = restore()
    while len(opt.history) < cfg.budget:
        q = opt.ask()
        opt = restore()
        assert opt.ask() == q
        x = q["design"]
        d = parameters(x,km=km)
        file = directory/f"{q['id']:03}.jsonl"
        row = json.loads(file.read_text()) if file.exists() else record(file, **d)
        if row["design"] != d:
            raise ValueError("Mismatched cached simulation")
        response = adapt(row,km)
        if "values" in response:
            obs = graph.observed(x,response["values"])
            expected = dict(mass=row["battery_kg"],capacity=row["nominal_Wh"]/1000,
                            energy=row["depletion_Wh"]/1000,reserve=.65-row["min_soc"],
                            overweight=row["zfw"]-row["mtow"])
            if any(abs(obs[k]-v)>1e-7 for k,v in expected.items()):
                raise ValueError("Physics mismatch")
        opt.tell(q["id"],**response,elapsed_s=row.get("elapsed"))
    assert len({graph.space.key(r["design"]) for r in opt.history}) == cfg.budget
    print("Feasible",sum(r["feasible"] for r in opt.history),"best",opt.best and opt.best["objective"])


if __name__ == "__main__":
    run()
