from experiments.launch_v010 import bind
if __name__=="__main__":
    bind("v0.11 summary")

import numpy as np
from experiments.decision_v011 import DEST, MODES, TASKS, read, write


def main():
    rows = read(DEST/"replay.json")
    runs = read(DEST/"ablation.json")
    simple = read(DEST/"simple.json")
    assert len(rows)==len(runs)==len(simple)==864
    draws = np.random.default_rng(4110).integers(24,size=(10000,24))
    for r,a,s in zip(rows,runs,simple):
        assert (s["label"],s["seed"])==(a["label"],a["seed"])
        if "no_private" in a:
            assert a["no_private"]==s["no_private"]
        a.update({k:s[k] for k in ("no_private","trend_pair")})
        assert (r["label"],r["seed"])==(a["label"],a["seed"])
        assert r["early"]==(a["guard"]["hit"]<=4)
    result = {}
    for name in ["primary","strong",*[k for k,(_,a,_) in TASKS.items() if abs(a)==5]]:
        def keep(r):
            k = r["label"]
            if name=="primary":
                return abs(TASKS[k][1])<5
            return abs(TASKS[k][1])==5 if name=="strong" else k==name
        group = list(filter(keep,runs))
        test = [r for r in rows if keep(r) and not r["early"]]
        d = result[name] = dict(n=len(test),feasible=sum(r["feasible"] for r in test))
        for mode in ("guard","shared","swap"):
            d[mode] = sum(r[mode]["hit"] for r in test)
        for key in ("j","speed","branch","hit"):
            d[key] = sum(r["guard"][key]==r["shared"][key] for r in test)
        d["swap_same"] = sum(r["swap"]["j"]==r["shared"]["j"] for r in test)
        d["both"] = sum(r["guard"]["hit"] and r["shared"]["hit"] for r in test)
        d["better"] = sum(r["guard"]["mae"]<r["shared"]["mae"] for r in test)
        d["better_same"] = sum(r["guard"]["mae"]<r["shared"]["mae"] and
                               r["guard"]["j"]==r["shared"]["j"] for r in test)
        for key in ("mae","near","chosen","regret"):
            d[key] = [float(np.mean([r[m][key] for r in test if r[m][key] is not None]))
                      for m in ("guard","shared")]
        d["weights"] = [[float(np.mean([r["weights"][i][h] for r in group]))
                         for h in ("shared","offset","residual","private")] for i in (0,1,7)]
        w = np.array([1/3 if r["label"].startswith("local") else 1. for r in group])
        modes = ("guard","shared","private","trend_pair","no_private") + (MODES if name!="primary" else ())
        d["times"] = {m:float(np.average([r[m]["hit"] for r in group],weights=w)) for m in modes}
        d["ci"] = {}
        for m in ("trend_pair","no_private"):
            delta = np.array([r[m]["hit"]-r["guard"]["hit"] for r in group]).reshape(-1,24)
            avg = np.average(delta,axis=0,weights=w[::24])
            d["ci"][m] = np.percentile(avg[draws].mean(axis=1),[2.5,97.5]).tolist()
        d["threshold"] = {str(t):[sum(r[m]["hit"]<=t for r in group)
                                  for m in ("guard","shared")] for t in (5,6,12)}
        print(name,np.round(list(d["times"].values()),3),np.round(d["weights"][1],3))
        if name in ("primary","strong"):
            print(d)
    write(DEST/"summary.json",result)


if __name__=="__main__":
    main()
