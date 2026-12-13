"""Read-only audit of validation checkpoints and paired seed bootstrap."""
import json
from experiments.launch_v010 import bind

if __name__ == "__main__":
    bind("v0.11 analysis")

import numpy as np
from experiments.validate_v011 import OUT, STAGES, TASKS, SEEDS, plan, read, write, block


def audit():
    manifest = read(OUT/"manifest.json")
    if manifest != json.loads(json.dumps(plan())):
        raise ValueError("Input or protocol mismatch")
    rows = {}
    for stage,(labels,modes) in STAGES.items():
        folder = OUT/f"stage{stage}"
        hits = {}
        for label in labels:
            scale = (manifest["folds"][str(label)] if stage==3 else manifest["historical"])
            hits[str(label)] = 0
            for seed in SEEDS:
                path = folder/str(label)/f"{seed}.json"
                runs = read(path)["runs"]  # Missing checkpoints must fail before block().
                scores = block((folder,stage,label,seed,scale["fraction"]))
                hits[str(label)] += int(scores[modes[0]]<=4)
                for m,r in runs.items():
                    if stage==2 and (1,label,seed,m) in rows:
                        assert rows[1,label,seed,m]==r
                    rows[stage,label,seed,m] = r
        n = len(labels)*len(SEEDS)
        assert read(folder/"DONE.json")==dict(blocks=n,trajectories=n*len(modes),initial_hits=hits)
    return rows


def summary(rows,stage,labels,draws):
    modes = STAGES[stage][1]
    kinds = [TASKS[k][0] if stage==2 else "all" for k in labels]
    weights = np.array([1/kinds.count(k)/len(set(kinds)) for k in kinds])
    def pair(x):
        d = weights@x
        return [float(d.mean()),*np.percentile(d[draws].mean(axis=1),[2.5,97.5]).tolist()]
    def array(m,fn):
        return np.array([[fn(rows[stage,k,s,m]) for s in SEEDS] for k in labels])
    def mean(x):
        return float(weights@x.mean(axis=1))
    times = {m:array(m,lambda r:r["within"]) for m in modes}
    ref = times[modes[0]]
    out = {}
    for m,t in times.items():
        exact = array(m,lambda r:r["exact"])
        d = out[m] = dict(within=mean(t),hit6=mean(t<=6),hit12=mean(t<=12),
                          exact=mean(exact),delta=pair(ref-t),
                          delta_exact=pair(array(modes[0],lambda r:r["exact"])-exact),
                          win=mean(ref<t),loss=mean(ref>t),
                          after_init=float(weights@np.array([v[v>4].mean() for v in t])))
        for key in ("mae","nll","covered"):
            d[key] = mean(array(m,lambda r:np.mean([p[key] for p in r["calibration"]])))
        if stage==3:
            d["vs_raw"] = pair(t-times["guard_raw" if m.startswith("guard") else "v010"])
        if m==modes[0]:
            for h in ("shared","offset","residual","private"):
                d[h] = [mean(array(m,lambda r:r["weights"][i][h])) for i in range(8)]
    return out


def main():
    rows = audit()
    draws = np.random.default_rng(4110).integers(len(SEEDS),size=(10000,len(SEEDS)))
    primary = [k for k,(_,a,_) in TASKS.items() if abs(a) in (.5,2)]
    groups = {"air":(1,STAGES[1][0][:2]),"synthetic":(1,STAGES[1][0][2:]),
              "primary":(2,primary),"strong":(2,[k for k,(_,a,_) in TASKS.items() if abs(a)==5]),
              "routes":(3,STAGES[3][0])}
    for h in ("offset","slope","curve","local"):
        groups[h] = (2,[k for k in primary if TASKS[k][0]==h])
    groups.update({f"{i}_{k}":(i,[k]) for i,(labels,_) in STAGES.items() for k in labels})
    results = {name:summary(rows,i,ks,draws) for name,(i,ks) in groups.items()}
    write(OUT/"analysis/summary.json",results)
    print(len(rows),"trajectories")
    for name,group in results.items():
        if "_" in name and name!="2_same":
            continue
        print(name)
        for m,d in group.items():
            print(m,*np.round([d[k] for k in ("within","hit6","hit12","exact","mae","nll","covered","loss")]+d["delta"],3))


if __name__=="__main__":
    main()
