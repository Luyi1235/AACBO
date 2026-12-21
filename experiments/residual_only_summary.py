"""Compare H_R against each terminal control with synchronized seed resampling."""
if __name__ == "__main__":
    from experiments.launch_v010 import bind
    bind("residual-only analysis")

import numpy as np
from experiments.residual_only import SUITES, OUT, read, write, s17, s18


def main():
    result = {}
    for suite,(tasks,seeds) in SUITES.items():
        rows = read(OUT/f"{suite}.json")
        assert [(r["task"],r["seed"]) for r in rows]==[(t,s) for t in tasks for s in seeds]
        draws = np.random.default_rng(20261214).integers(len(seeds),size=(10000,len(seeds)))
        groups = {"all":tasks}
        if suite!="air":
            defs = (s17 if suite=="v017" else s18).m.DEFINITIONS
            groups["shared"] = [t for t in tasks if defs[t][1]=="both"]
            groups["heterogeneous"] = [t for t in tasks if defs[t][1]!="both"]
        groups.update({str(t):[t] for t in tasks})
        result[suite] = {}
        for name,ts in groups.items():
            selected = [r for r in rows if r["task"] in ts]
            budget = selected[0]["budget"]
            def arr(mode,key):
                return np.array([r["runs"][mode][key] for r in selected],dtype=float)
            d = result[suite][name] = {}
            for mode in ("residual","shared","private","pair","fixed"):
                hit = arr(mode,"within005")
                regret = arr(mode,"final_regret")
                assert np.isfinite(regret).all()
                stats = d[mode] = dict(n=len(hit),mean=float(hit.mean()),hits=int(sum(hit<=budget)),
                                       exact=int(sum(arr(mode,"exact")<=budget)),regret=float(regret.mean()))
                for key in ("within005","final_regret"):
                    delta = arr("residual",key)-arr(mode,key)
                    per_seed = delta.reshape(len(ts),len(seeds)).mean(axis=0)
                    stats[key+"_diff"] = dict(mean=float(delta.mean()),
                        ci=np.percentile(per_seed[draws].mean(axis=1),[2.5,97.5]).tolist(),
                        faster=int(sum(delta<0)),slower=int(sum(delta>0)))
            print(suite,name," ".join(f"{v['mean']:.3f}" for v in d.values()))
            if name in ("all","heterogeneous","shared"):
                print("HR",d["residual"]["hits"],d["residual"]["exact"],d["residual"]["regret"],
                      "diff vs fixed",d["fixed"]["within005_diff"],"vs shared",d["shared"]["within005_diff"])
    write(OUT/"summary.json",result)


if __name__=="__main__":
    main()
