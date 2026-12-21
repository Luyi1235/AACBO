"""Post-hoc only: use previous solver outcomes at the same speed, without fixed cutoffs."""
import json
import numpy as np
from replay import ROOT, kernels, initial, load, propose, threadpool_limits


def run():
    primary = json.loads((ROOT/"replay.json").read_text())["102"]
    x,y,_ = load(102)
    K = kernels(x)
    target = 1.01*primary["audit"]["best_kWh"]
    output = {}
    for method in ["mass_local","mass_shared","pooled","mass_direct"]:
        paths = []
        for base in primary["scores"][method]["paths"]:
            seed = base["seed"]
            ids = initial(x,seed)
            rng = np.random.default_rng(1000+seed)
            while len(ids)<16:
                ids.append(propose(method,x,K,ids,y[ids],rng,learn_failure=True))
            assert ids[:4]==base["ids"][:4] and len(set(ids))==16
            e = np.where(y[ids,2]>=0,y[ids,:2].sum(1),np.inf)
            hit = np.flatnonzero(e<=target)
            paths.append(dict(seed=seed,ids=ids,failed=int(np.isnan(y[ids,0]).sum()),
                              first=int(hit[0]+1) if len(hit) else None))
        output[method] = dict(failures=sum(p["failed"] for p in paths),
                              calls=np.mean([p["first"] or 16 for p in paths]),
                              hits=sum(p["first"] is not None for p in paths))
        print(method,output[method])
        output[method]["paths"] = paths
    (ROOT/"sensitivity.json").write_text(json.dumps(output,indent=1))


if __name__=="__main__":
    with threadpool_limits(1):
        run()
