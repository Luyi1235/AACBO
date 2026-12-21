"""Fresh RCAIDE calls for one closed-loop run; never opens the reference grid."""
import json
from concurrent.futures import ProcessPoolExecutor
from electric import record
from campaign import HOLDOUT, params, checks
from replay import ROOT, features, kernels, initial, propose, observation, np, threadpool_limits


def run(method):
    out = ROOT/"online102"/method
    out.mkdir(exist_ok=True,parents=True)
    x = features(HOLDOUT,True)
    K = kernels(x)
    ids,obs = [],[]
    rng = np.random.default_rng(1020)
    start = initial(x,20)
    with threadpool_limits(1):
        for step in range(16):
            i = start[step] if step<4 else propose(method,x,K,ids,np.asarray(obs),rng)
            path = out/f"{step:02}.jsonl"
            design = params(i,102,True)
            row = json.loads(path.read_text()) if path.exists() else record(path,**design)
            assert row["design"]==design and i not in ids
            ids.append(i)
            obs.append(observation(row,102))
            print(method,step,i,checks(row,102),flush=True)
            (out/"ids.json").write_text(json.dumps(ids))
    return ids


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        for ids in pool.map(run,["mass_local","mass_shared"]):
            print(ids)
