"""Finite-design constrained BO. The policy sees only past observations."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtri
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from campaign import designs, params, checks

ROOT = Path(__file__).resolve().parents[1]/"results"
METHODS = ("random","blackbox","independent","pooled","multitask","selective","linear",
           "mass_local","mass_shared","mass_half","mass_direct","mass_plugin")
Z = ndtri(qmc.Sobol(3, scramble=True, seed=73).random_base2(9))


def features(grid, native):
    return np.array([[float(c=="lfp"), n, v, h, 120*n*3.6*(2.6 if native and c=="lfp" else 3.8)/1000]
                     for c,n,v,h in grid])


def observation(row, km):
    if set(checks(row, km))-{"reserve"}:
        return [np.nan]*3
    return [row["terminal_Wh"]/1000,(row["depletion_Wh"]-row["terminal_Wh"])/1000,
            row["min_soc"]-.65]


def load(km):
    native = km in (95,105,102)
    grid = designs(km,native)
    folder = ROOT / (("native" if native else "km")+str(km))
    rows = [json.loads((folder/f"{i:03}.jsonl").read_text(encoding="utf-8")) for i in range(len(grid))]
    flags = Counter()
    for i,r in enumerate(rows):
        if r["design"] != params(i,km,native):
            raise ValueError(f"design mismatch {folder}/{i}")
        problems = checks(r,km)
        if set(problems)-{"reserve"} and "solver" not in problems:
            raise ValueError(f"{folder}/{i}: {problems}")
        flags.update(["solver"] if "solver" in problems else problems)
    # Capacity is available from the input parameters; mass/energy responses are not.
    x = features(grid,native)
    y = np.array([observation(r,km) for r in rows])
    if not np.allclose(x[:,4],[r["nominal_Wh"]/1000 for r in rows]):
        raise ValueError("nominal capacity mismatch")
    if (~np.isfinite(y)).sum()!=3*flags["solver"]:
        raise ValueError("missing observation")
    audit = dict(total=len(grid), feasible=len(grid)-sum(flags.values()), flags=dict(flags),
                 sum_s=sum(r["elapsed"] for r in rows),
                 median_s=float(np.median([r["elapsed"] for r in rows])),
                 range_error=max(abs(r["range_m"]-km*1000) for r in rows),
                 max_mass_gap=max(r["mass_gap_kg"] for r in rows),
                 max_energy_jump=max(r["continuity_Wh"] for r in rows))
    return x,y,audit


def kernels(x):
    same = x[:,None,0] == x[None,:,0]
    d = np.sqrt(5)*cdist(x[:,1:]/[60,12,2,100],x[:,1:]/[60,12,2,100])
    base = (1+d+d*d/3)*np.exp(-d)
    K = {rho: base*np.where(same,1.,rho) for rho in (0.,.5,1.)}
    mass = 120*1.42*x[:,1]*np.where(x[:,0]==0,.048,.030)
    z = np.c_[mass/400,x[:,2]/12,x[:,3]/2]
    d = np.sqrt(5)*cdist(z,z)
    K["mass"] = (1+d+d*d/3)*np.exp(-d)
    return K


def gp(k, idx, obs):
    cov = k[np.ix_(idx,idx)]+np.eye(len(idx))*.0025
    w = cho_solve(cho_factor(cov),k[idx])
    mu = obs.mean()
    return mu+(obs-mu)@w, np.sqrt(np.maximum(1-(w*k[idx]).sum(axis=0),0))*max(obs.std(),1e-6)


def fit(x,K,rho,idx,obs):
    if rho:
        return gp(K[rho],idx,obs)
    mu,sd = np.empty(len(x)),np.empty(len(x))
    for c in (0,1):
        mask = x[:,0]==c
        seen = mask[idx]
        if not seen.any():
            raise ValueError("No within-template training data")
        m,s = gp(K[0.],np.asarray(idx)[seen],obs[seen])
        mu[mask],sd[mask] = m[mask],s[mask]
    return mu,sd


def posterior(method,x,K,idx,obs):
    # Draws for each candidate, with paired energy and SOC via a shared energy draw.
    if method in ("blackbox","mass_direct"):
        kernel = K[.5] if method=="blackbox" else (K["mass"]+K[.5])/2
        mu,s = gp(kernel,idx,obs[:,:2].sum(axis=1))
        a,b = gp(kernel,idx,obs[:,2])
        return mu[:,None]+s[:,None]*Z[:,0], a[:,None]+b[:,None]*Z[:,2]
    if method == "linear":
        A = np.c_[np.ones(len(x)), x[:,0],x[:,1]/150,(x[:,2]-60)/10,x[:,3]-2,x[:,4]/250]
        data = np.c_[obs[:,:2].sum(axis=1),obs[:,2]]
        coef = np.linalg.lstsq(A[idx],data,rcond=None)[0]
        mu = A@coef
        sd = np.maximum((data-A[idx]@coef).std(axis=0),[.5,.005])
        return mu[:,0,None]+sd[0]*Z[:,0],mu[:,1,None]+sd[1]*Z[:,2]
    rho = {"independent":(0.,0.), "pooled":(1.,1.),"multitask":(.5,.5),
           "selective":(1.,0.), "mass_local":("mass",0.),"mass_shared":("mass",1.),
           "mass_half":("mass",.5),"mass_plugin":("mass",0.)}[method]
    energy = 0.
    for j in range(2):
        mu,s = fit(x,K,rho[j],idx,obs[:,j])
        if j==0 and method=="mass_plugin":
            s = np.zeros_like(s)
        energy = energy+mu[:,None]+s[:,None]*Z[:,j]
    # Learn the correction to the nominal charge estimate, without observing new SOC.
    correction = obs[:,2]-(.35-obs[:,:2].sum(axis=1)/x[idx,4])
    mu,s = fit(x,K,rho[1],idx,correction)
    return energy,.35-energy/x[:,4,None]+mu[:,None]+s[:,None]*Z[:,2]


def propose(method,x,K,idx,obs,rng,learn_failure=False):
    available = np.setdiff1d(np.arange(len(x)),idx)
    if method=="random":
        return int(rng.choice(available))
    valid = np.isfinite(obs).all(axis=1)
    if learn_failure:
        matched = x[:,2,None]==x[idx,2]
        success = (1+matched[:,valid].sum(axis=1))/(2+matched.sum(axis=1))
    idx,obs = np.asarray(idx)[valid],obs[valid]
    for c in (0,1):
        if not np.any(x[idx,0]==c):
            return int(rng.choice(available[x[available,0]==c]))
    E,G = posterior(method,x,K,idx,obs)
    feasible = obs[:,2]>=0
    prob = (G>=0).mean(axis=1)
    if feasible.any():
        best = obs[feasible,:2].sum(axis=1).min()
        score = (np.maximum(best-E,0)*(G>=0)).mean(axis=1)
    else:
        score = prob
    if not score[available].any():
        score = G.mean(axis=1) if not prob[available].any() else prob*E.std(axis=1)
    if learn_failure and score[available].min()>=0:
        score *= success
    return int(rng.choice(available[score[available]==max(score[available])]))


def initial(x,seed):
    rng = np.random.default_rng(seed)
    return [int(i) for c in (0,1) for i in rng.choice(np.where(x[:,0]==c)[0],2,replace=False)]


def experiment(km):
    x,y,audit = load(km)
    K = kernels(x)
    actual = y[:,:2].sum(axis=1)
    valid = np.isfinite(actual)
    best = np.where(y[:,2]>=0,actual,np.inf).min()
    audit.update(best_kWh=best, best_id=int(np.argmin(np.where(y[:,2]>=0,actual,np.inf))))
    scores, predictions = {}, {}
    for method in METHODS:
        paths = []
        for seed in (range(20,120) if km==102 else range(20)):
            idx = initial(x,seed)
            rng = np.random.default_rng(1000+seed)
            while len(idx)<16:
                idx.append(propose(method,x,K,idx,y[idx],rng))
            curve = np.minimum.accumulate(np.where(y[idx,2]>=0,actual[idx],np.inf))
            hits = np.where(curve<=1.01*best)[0]
            assert len(set(idx))==16
            paths.append(dict(seed=seed, ids=idx, failed=int((~valid[idx]).sum()),
                              first=int(hits[0]+1) if len(hits) else None,
                              best=[float(v) if np.isfinite(v) else None for v in curve]))
        scores[method] = dict(hits=sum(p["first"] is not None for p in paths),
                              capped_calls=float(np.mean([p["first"] or 16 for p in paths])),
                              no_feasible=sum(p["best"][-1] is None for p in paths),
                              paths=paths)
        if method=="random":
            continue
        predictions[method] = {}
        for n in (0,2):
            groups = []
            for group in np.unique(x[:,:2],axis=0):
                mask = (x[:,:2]==group).all(axis=1)
                test = np.where(mask & valid)[0]
                support = test[[0,-1]] if n else []
                idx = list(np.where(~mask & valid)[0])+list(support)
                test = np.setdiff1d(test,support)
                e,_ = posterior(method,x,K,idx,y[idx])
                lo,hi = np.quantile(e[test],[.05,.95],axis=1)
                groups.append(dict(group=group.tolist(), n=len(test), support=list(map(int,support)),
                                   mae=float(abs(e[test].mean(axis=1)-actual[test]).mean()),
                                   coverage=float(((lo<=actual[test])&(actual[test]<=hi)).mean())))
            predictions[method][str(n)] = groups
    return dict(audit=audit, scores=scores,predictions=predictions)


if __name__=="__main__":
    with threadpool_limits(1):
        data = {}
        for km in (100,110,95,105,102):
            if km==102 and len(list((ROOT/"native102").glob("*.jsonl")))<64:
                continue
            item = data[km] = experiment(km)
            print(km,item["audit"])
            for m,s in item["scores"].items():
                print(m, s["hits"],s["capped_calls"],s["no_feasible"])
        (ROOT/"replay.json").write_text(json.dumps(data,allow_nan=False,indent=1),encoding="utf-8")
