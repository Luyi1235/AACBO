"""Offline model comparison. No acquisition or change to the optimizer."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from aacbo.gp import MechanismGP, matern
from aacbo.graph import Posterior
from examples.pilot import case, SHIFTS


OUT = Path(__file__).resolve().parents[1]/"results/structure"
FAMILIES = ("same", "bias", "short")
MODES = ("private", "pooled", "reserve", "same", "bias", "short", "multi", "matched")


def kernel(x, y, same, rho, shape, share=True):
    base = matern(x, y)
    if shape == "same":
        residual = base
    elif shape == "short":
        residual = matern(2*x, 2*y)
    elif shape == "bias":
        residual = 1.
    else:
        raise ValueError(shape)
    return rho*base*(1. if share else same) + (1-rho)*residual*same


class Component:
    """Prediction-only joint GP conditional on one structure and variance fraction."""
    def __init__(self, spec, x, labels, y, rho, shape, share):
        self.spec, self.x, self.labels = spec, x, labels
        self.args = rho, shape, share
        K = kernel(x,x,labels[:,None] == labels,*self.args)
        self.L = cholesky(K+np.eye(len(y))*spec.nugget,lower=True)
        z = (y-spec.mean)/spec.sd
        self.alpha = cho_solve((self.L,True),z)
        self.loglike = -.5*z@self.alpha - np.log(self.L.diagonal()).sum()

    def project(self, inputs, group):
        k = kernel(self.x, inputs/self.spec.scales, self.labels[:,None]==group, *self.args)
        w = solve_triangular(self.L,k,lower=True)
        return (self.spec.mean+self.spec.sd*(self.alpha@k),
                self.spec.sd*np.sqrt(np.maximum(0.,1.-(w*w).sum(axis=0))),w)


class Ensemble:
    """All shapes use the same marginal prior over rho; endpoints use the base kernel."""
    predict = MechanismGP.predict
    assignments = MechanismGP.assignments

    def __init__(self, spec, samples, mode):
        x, labels, y = map(np.asarray,zip(*samples))
        self.components = []
        log_weights = []
        for rho in MechanismGP.GRID:
            shapes = FAMILIES if mode in ("multi","matched") else (mode,)
            if rho in (0.,1.):
                shapes = ("same",)
            for shape in shapes:
                c = Component(spec, x/spec.scales, labels, y, rho, shape, mode!="matched")
                self.components.append(c)
                log_weights.append(c.loglike-np.log(len(shapes)))
        self.weights = softmax(log_weights)


def fit(graph, train, mode, seed):
    models = {}
    for name,spec in graph.specs.items():
        samples = [([o[p] for p in spec.parents],o["branch"],o[name]) for o in train]
        method = mode
        if mode in ("fixed","hybrid"):
            if name in ("terminal","throttle_excess"):
                method = "pooled"
            else:
                method = "private" if mode=="fixed" else "multi"
        if method == "reserve":
            models[name] = MechanismGP(spec,samples)
        elif method in ("private","pooled"):
            base = replace(spec,rho=float(method=="pooled"),local=None)
            models[name] = MechanismGP(base,samples)
        else:
            models[name] = Ensemble(spec,samples,method)
    return Posterior(graph,models,256,seed)


def split(label):
    graph, raw, _, _ = case("common" if label=="offset" else label,"reserve")
    names = ("branch","x") if "y" in graph.specs else ("branch","parallel","speed","climb")
    records = []
    for k,r in raw.items():
        if "values" not in r:
            raise ValueError("Unexpected failed response")
        d = dict(zip(names,k))
        obs = graph.observed(d,r["values"])
        if label=="offset":
            obs["y"] += {"a":-.6,"b":0.,"c":.6}[k[0]]
        records.append((d,obs))
    branches = list(graph.paths)
    ids = [np.array([i for i,(d,_) in enumerate(records) if d["branch"]==b]) for b in branches]
    for seed in range(400,412):
        rng = np.random.default_rng(seed)
        order = [rng.permutation(a) for a in ids]
        for n in (2,4,6):
            yield graph,records,np.concatenate([a[:n] for a in order]),f"n{n}",seed
    if "y" not in graph.specs:
        for j in range(4):
            train = []
            for a in ids:
                packs = sorted({records[i][0]["parallel"] for i in a})
                train.extend(i for i in a if records[i][0]["parallel"] != packs[j])
            yield graph,records,np.array(train),"pack",j


def score(y, mu, sd):
    err = np.asarray(y)-mu
    return np.column_stack((abs(err), (abs(err) <= 1.644854*sd), 3.289708*sd,
                            .5*np.log(2*np.pi*sd**2)+.5*(err/sd)**2))


def evaluate(post, test):
    results = {}
    for b in post.graph.paths:
        selected = [(d,o) for d,o in test if d["branch"]==b]
        for name,spec in post.graph.specs.items():
            inputs = np.array([[o[p] for p in spec.parents] for _,o in selected])
            mu,sd = post.models[name].predict(inputs,b)
            obs_sd = np.sqrt(sd**2+spec.nugget*spec.sd**2)
            results.setdefault(name,[]).append(score([o[name] for _,o in selected],mu,obs_sd))
        if post.graph.objective == "energy":
            draws = post.sample([d for d,_ in selected])
            for name in ("energy","reserve"):
                truth = [o[name] for _,o in selected]
                v = draws[name]
                results.setdefault(name,[]).append(score(truth,v.mean(axis=1),v.std(axis=1)))
            ok = np.logical_and.reduce([draws[k]<=0 for k in post.graph.constraints]).mean(axis=1)
            actual = [all(o[k]<=0 for k in post.graph.constraints) for _,o in selected]
            results.setdefault("brier",[]).append((ok-actual)**2)
    return {k:np.concatenate(v).mean(axis=0).tolist() for k,v in results.items()}


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    rows = []
    for label in ("offset", *SHIFTS, "95","102","105","108"):
        for graph,records,idx,group,seed in split(label):
            test = [r for i,r in enumerate(records) if i not in idx]
            assert len(idx)==len(set(idx)) and test
            train = [records[i][1] for i in idx]
            modes = MODES if "y" in graph.specs else MODES+("fixed","hybrid")
            scores = {m:evaluate(fit(graph,train,m,seed),test) for m in modes}
            rows.append(dict(label=label,group=group,seed=seed,train=idx.tolist(),scores=scores))
        print(label, len(rows), flush=True)
    (OUT/"folds.json").write_text(json.dumps(rows,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
