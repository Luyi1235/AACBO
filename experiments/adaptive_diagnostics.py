"""Known-structure positive/negative controls and retrospective coverage check."""
import json
import numpy as np

from aacbo.gp import MechanismGP
from experiments.adaptive import OUT, graph, init, splits, predict


def identify():
    spec = graph(95,"adaptive",1.).specs["terminal"]
    rng = np.random.default_rng(242)
    results = {}
    for name, bias, slope in (("shared",0.,0.), ("small",.044,0.),
                              ("offset",.12,0.), ("load",.044,.25)):
        results[name] = {}
        for n in (2,4,6,18):
            weights = []
            evidence = []
            for _ in range(100):
                samples = []
                for x in np.linspace(-1,1,n):
                    for b, sign in (("nmc",-1),("lfp",1)):
                        y = 79*95/102 + 5*95/102*x + .1*x*x
                        y += sign*(bias+slope*x)/2 + rng.normal(0,.04)
                        samples.append(([x,0.,0.,0.,0.],b,y))
                model = MechanismGP(spec,samples)
                weights.append(model.weights)
                evidence.append(model.compare("load","offset")["supported"] if name=="load"
                                else model.compare("offset","shared")["supported"])
            results[name][n] = dict(mean=np.mean(weights,axis=0).tolist(),
                                    top=np.bincount(np.argmax(weights,axis=1),minlength=4).tolist(),
                                    evidence={k:evidence.count(k) for k in ("shared","offset","load")},
                                    undecided=evidence.count(None))
    return results


def retrospective(scale):
    results = {}
    for km in (98,106):
        results[km] = {}
        for mode in ("adaptive","calibrated"):
            folds = [predict(km,s,t,mode,scale) for s in range(800,832) for t in splits(km,s)]
            results[km][mode] = {k:float(np.mean([r[k] for r in folds])) for k in folds[0]}
    return results


if __name__ == "__main__":
    init()
    scale = json.loads((OUT/"calibration.json").read_text())["scale"]
    out = dict(structure=identify(), previous=retrospective(scale))
    (OUT/"diagnostics.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    for k,d in out["structure"].items():
        print(k,[(v["top"],v["evidence"],v["undecided"]) for v in d.values()])
    print(out["previous"])
