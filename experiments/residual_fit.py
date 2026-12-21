"""One shared residual amplitude from prequential Gaussian scores on two old routes."""
from experiments.launch_v010 import bind
if __name__=="__main__":
    bind()

import numpy as np
from scipy.optimize import minimize_scalar
from experiments.residual import archive,OUT,write


def fit(labels=(97,109)):
    labels = tuple(labels)
    kernels,base,targets = [],[],[]
    for km in labels:
        g,pts,bank,_,_,_,old = archive(km)
        spec = g.specs["terminal"]
        model = g.fit([],128,1).models["terminal"].components[0]
        unit = model.effects.sd[0]
        for row in old:
            rows = [g.observed(pts[i],bank[i]["values"]) for i in row["ids"]]
            x = np.array([[r[k] for k in spec.parents] for r in rows])
            f = model.features(x)
            base.append(f@f.T+np.eye(len(x))*spec.nugget*(spec.sd/unit)**2)
            kernels.append(model.matern(x/spec.scales,x/spec.scales))
            targets.append([r["terminal"]/unit for r in rows])
    def loss(log_fraction):
        L = np.linalg.cholesky(np.array(base)+np.exp(2*log_fraction)*np.array(kernels))
        z = np.linalg.solve(L,np.array(targets)[...,None])[...,0]
        return float(np.mean((.5*z*z+np.log(L.diagonal(axis1=1,axis2=2)))[:,4:]))
    opt = minimize_scalar(loss,bracket=(-5.,-3.))
    assert opt.success
    return dict(fraction=float(np.exp(opt.x)),labels=list(labels),n=len(targets)*8,
                score=opt.fun,baseline=loss(np.log(.01)))


if __name__=="__main__":
    result = fit()
    print(result)
    write(OUT/"fit.json",result)
