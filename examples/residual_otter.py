"""Terminal-energy alternatives for the v0.11 study. No changes to acquisition."""
from dataclasses import replace

from aacbo import EffectFamily, Graph


def residual_graph(base, *, structure="residual", scale="original"):
    """Start from the v0.10 adaptive graph; keep each hypothesis's marginal prior equal."""
    spec = base.specs["terminal"]
    family = spec.effects
    if family.names != ("shared","offset","private") or spec.parents != (
            "dynamic","induced","dh","curvature"):
        raise ValueError("Expected v0.10 adaptive terminal energy")
    common,offset,private = family.options
    residual = replace(common,residual_share=0.)
    options = dict(shared=common,offset=offset,residual=residual,private=private)
    names = {"original":family.names,"residual":("shared","offset","residual"),
             "fallback":("shared","offset","residual","private")}[structure]
    if scale=="quadratic" or isinstance(scale,float):
        lo,hi = base.space.bounds["speed"]
        width = 2*(hi-lo)/(hi+lo)
        sd = common.sd[0]*(width**2 if scale=="quadratic" else scale)
        if sd<=0:
            raise ValueError("Nonzero speed range required")
        # Preserve the absolute observation regularizer and offset prior.
        spec = replace(spec,sd=sd,nugget=spec.nugget*(spec.sd/sd)**2)
    elif scale!="original":
        raise ValueError(scale)
    new = replace(spec,effects=EffectFamily(names,tuple(options[k] for k in names),
                                           (1/len(names),)*len(names)))
    return Graph(base.space,{b:[new if n.name=="terminal" else n for n in nodes]
                             for b,nodes in base.paths.items()},base.objective,base.constraints)
