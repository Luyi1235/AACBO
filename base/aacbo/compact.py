"""Three sharing hypotheses, with a common empirical scale at each node."""
from dataclasses import replace

import numpy as np

from .effects import EffectFamily, Effects


POLICIES = ("compact", "shared", "private", "offset", "equal", "binary", "scalar", "isolated")


class Isolated:
    """Control: each branch estimates even its nuisance scales in isolation."""
    def __init__(self, spec, x, labels, y, matern):
        from .effects import EffectGP
        self.models = {}
        self.parts = {}
        for branch in [None, *np.unique(labels)]:
            mask = labels == branch if branch is not None else np.zeros(len(y), dtype=bool)
            fitted, origin = standardized(replace(spec, compact="private"), x[mask], y[mask])
            node = replace(fitted, effects=fitted.effects.options[0])
            self.models[branch] = EffectGP(node, x[mask], labels[mask], y[mask], matern, origin)

    def project(self, inputs, group):
        return self.models.get(group, self.models[None]).project(inputs, group)

    def pair(self, a, b, left, right):
        if left == right:
            return self.models.get(left, self.models[None]).pair(a, b, left, right)
        return (*self.project(a,left)[:2], *self.project(b,right)[:2], np.zeros(len(a)))

    @staticmethod
    def _correlation(left, right):
        return float(left == right)


def standardized(spec, x, y):
    """Fit nuisance scales once, using the same paid data for all hypotheses."""
    origin = x.mean(axis=0) if len(x) else np.zeros(len(spec.parents))
    span = np.ptp(x, axis=0) if len(x) else np.zeros_like(origin)
    scales = np.where(span > 0., span, spec.scales)
    mean = float(y.mean()) if len(y) else spec.mean
    scale = float(y.std()) if len(y) and np.ptp(y) > 0 else spec.sd
    sd = (scale, *(scale/scales).tolist())
    ones, zeros = (1.,)*len(sd), (0.,)*len(sd)
    choices = {
        "shared": (ones, 1.),
        "offset": ((0., *ones[1:]), 1.),
        "private": (zeros, 0.),
    }
    if spec.compact == "scalar":
        choices = {str(q): ((q,)*len(sd), q) for q in (0., .25, .5, .75, 1.)}
    elif spec.compact == "binary":
        del choices["offset"]
    elif spec.compact in choices:
        choices = {spec.compact: choices[spec.compact]}
    options = tuple(Effects(zeros, sd, share, rho) for share,rho in choices.values())
    family = EffectFamily(tuple(choices), options, (1/len(options),)*len(options),
                          update=spec.compact != "equal")
    fitted = replace(spec, scales=tuple(scales.tolist()), mean=mean, sd=scale,
                     rho="effects", effects=family, compact=None)
    return fitted, origin
