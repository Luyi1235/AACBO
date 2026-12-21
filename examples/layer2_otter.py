"""Selected layer-two terminal model for the Otter development studies."""
from dataclasses import replace

from aacbo import EffectFamily, Graph


def fixed_terminal_pair(graph):
    """Keep the supplied graph's physics and scales, mix two residual structures."""
    spec = graph.specs["terminal"]
    family = spec.effects
    if not isinstance(family, EffectFamily) or "shared" not in family.names:
        raise ValueError("Expected a terminal effect family with a shared trend")
    common = family.options[family.names.index("shared")]
    if common.residual_share != 1. or any(q != 1. for q in common.share):
        raise ValueError("Expected fully shared trend coefficients and residual")
    effects = replace(family, names=("shared", "residual"),
                      options=(common, replace(common, residual_share=0.)),
                      prior=(.5, .5), update=False, evidence_power=None)
    terminal = replace(spec, effects=effects)
    return Graph(graph.space, {b: [terminal if n.name=="terminal" else n for n in path]
                               for b,path in graph.paths.items()}, graph.objective, graph.constraints)
