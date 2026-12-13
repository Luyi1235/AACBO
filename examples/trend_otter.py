"""v0.9: physical basis functions and v0.7 posterior model averaging."""
from math import isfinite

from aacbo import EffectFamily, Effects, Graph, Known, Learned
from examples.otter import CELLS


def trend(name, parents, unit, hypotheses, *, residual, scales, update=True, anchored=False):
    """Zero-mean slopes in response units; shared, random intercept or independent."""
    ones = (1.,)*(len(parents)+1)
    zeros = (0.,)*len(ones)
    # A possible systematic offset has the scale of the observation regularizer.
    nugget = .0025
    intercept = residual*nugget**.5 if anchored else unit
    offset = 0. if anchored else 1.-nugget*(residual/unit)**2
    choices = {"shared":(ones,1.), "offset":((offset,*ones[1:]),1.), "private":(zeros,0.)}
    sd = (intercept,)+(unit,)*len(parents)
    options = tuple(Effects(zeros,sd,*choices[h]) for h in hypotheses)
    family = EffectFamily(hypotheses,options,(1/len(options),)*len(options),update=update)
    return Learned(name,parents,scales,0.,residual,"effects",nugget,effects=family)


def trend_graph(base, km, mode="adaptive", *, basis="trend"):
    """v0.9 by default; free uses centered drag terms, corrected also anchors the intercept."""
    if basis not in ("trend","polar","anchored","corrected","free"):
        raise ValueError(basis)
    anchored = basis in ("anchored","corrected")
    if not isfinite(km) or km <= 0 or mode not in (
            "adaptive","private","shared","grouped","equal","binary","linear","flat_kernel"):
        raise ValueError("Invalid mission or trend policy")
    bounds = base.space.bounds
    if basis!="trend" and (bounds["speed"][0]<=0 or mode=="linear"):
        raise ValueError("Drag features require positive speed and a nonlinear trend")
    speed, climb = (sum(bounds[k])/2 for k in ("speed","climb"))
    width = (bounds["speed"][1]-bounds["speed"][0])/speed
    if width <= 0:
        width = 1.
    height_ratio = 600/(km*1000)
    packs = [(b,p) for b,d in base.space.branches.items() for p in d["parallel"]]
    kg = [120*1.42*CELLS[b][0]*p for b,p in packs]
    capacities = [120*3.6*CELLS[b][1]*p/1000 for b,p in packs]
    mass = 4127.804798157522+(min(kg)+max(kg))/2
    capacity = (min(capacities)+max(capacities))/2
    energy = .35*capacity
    parallel = sum(bounds["parallel"])/2

    def model(name, parents, unit, fraction, hypotheses):
        if mode in ("shared","private"):
            hypotheses = (mode,)
        elif mode=="grouped":
            hypotheses = ("shared",) if name in ("terminal","throttle_excess") else ("private",)
        elif mode=="binary":
            hypotheses = tuple(h for h in hypotheses if h!="offset")
        scales = (1.,)*len(parents)
        if name in ("terminal","throttle_excess") and mode!="flat_kernel":
            scales = tuple(height_ratio if p=="dh" else width for p in parents)
        return trend(name,parents,unit,hypotheses,residual=unit*fraction,scales=scales,
                     update=mode!="equal",anchored=anchored and name=="terminal")

    air = ("load","dv","curvature","interaction","dh")
    if mode=="linear":
        air = ("load","dv","dh")
    terminal = air if basis=="trend" else ("dynamic","induced","dh")
    if basis in ("corrected","free"):
        terminal = (*terminal,"curvature")
    # Uncentered terms let the measured energy level constrain both slopes.
    center = 0. if anchored else 1.
    drag = [
        Known("dynamic",("dv",),lambda v: (1+v)**2-center),
        Known("induced",("load","dv"),lambda u,v: (1+u)/(1+v)**2-center),
    ] if basis!="trend" else []
    nodes = [
        Known("load",("mass",),lambda m: ((4127.804798157522+m)/mass)**2-1),
        Known("dv",("speed",),lambda v: v/speed-1),
        Known("curvature",("dv",),lambda v: v*v/width),
        Known("interaction",("load","dv"),lambda m,v: m*v/width),
        Known("dh",("climb",),lambda h: (h/climb-1)*height_ratio),
        *drag,
        model("terminal",terminal,energy,.01,("shared","offset","private")),
        model("throttle_excess",air,1.,.01,("shared",)),
        Known("stress",("terminal","speed","parallel"),
              lambda t,v,p: (t/energy)**2*(v/speed)*(parallel/p)),
        Known("demand",("terminal",),lambda t:t/energy-1),
        Known("storage",("capacity",),lambda c:c/capacity-1),
        model("gap",("stress","demand","storage","dv","dh"),energy*.01,.1,("shared","private")),
        Known("usage",("energy","capacity"),lambda e,c:e/c-.35),
        model("soc_delta",("usage","dv","dh"),.001,.1,("private",)),
    ]
    return Graph(base.space,{b:[n for n in path if isinstance(n,Known)]+nodes
                             for b,path in base.paths.items()},base.objective,base.constraints)
