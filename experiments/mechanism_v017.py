"""Frozen v0.17 synthetic out-of-development stress suite.

No flight archive or historical response is read. All ten task definitions,
designs and model settings are fixed before optimization. Physical motivation
does not make these analytical responses RCAIDE simulations.
"""
from dataclasses import replace
from functools import lru_cache
from itertools import product
import math

import numpy as np

from aacbo import EffectFamily, Graph, Known, Learned
from examples.otter import CELLS, problem
from examples.trend_otter import trend_graph
from examples.residual_otter import residual_graph
from experiments.route_transfer_v015 import scale_rule

PACKS = {"nmc": (125,145,165,185), "lfp": (200,232,264,296)}
SPEED = tuple(float(v) for v in range(56,73,2))
CLIMB = (2.,2.5,3.)
SEEDS = tuple(range(4100,4124))
INITIAL, BUDGET, DRAWS = 4,16,128
FRACTION = .013
REVISION = "v017-frozen-new-mechanism-tasks"
# kind, affected branch (or both), amplitude; no parameters fit to responses.
DEFINITIONS = {
    "shared_smooth": ("shared","both",0.),
    "shared_nonlinear": ("nonlinear","both",2.),
    "nmc_local_gain": ("local","nmc",-.065),
    "lfp_local_gain": ("local","lfp",-.065),
    "nmc_local_loss": ("local","nmc",.065),
    "lfp_local_loss": ("local","lfp",.065),
    "efficiency_slope": ("slope","nmc",.075),
    "mass_speed_coupling": ("coupling","lfp",.085),
    "climb_efficiency": ("climb","nmc",.055),
    "mixed_constraints": ("mixed","lfp",.08),
}
TASKS=tuple(DEFINITIONS)
MODES=("raw_shared","raw_private","raw_pair","raw_fixed",
       "domain_shared","domain_private","domain_pair","domain_fixed",
       "blackbox_mixed","blackbox_private")


def grid():
    return [dict(branch=b,parallel=p,speed=v,climb=h)
            for b,levels in PACKS.items() for p,v,h in product(levels,SPEED,CLIMB)]


def response(task,p):
    kind,branch,a=DEFINITIONS[task]
    kg,ah=CELLS[p["branch"]]
    m=4127.804798157522+120*1.42*kg*p["parallel"]
    v,h=p["speed"],p["climb"]
    s=v/64.
    u=(v-64.)/8.
    z=(m-5350.)/500.
    c=(h-2.5)/.5
    terminal=29.*s*s+45.*(m/5350./s)**2+165.*(s-1.)**2+.4*(h-2.5)
    # Positive common power demand and a mild shared out-of-basis term.
    throttle=.73+.45*(s-1.)+.13*c+.055*z
    eta=1.
    if branch in ("both",p["branch"]):
        if kind=="nonlinear":
            terminal+=a*math.sin(1.4*u+.6*z)*math.cos(.8*c)
        elif kind=="local":
            eta=1.-a*math.exp(-((v-66.)/2.2)**2-.3*c*c)
        elif kind=="slope":
            eta=1.-a*u
        elif kind=="coupling":
            eta=1.-a*z*u
        elif kind=="climb":
            eta=1.-a*c
        elif kind=="mixed":
            eta=1.-a*(.5*u+.4*c+.6*math.exp(-((v-62.)/2.5)**2))
    if not .7<=eta<=1.3:
        raise ValueError("Invalid relative efficiency")
    terminal/=eta
    throttle/=eta
    # Shared gap function; SOC accounting is exact in this synthetic suite.
    gap=.65*(terminal/75.)**2*s
    if terminal<=0 or gap<0 or throttle<0:
        raise ValueError("Invalid analytical response")
    return dict(values=dict(terminal=float(terminal),gap=float(gap),
                            soc_delta=0.,throttle_excess=float(throttle-1.)))


@lru_cache(None)
def base_graph():
    root=problem("private",grid=True,domain=(PACKS.items(),SPEED,CLIMB))
    return residual_graph(trend_graph(root,100,basis="free"),
                          structure="fallback",scale=FRACTION)


def blackbox(base,rho):
    # Conventional direct-output Matérn-5/2 GP control. No terminal/gap/SOC
    # intermediates or physical trend basis. Retains exactly known MTOW.
    # Input scales are fixed fractions of the legal design domain, not fitted
    # to unobserved responses. Mixed categorical rho=.5 or independent rho=0.
    paths={}
    for b,levels in PACKS.items():
        nodes=[
            Known("pack_coord",("parallel",),lambda p,lo=levels[0],hi=levels[-1]:(p-lo)/(hi-lo)),
            Known("speed_coord",("speed",),lambda v:(v-56.)/16.),
            Known("climb_coord",("climb",),lambda h:h-2.),
        ]
        parents=("pack_coord","speed_coord","climb_coord")
        nodes.extend(Learned(name,parents,(.5,.5,.5),mu,sd,rho=rho)
                     for name,mu,sd in (("energy",80.,20.),("reserve",0.,.2),
                                        ("throttle_excess",-.2,.25)))
        nodes.extend(n for n in base.paths[b] if n.name in ("mass","overweight"))
        paths[b]=nodes
    return Graph(base.space,paths,base.objective,base.constraints)


@lru_cache(None)
def graphs():
    base=base_graph()
    spec=base.specs["terminal"]
    lookup=dict(zip(spec.effects.names,spec.effects.options))
    scaled=tuple(scale_rule(base,grid())["scaled"])
    result={}
    for scale in ("raw","domain"):
        for kind in ("shared","private","pair","fixed"):
            names=("shared","residual") if kind in ("pair","fixed") else (kind,)
            options=tuple(replace(lookup[n],sd=scaled) if scale=="domain" else lookup[n]
                          for n in names)
            family=EffectFamily(names,options,(1./len(names),)*len(names),update=kind!="fixed")
            terminal=replace(spec,effects=family)
            result[scale+"_"+kind]=Graph(base.space,
                {b:[terminal if n.name=="terminal" else n for n in path]
                 for b,path in base.paths.items()},base.objective,base.constraints)
    result.update(blackbox_mixed=blackbox(base,.5),blackbox_private=blackbox(base,0.))
    return result


@lru_cache(None)
def data(task):
    base=base_graph()
    points=grid()
    bank=[response(task,p) for p in points]
    lookup={base.space.key(p):i for i,p in enumerate(points)}
    obs={i:base.observed(p,bank[i]["values"]) for i,p in enumerate(points)}
    valid={i:o[base.objective] for i,o in obs.items()
           if all(o[k]<=0 for k in base.constraints)}
    if len(points)!=216 or len(lookup)!=216 or not valid:
        raise ValueError("Invalid fixed grid or no feasible design: "+task)
    return base,points,bank,lookup,obs,valid


def observation(mode,bank,obs,i):
    if mode.startswith("blackbox"):
        return dict(values={k:obs[i][k] for k in ("energy","reserve","throttle_excess")})
    return bank[i]
