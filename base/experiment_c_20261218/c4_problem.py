"""Experiment C pilot: shared input design, a single FLOPS Complex MDA and four policies."""
from dataclasses import replace
import math
import random
from .space_plan import wing, CELLS, segments

SEED, INIT, BUDGET = 20261217, 12, 48
METHODS = ("AACBO", "MixedBO", "GA", "Random")
LEVELS = {"nmc": tuple(range(115,191,5)), "lfp": tuple(range(170,286,5))}
BOUNDS = dict(area=(36.,42.), ar=(9.,11.), taper=(.55,1.), eta=(0.,.5),
              twist=(-5.,0.), speed=(55.,74.), climb=(1.8,4.))
LIMITS = dict(overweight=5670., reserve=.35, throttle=1.)


def decode(branch, u):
    levels = LEVELS[branch]
    x = dict(branch=branch, parallel=levels[min(len(levels)-1,int(u[0]*len(levels)))])
    for (k,(lo,hi)), z in zip(BOUNDS.items(),u[1:],strict=True):
        x[k] = lo+(hi-lo)*z
    if x["taper"] == 1.:
        x["eta"] = 0.
    return x


def initial():
    rng = random.Random(SEED)
    n = INIT//2
    rows = []
    for branch in LEVELS:
        cols = []
        for _ in range(1+len(BOUNDS)):
            col = [(i+rng.random())/n for i in range(n)]
            rng.shuffle(col)
            cols.append(col)
        block = [decode(branch,u) for u in zip(*cols)]
        # Include the two lower-dimensional cases explicitly, once per battery.
        rect = max(block,key=lambda x:x["taper"])
        rect.update(taper=1.,eta=0.)
        min((x for x in block if x is not rect),key=lambda x:x["eta"])["eta"]=0.
        rows.extend(block)
    rng.shuffle(rows)
    return rows


def job(x,uid):
    b,p,v,c = x["branch"],x["parallel"],x["speed"],x["climb"]
    assert p in LEVELS[b] and all(lo<=x[k]<=hi for k,(lo,hi) in BOUNDS.items())
    eta = None if x["taper"]==1. else x["eta"]
    assert eta is not None or x["eta"]==0.
    g = wing(x["area"],x["ar"],x["taper"],eta,x["twist"])
    cruise = 97000-750*sum(math.sqrt((v/w)**2-1) for w in (c,1.5))
    assert cruise>0
    j = dict(x, uid=uid,chem=b,eta=eta,geometry=g,climb1=c,climb2=None,switch_fraction=None,
             grid=[20,10],points=9,guess=None,fixed_health=True,capacity_kWh=p*120*3.6*CELLS[b][1]/1000)
    j["legs"] = segments(dict(j,height_m=750.,km=102.,cruise_m=cruise))
    return j


def evaluate(j):
    # Process-local hooks keep the archived space96 adapter and RCAIDE source immutable.
    from unittest.mock import patch
    from . import space_mda as mda
    from RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Conventional.General_Aviation import FLOPS
    setup,weight = mda.ref.analyses_setup,FLOPS.compute_wing_weight
    calls = []
    def configure(configs):
        a = setup(configs)
        a.base.weights.settings.FLOPS.fidelity = "Complex"
        return a
    def checked(v,w,pod,fidelity,settings,n):
        assert fidelity=="Complex" and settings.FLOPS.strut_braced_wing_factor==0.
        mass = weight(v,w,pod,fidelity,settings,n,number_of_integration_stations=50)
        calls.append(float(mass))
        return mass
    with patch.object(mda.ref,"analyses_setup",configure), patch.object(FLOPS,"compute_wing_weight",checked):
        r = mda.evaluate(j)
    assert calls and abs(calls[-1]-r["wing_kg"])<1e-6
    assert abs(r["pack_kg"]-120*1.42*CELLS[j["chem"]][0]*j["parallel"])<.01
    r.update(fidelity="Complex",wing_calls_kg=calls)
    return r


def record(x,r):
    valid = not r["flags"]
    cons = dict(overweight=r["kg"]-5670., reserve=.65-r["min_soc"],
                throttle=max(-r["throttle_min"],r["throttle_max"]-1.))
    assert r["feasible"] == (valid and max(cons.values())<=0)
    return dict(design=x, status="complete" if valid else "failed", feasible=r["feasible"],
                constraints=cons if valid else {},objective=r["objective_kWh"],
                airframe=r["kg"]-r["pack_kg"], capacity=r["capacity_kWh"])


def wing_family(x,u):
    # The zero-measure rectangular and simple trapezoid cases remain searchable.
    if u<1/6:
        x.update(taper=1.,eta=0.)
    elif u<2/6:
        x["eta"]=0.
    return x


def heuristic(method,rows):
    rng = random.Random(SEED+len(rows))
    def fresh():
        return wing_family(decode(rng.choice(list(LEVELS)),[rng.random() for _ in range(8)]),rng.random())
    if method=="Random":
        return fresh()
    assert method=="GA"
    def rank(r):
        if r["status"]!="complete":
            return (2,0.,0.)
        vio=sum(max(0.,r["constraints"][k]/s) for k,s in LIMITS.items())
        return (int(vio>0),vio,r["objective"])
    pop = sorted(rows,key=rank)[:INIT]
    def parent():
        x=min(rng.sample(pop,2),key=rank)["design"]
        levels=LEVELS[x["branch"]]
        return [x["branch"],(levels.index(x["parallel"])+.5)/len(levels),
                *((x[k]-a)/(b-a) for k,(a,b) in BOUNDS.items())]
    for _ in range(100):
        a,b=parent(),parent()
        child=[rng.choice(pair) for pair in zip(a,b)]
        for i in range(len(child)):
            if rng.random()<1/len(child):
                child[i]=rng.random() if i else ("lfp" if child[i]=="nmc" else "nmc")
        x=decode(child[0],child[1:])
        if not any(x==r["design"] for r in rows):
            return x
    return fresh()


def graph(method,rows):
    import numpy as np
    from aacbo import Space,Real,Graph,Known,Learned
    from examples.layer2_otter import fixed_terminal_pair
    from examples.trend_otter import trend
    dims = {b:dict(parallel=levels,**{k:Real(*ab) for k,ab in BOUNDS.items()})
            for b,levels in LEVELS.items()}
    class WingSpace(Space):
        def pool(self,rng,per_stratum,seen,centers=None,**opts):
            points=super().pool(rng,per_stratum,seen,centers,**opts)
            for x in points:
                wing_family(x,rng.random())
            return list({self.key(x):x for x in points if self.key(x) not in seen}.values())
    space = WingSpace(dims,legal=lambda x:x["taper"]<1 or x["eta"]==0)
    def online(name,keys,rho):
        y = [r["values"][name] for r in rows if r["status"]=="complete"]
        sd = float(np.std(y))
        return Learned(name,keys,(.5,)*len(keys),float(np.mean(y)),sd if sd>1e-12 else 1.,rho=rho)

    paths={}
    for branch,levels in LEVELS.items():
        bounds = dict(parallel=(min(levels),max(levels)),**BOUNDS)
        norm = [Known(k+"_n",(k,),lambda x,a=a,b=b:(x-a)/(b-a)) for k,(a,b) in bounds.items()]
        if method=="MixedBO":
            keys=tuple(n.name for n in norm)
            paths[branch]=norm+[online(name,keys,"auto") for name in ("terminal",*LIMITS)]
            continue
        # Physical port trend: qS, W²/(q S AR), climb, curvature and planform.
        # Only the current trajectory supplies the geometry-dependent non-pack mass.
        kg,ah=CELLS[branch]
        width=19/64.5
        h=750/102000
        capacities=[p*120*3.6*CELLS[b][1]/1000 for b,ps in LEVELS.items() for p in ps]
        unit=.35*(min(capacities)+max(capacities))/2
        inputs=("dynamic","induced","dh","curvature","taper_loss","knee","twist_rad","area_ratio","ar_ratio")
        scales=(width,width,h,width,.45,.225,math.radians(5),6/39,.2)
        terminal=trend("terminal",inputs,unit,("shared",),residual=unit*width**2,scales=scales)
        # Same cold-start quadratic scale and range floor, no historical response constants.
        eff=terminal.effects.options[0]
        spans=(1.,1.,h*2.2/2.9,width/4,*scales[4:])
        sd=(unit,*(max(unit,terminal.sd/s) for s in spans))
        terminal=replace(terminal,effects=replace(terminal.effects,options=(replace(eff,sd=sd),)),
                         nugget=.0025*(.01/width**2)**2)
        paths[branch]=norm+[
            Known("pack",("parallel",),lambda p,k=kg:p*120*1.42*k),
            Known("capacity",("parallel",),lambda p,a=ah:p*120*3.6*a/1000),
            Known("knee",("eta","taper"),lambda e,t:e*(1-t)),
            Known("knee_n",("knee",),lambda k:k/.225),
            online("airframe",("area_n","ar_n","taper_n","knee_n"),1.),
            Known("mass",("airframe","pack"),lambda a,p:a+p),
            Known("overweight",("mass",),lambda m:m-5670),
            Known("dynamic",("speed","area"),lambda v,s:(v/64.5)**2*s/39-1),
            Known("induced",("mass","dynamic","ar"),lambda m,d,a:(m/5670)**2/(1+d)*10/a-1),
            Known("dh",("climb",),lambda c:(c/2.9-1)*h),
            Known("curvature",("speed",),lambda v:(v/64.5-1)**2/width),
            Known("taper_loss",("taper",),lambda t:1-t),
            Known("twist_rad",("twist",),lambda t:t*math.pi/180),
            Known("area_ratio",("area",),lambda s:s/39-1),
            Known("ar_ratio",("ar",),lambda a:a/10-1),
            terminal,
            Known("usage",("terminal","capacity"),lambda j,c:j/c-.35),
            online("soc_delta",("usage","speed_n","climb_n"),0.),
            Known("reserve",("usage","soc_delta"),lambda u,d:u+d),
            online("throttle",("dynamic","induced","climb_n","speed_n"),1.)]
    g=Graph(space,paths,"terminal",LIMITS)
    return fixed_terminal_pair(g) if method=="AACBO" else g


def propose(method,rows):
    if method in ("GA","Random"):
        return heuristic(method,rows),dict(phase=method)
    from aacbo import Config
    from aacbo.search import select
    history=[]
    for r in rows:
        values={}
        if r["status"]=="complete":
            c=r["constraints"]
            values=dict(terminal=r["objective"],**c) if method=="MixedBO" else dict(
                terminal=r["objective"],airframe=r["airframe"],throttle=c["throttle"],
                soc_delta=c["reserve"]-(r["objective"]/r["capacity"]-.35))
        history.append(dict(r,values=values))
    assert sum(r["status"]=="complete" for r in rows)>=4
    g=graph(method,history)
    for r in history:
        if r["values"]:
            o=g.observed(r["design"],r["values"])
            assert all(abs(o[k]-r["constraints"][k])<1e-6 for k in LIMITS)
    best=min((r["objective"] for r in rows if r["feasible"]),default=None)
    cfg=Config(seed=SEED,initial=INIT,budget=BUDGET,draws=128,candidates=512,refine=2)
    x,detail=select(g,history,best,cfg)
    if method=="AACBO":
        assert detail["weights"]["terminal"]==[.5,.5]
    return x,detail
