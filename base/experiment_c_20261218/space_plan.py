"""DEV only. Generate paired nine-variable designs without running RCAIDE."""
import math
import random
from collections import Counter

from .plan import CELLS, segments
from .wing_run import BASE

STAGES = dict(shape=24, mesh=24, limits=16, joint=32)
GRIDS = {10:[10,5], 16:[16,8], 20:[20,10]}
TARGET = "terminal_kWh"


def wing(area, ar, taper, eta, twist, dummy=False):
    assert 36 <= area <= 42 and 9 <= ar <= 11 and .55 <= taper <= 1
    assert -5 <= twist <= 0 and (eta is None) == (taper == 1)
    assert not dummy or taper == 1
    k = .35 if dummy else (eta or 0.)
    assert 0 <= k <= .5
    b = math.sqrt(area*ar)
    a = k + (1-k)*(1+taper)/2
    root = area/(b*a)
    mac = root*(k+(1-k)*(1+taper+taper**2)/3)/a
    stations = [[0.,1.,3.]]
    if k:
        stations.append([k,1.,3.+k*twist])
    stations.append([1.,taper,3.+twist])
    # Independent segment integration of projected area and chord squared.
    moments = [0.,0.]
    for (u,c,_),(v,d,_) in zip(stations,stations[1:]):
        moments[0] += b*(v-u)*root*(c+d)/2
        moments[1] += b*(v-u)*root**2*(c*c+c*d+d*d)/3
    assert abs(moments[0]-area)<1e-9 and abs(moments[1]/area-mac)<1e-9
    return dict(span=b,root=root,tip=root*taper,mac=mac,stations=stations)


def design():
    jobs = []
    def pair(stage,case,*,area=39.,ar=BASE,taper=1.,eta=None,twist=-3.,dummy=False,
             grid=10,speed=64.5,rate=3.,pack=(145,230),guess=None):
        assert 55 <= speed <= 74 and 1.8 <= rate <= 4
        geometry = wing(area,ar,taper,eta,twist,dummy)
        cruise = 102000-5000-sum(750*math.sqrt((speed/w)**2-1) for w in (rate,1.5))
        assert cruise > 0
        block = []
        for d,p in zip(("nmc","lfp"),pack,strict=True):
            assert p%5==0 and (115<=p<=190 if d=="nmc" else 170<=p<=285)
            j = dict(stage=stage,case=case,uid=f"{stage}_{case}_{d}",chem=d,parallel=p,
                     area=area,ar=ar,taper=taper,eta=eta,twist=twist,geometry=geometry,
                     speed=speed,climb1=rate,climb2=None,switch_fraction=None,
                     grid=GRIDS[grid],points=9,guess=guess,fixed_health=True,
                     capacity_kWh=p*120*3.6*CELLS[d][1]/1000)
            j["legs"] = segments(dict(**j,height_m=750.,km=102.,cruise_m=cruise))
            block.append(j)
        jobs.extend(block if len(jobs)%4==0 else block[::-1])

    shapes = dict(ref={},dummy=dict(dummy=True),trap=dict(taper=.7,eta=0.),
                  knee=dict(taper=.7,eta=.35),tip5=dict(twist=-5.),tip0=dict(twist=0.),
                  edge=dict(taper=.55,eta=0.),half=dict(taper=.7,eta=.5),
                  S36=dict(area=36.),S42=dict(area=42.),AR9=dict(ar=9.),AR11=dict(ar=11.))
    for name,args in shapes.items():
        pair("shape",name,**args)
    for name,speed in (("v55",55.),("v70",70.),("v73",73.),("v74",74.)):
        pair("limits",name,speed=speed,rate=2.4)
    pair("limits","v73warm",speed=73.,rate=2.4,guess=.8)
    pair("limits","slowclimb",rate=1.8)
    pair("limits","fastclimb",rate=4.)
    pair("limits","v74fast",speed=74.,rate=4.)

    rng = random.Random(91027)
    def lhs():
        column = [(i+rng.random())/16 for i in range(16)]
        rng.shuffle(column)
        return column
    for i,(s,r,l,h,t,v,w,n,p) in enumerate(zip(*(lhs() for _ in range(9)))):
        taper,eta = (1.,None) if i%4==0 else (.55+.45*l,0. if i%4==1 else .5*h)
        pair("joint",f"{i:02}",area=36+6*s,ar=9+2*r,taper=taper,eta=eta,twist=-5+5*t,
             speed=55+19*v,rate=1.8+2.2*w,pack=(115+5*int(16*n),170+5*int(24*p)))
    for grid in (16,20):
        for name in ("ref","trap","knee","tip5","S42","AR11"):
            pair("mesh",f"{name}_{grid}",grid=grid,**shapes[name])
    assert Counter(j["stage"] for j in jobs)==STAGES
    assert len({j["uid"] for j in jobs})==len(jobs)
    return jobs
