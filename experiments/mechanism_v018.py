"""Frozen v0.18 suite for tempering sharing-hypothesis evidence.

New analytical tasks, design grid and seeds. No flight archives or v0.17 result
files are read. Truths are physically motivated stress functions, not RCAIDE.
"""
from dataclasses import replace
from functools import lru_cache
from itertools import product
import math

from aacbo import EffectFamily, Graph
from examples.otter import CELLS, problem
from examples.trend_otter import trend_graph
from examples.residual_otter import residual_graph

PACKS={"nmc":(130,150,170,190),"lfp":(195,225,255,285)}
SPEED=tuple(float(v) for v in range(55,72,2))
CLIMB=(2.0,2.5,3.0)
SEEDS=tuple(range(4200,4224))
INITIAL,BUDGET,DRAWS=4,16,128
FRACTION=.013
REVISION="v018-evidence-power-tempering"
TASKS=("shared_smooth","shared_cross","nmc_parasitic_drag","lfp_induced_drag",
       "nmc_climb_power","lfp_propulsor_rolloff","nmc_local_gain","lfp_local_loss")
# Task type, affected branch (both means truly shared), fixed physical amplitude.
DEFINITIONS={
 "shared_smooth":("smooth","both",0.),
 "shared_cross":("cross","both",1.25),
 "nmc_parasitic_drag":("parasite","nmc",3.2),
 "lfp_induced_drag":("induced","lfp",2.6),
 "nmc_climb_power":("climb","nmc",1.35),
 "lfp_propulsor_rolloff":("rolloff","lfp",.055),
 "nmc_local_gain":("local_gain","nmc",.04),
 "lfp_local_loss":("local_loss","lfp",.045),
}
TEMPERATURES=(0.,.1,.25,.5,.75,1.)
MODES=("shared","private","tau0","tau01","tau025","tau05","tau075","tau1")
MODE_POWER={"tau0":0.,"tau01":.1,"tau025":.25,"tau05":.5,"tau075":.75,"tau1":1.}


def grid():
 return [dict(branch=b,parallel=p,speed=v,climb=h)
         for b,levels in PACKS.items() for p,v,h in product(levels,SPEED,CLIMB)]


def response(task,p):
 kind,branch,a=DEFINITIONS[task]
 kg,_=CELLS[p["branch"]]
 mass=4127.804798157522+120.*1.42*kg*p["parallel"]
 v,h=p["speed"],p["climb"]
 s=v/63.
 u=(v-63.)/8.
 z=(mass-5350.)/500.
 c=(h-2.5)/.5
 terminal=28.*s*s+48.*(mass/5350./s)**2+170.*(s-1.)**2+.35*(h-2.5)
 throttle=.72+.43*(s-1.)+.14*c+.05*z
 eta=1.
 active=branch=="both" or p["branch"]==branch
 if active:
  if kind=="cross":
   terminal+=a*math.sin(1.15*u+.42*z)*math.cos(.9*c)
  elif kind=="parasite":
   terminal+=a*(max(u,0.)**2-.04)
  elif kind=="induced":
   terminal+=a*((1.+z)**2/(s*s)-1.)
  elif kind=="climb":
   terminal+=a*(.7*c+.25*c*c)
  elif kind=="rolloff":
   eta=1.-a*max(u,0.)**2
  elif kind=="local_gain":
   eta=1.+a*math.exp(-((v-59.)/1.8)**2-((h-2.75)/.38)**2)
  elif kind=="local_loss":
   eta=1.-a*math.exp(-((v-69.)/1.8)**2-((h-2.75)/.38)**2)
 if not .7<=eta<=1.3:
  raise ValueError("Invalid relative efficiency")
 terminal/=eta
 throttle/=eta
 gap=.65*(terminal/75.)**2*s
 if terminal<=0 or gap<0 or throttle<0:
  raise ValueError("Invalid analytical response")
 return dict(values=dict(terminal=float(terminal),gap=float(gap),soc_delta=0.,
                         throttle_excess=float(throttle-1.)))


@lru_cache(None)
def base_graph():
 root=problem("private",grid=True,domain=(PACKS.items(),SPEED,CLIMB))
 return residual_graph(trend_graph(root,100,basis="free"),
                       structure="fallback",scale=FRACTION)


@lru_cache(None)
def graphs():
 base=base_graph()
 spec=base.specs["terminal"]
 lookup=dict(zip(spec.effects.names,spec.effects.options))
 result={}
 for mode in MODES:
  if mode=="shared":
   names,options,prior=("shared",),(lookup["shared"],),(1.,)
   power=None
  elif mode=="private":
   names,options,prior=("private",),(lookup["private"],),(1.,)
   power=None
  else:
   names,options,prior=("shared","residual"),(lookup["shared"],lookup["residual"]),(.5,.5)
   power=MODE_POWER[mode]
  family=EffectFamily(names,options,prior,update=True,evidence_power=power)
  terminal=replace(spec,effects=family)
  result[mode]=Graph(base.space,
    {b:[terminal if n.name=="terminal" else n for n in path]
     for b,path in base.paths.items()},base.objective,base.constraints)
 return result


@lru_cache(None)
def data(task):
 if task not in TASKS: raise ValueError("Unknown task: "+task)
 base=base_graph()
 points=grid()
 bank=[response(task,p) for p in points]
 lookup={base.space.key(p):i for i,p in enumerate(points)}
 obs={i:base.observed(p,bank[i]["values"]) for i,p in enumerate(points)}
 valid={i:o[base.objective] for i,o in obs.items()
        if all(o[k]<=0. for k in base.constraints)}
 if len(points)!=216 or len(lookup)!=216 or not valid:
  raise ValueError("Invalid fixed grid or no feasible design: "+task)
 return base,points,bank,lookup,obs,valid
