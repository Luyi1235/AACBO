"""Paired, resumable v0.18 evidence-power experiment."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
 os.environ[key]="1"

import numpy as np
import scipy
from aacbo import Config, Optimizer
from experiments import mechanism_v018 as m
from experiments.validate_mechanism_v013 import ROOT,_score,_worker_init,read,write

OUT=ROOT/"results"/"validation_v018"/"evidence_power"
BOOT=10000


def config(seed):
 return Config(seed=int(seed),initial=m.INITIAL,budget=m.BUDGET,draws=m.DRAWS,
               refine=0,strata_limit=128,candidates=512)


def replay(task,seed,mode):
 base,points,bank,lookup,obs,valid=m.data(task)
 graph=m.graphs()[mode]
 opt=Optimizer(graph,config(seed),revision=m.REVISION)
 opt.run(lambda p,i:bank[lookup[base.space.key(p)]])
 ids=[lookup[base.space.key(r["design"])] for r in opt.history]
 for j,(i,row) in enumerate(zip(ids,opt.history)):
  if (row["detail"]["candidates"]!=len(points)-j
      or row["objective"]!=obs[i][base.objective]
      or row["feasible"]!=(i in valid)):
   raise ValueError((task,seed,mode,j,"candidate/response mismatch"))
 return dict(ids=ids,**_score(ids,valid,min(valid.values()),m.BUDGET),
             selection_s=float(sum(r["selection_s"] for r in opt.history)),
             terminal_weights=[r["detail"].get("structures",{}).get("terminal",{})
                               for r in opt.history[m.INITIAL:]])


def validate(row,task,seed):
 _,points,_,_,_,valid=m.data(task)
 expected=dict(task=task,seed=seed,revision=m.REVISION,budget=m.BUDGET,
               draws=m.DRAWS,grid_size=len(points),feasible_grid=len(valid),
               optimum=min(valid.values()))
 if any(row.get(k)!=v for k,v in expected.items()) or set(row["runs"])!=set(m.MODES):
  raise ValueError("Checkpoint metadata/methods mismatch")
 start=row["runs"]["shared"]["ids"][:m.INITIAL]
 for mode,run in row["runs"].items():
  ids=run["ids"]
  if (len(ids)!=m.BUDGET or len(set(ids))!=len(ids) or ids[:m.INITIAL]!=start
      or any(type(i) is not int or not 0<=i<len(points) for i in ids)):
   raise ValueError("Unpaired or invalid trajectory")
  if any(run.get(k)!=v for k,v in _score(ids,valid,min(valid.values()),m.BUDGET).items()):
   raise ValueError("Invalid score")
  if not math.isfinite(run["selection_s"]) or run["selection_s"]<0:
   raise ValueError("Invalid selection time")
  steps=run["terminal_weights"]
  if len(steps)!=m.BUDGET-m.INITIAL:
   raise ValueError("Incomplete posterior weights")
  names=set(m.graphs()[mode].specs["terminal"].effects.names)
  for step in steps:
   if set(step)!=names:
    raise ValueError("Unexpected hypothesis names")
   if (not all(math.isfinite(x["weight"]) and 0<=x["weight"]<=1
               and math.isfinite(x["log_evidence"]) for x in step.values())
       or not math.isclose(sum(x["weight"] for x in step.values()),1.,abs_tol=1e-12)):
    raise ValueError("Invalid posterior weights")
   if mode=="tau0" and any(abs(x["weight"]-.5)>1e-12 for x in step.values()):
    raise ValueError("Zero evidence power must remain equal-weight")
 return row


def block(job):
 root,task,seed=job
 path=root/task/f"{seed}.json"
 if path.exists():
  validate(read(path),task,seed)
  return task,seed
 _,points,_,_,_,valid=m.data(task)
 row=dict(task=task,seed=seed,revision=m.REVISION,budget=m.BUDGET,
          draws=m.DRAWS,grid_size=len(points),feasible_grid=len(valid),
          optimum=min(valid.values()),
          runs={mode:replay(task,seed,mode) for mode in m.MODES})
 validate(row,task,seed)
 write(path,row)
 return task,seed


def manifest():
 files=[*sorted((ROOT/"aacbo").glob("*.py")),
        *[ROOT/"examples"/n for n in ("otter.py","trend_otter.py","residual_otter.py")],
        *[ROOT/"experiments"/n for n in ("mechanism_v018.py","validate_mechanism_v018.py",
              "validate_mechanism_v013.py","pilot_v010.py","launch_v010.py")],
        Path(__file__)]
 return json.loads(json.dumps(dict(revision=m.REVISION,python=sys.version,numpy=np.__version__,
   scipy=scipy.__version__,tasks=m.TASKS,definitions=m.DEFINITIONS,seeds=m.SEEDS,
   modes=m.MODES,evidence_power=m.MODE_POWER,grid=m.grid(),budget=m.BUDGET,
   initial=m.INITIAL,draws=m.DRAWS,fraction=m.FRACTION,bootstrap=BOOT,
   hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
           for p in files}),allow_nan=False))


def summarize(root,tasks=m.TASKS,seeds=m.SEEDS):
 rows={(t,s):validate(read(root/t/f"{s}.json"),t,s)["runs"]
       for t in tasks for s in seeds}
 boot=np.random.default_rng(4180).integers(len(seeds),size=(BOOT,len(seeds)))
 def arr(mode,key,ts):
  return np.array([[rows[t,s][mode][key] for s in seeds] for t in ts],float)
 def stats(mode,ts):
  a=arr(mode,"within005",ts);r=arr(mode,"final_regret",ts)
  e=arr(mode,"exact",ts);feas=arr(mode,"first_feasible",ts)
  return dict(first005=float(a.mean()),
    hits={str(n):int((a<=n).sum()) for n in (4,6,8,12,16)},
    exact_hits=int((e<=m.BUDGET).sum()),exact_first=float(e.mean()),
    no_feasible=int((~np.isfinite(r)).sum()),
    regret_conditional=float(r[np.isfinite(r)].mean()) if np.isfinite(r).any() else None,
    first_feasible=float(feas.mean()),selection_s=float(arr(mode,"selection_s",ts).mean()))
 def diff(a,b,key,ts):
  d=arr(a,key,ts)-arr(b,key,ts)
  if not np.isfinite(d).all(): return None
  ci=np.percentile(d.mean(axis=0)[boot].mean(axis=1),[2.5,97.5])
  return dict(mean=float(d.mean()),ci95=ci.tolist(),slower=float((d>1e-9).mean()))
 groups={"all":tuple(tasks),"shared":tuple(t for t in tasks if m.DEFINITIONS[t][1]=="both"),
         "heterogeneous":tuple(t for t in tasks if m.DEFINITIONS[t][1]!="both")}
 comparisons=[(x,y) for x in ("tau0","tau01","tau025","tau05","tau075","tau1")
              for y in ("tau0","tau1","shared","private") if x!=y]
 result={}
 for label,ts in groups.items():
  result[label]=dict(blocks=len(ts)*len(seeds),
    methods={mode:stats(mode,ts) for mode in m.MODES},
    comparisons={a+" - "+b:{k:diff(a,b,k,ts) for k in ("within005","final_regret")}
                 for a,b in comparisons})
 calibration={}
 for label,ts in groups.items():
  truth=np.array([float(m.DEFINITIONS[t][1]!="both")
                  for t in ts for seed in seeds
                  for _ in range(m.BUDGET-m.INITIAL)],float)
  calibration[label]={}
  for mode in m.MODE_POWER:
   w=np.array([step["residual"]["weight"] for t in ts for seed in seeds
               for step in rows[t,seed][mode]["terminal_weights"]],float)
   calibration[label][mode]=dict(mean_residual_weight=float(w.mean()),
       brier=float(np.mean((w-truth)**2)),
       log_loss=float(-np.mean(truth*np.log(np.clip(w,1e-12,1.))
                 +(1-truth)*np.log(np.clip(1-w,1e-12,1.)))))
 task_weights={t:{mode:[float(np.mean([rows[t,s][mode]["terminal_weights"][i]["residual"]["weight"]
                    for s in seeds])) for i in range(m.BUDGET-m.INITIAL)]
                 for mode in m.MODE_POWER} for t in tasks}
 return dict(blocks=len(rows),trajectories=len(rows)*len(m.MODES),
             groups=result,calibration=calibration,
             mean_residual_weight=task_weights,
             limits="Fixed analytical stress tasks; seed bootstrap only; no multiple-comparison correction.")


def execute(root,check=False):
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 mp=root/"manifest.json";expected=manifest()
 if mp.exists():
  if read(mp)!=expected: raise ValueError("Manifest changed")
 else:
  if any(root.glob("*/*.json")): raise ValueError("Checkpoints without manifest")
  write(mp,expected)
 pairs=[(m.TASKS[0],m.SEEDS[0]),(m.TASKS[-1],m.SEEDS[1])] if check else [
  (task,seed) for task in m.TASKS for seed in m.SEEDS]
 jobs=[(root,t,s) for t,s in pairs]
 with ProcessPoolExecutor(2,initializer=_worker_init) as pool:
  done=[]
  for i,item in enumerate(pool.map(block,jobs),1):
   done.append(item)
   if i%8==0 or i==len(jobs): print(f"v018 {i}/{len(jobs)} blocks",flush=True)
  if check:
   stamps={root/t/f"{s}.json":(root/t/f"{s}.json").stat().st_mtime_ns for t,s in pairs}
   if list(pool.map(block,jobs))!=done or any(p.stat().st_mtime_ns!=v for p,v in stamps.items()):
    raise ValueError("Resume changed checkpoints")
   print("CHECK PASSED",flush=True)
   return
 if set(root.glob("*/*.json"))!={root/t/f"{s}.json" for t,s in pairs}:
  raise ValueError("Unexpected checkpoint set")
 summary=summarize(root)
 write(root/"summary.json",summary)
 for mode,x in summary["groups"]["all"]["methods"].items():
  print(mode,x["first005"],x["hits"]["16"],x["regret_conditional"],flush=True)
 print("DONE",summary["blocks"],"blocks",summary["trajectories"],"trajectories",flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("stage",choices=("check","all"),nargs="?",default="check")
 a=p.parse_args()
 if os.name=="nt":
  from experiments.launch_v010 import bind
  import msvcrt
  bind("v0.18 evidence power experiment")
  lock=ROOT/"results"/".v018-evidence-power.lock"
  lock.parent.mkdir(parents=True,exist_ok=True)
  with lock.open("a+b") as f:
   try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
   except OSError: raise SystemExit("Another v0.18 run is active.")
   if a.stage=="check":
    with TemporaryDirectory() as tmp: execute(Path(tmp)/"check",True)
   else: execute(OUT)
 elif a.stage=="check":
  with TemporaryDirectory() as tmp: execute(Path(tmp)/"check",True)
 else:
  raise SystemExit("Full run is reserved for the workstation.")


if __name__=="__main__":
 main()
