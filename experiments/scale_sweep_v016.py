"""v0.16: paired terminal-prior scale sweep on the frozen aircraft route cache.

The experiment reuses and validates v0.12/v0.15 checkpoints. It changes only
the dh coefficient prior SD and compares pair-vs-shared under identical graphs.
No RCAIDE calls, new truth generation, or formal holdout access.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from datetime import datetime
from tempfile import TemporaryDirectory

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from aacbo import Config, EffectFamily, Graph, Optimizer
from experiments import route_transfer_v015 as v015
from experiments.validate_mechanism_v013 import read, write, _worker_init

ROOT=v015.ROOT
OUT=ROOT/"results"/"validation_v016"/"scale_sweep"
REPORT=ROOT/"AACBO_v016先验尺度敏感性实验结果.md"
ROUTES=v015.ROUTES
SEEDS=v015.SEEDS
FACTORS=(2.,4.,8.,12.,16.)
NEW=("shared_f1",)+tuple(f"{kind}_f{int(f)}" for f in FACTORS for kind in ("pair","shared"))
REVISION="v016-terminal-dh-prior-scale-sweep"
BOOTSTRAP=10000


def factor_graph(base,factor,structure):
    """Modify only terminal dh coefficient SD; preserve all other priors."""
    if not math.isfinite(factor) or factor<=0 or structure not in ("pair","shared"):
        raise ValueError("Invalid scale factor or structure")
    spec=base.specs["terminal"]
    family=spec.effects
    if not isinstance(family,EffectFamily) or family.names!=("shared","residual"):
        raise ValueError("Expected the frozen v0.12 trend_pair family")
    raw=family.options[0].sd
    if len(raw)!=5:
        raise ValueError("Unexpected terminal coefficient basis")
    sd=list(raw)
    sd[3]=float(raw[3]*factor)  # intercept, dynamic, induced, dh, curvature
    options={name:replace(option,sd=tuple(sd)) for name,option in
             zip(family.names,family.options)}
    names=("shared","residual") if structure=="pair" else ("shared",)
    new_family=EffectFamily(names,tuple(options[n] for n in names),
                            (.5,.5) if structure=="pair" else (1.,),
                            update=family.update,spread=family.spread)
    terminal=replace(spec,effects=new_family)
    return Graph(base.space,{b:[terminal if n.name=="terminal" else n for n in path]
                             for b,path in base.paths.items()},
                 base.objective,base.constraints)


def graphs_for(base):
    result={"shared_f1":factor_graph(base,1.,"shared")}
    for f in FACTORS:
        result[f"pair_f{int(f)}"]=factor_graph(base,f,"pair")
        result[f"shared_f{int(f)}"]=factor_graph(base,f,"shared")
    return result


def route_context(route):
    base,points,bank,lookup,obs,valid,pair,prior_graphs,fraction=v015.route_data(route)
    if not valid:
        raise ValueError(f"No feasible designs for {route}")
    return base,points,bank,lookup,obs,valid,pair,graphs_for(pair),fraction


def replay(graph,points,bank,lookup,obs,valid,seed):
    cfg=Config(seed=int(seed),initial=v015.old.INITIAL,budget=v015.old.BUDGET,
               draws=v015.old.DRAWS,refine=0,strata_limit=84)
    opt=Optimizer(graph,cfg,revision=REVISION)
    opt.run(lambda p,i:bank[lookup[graph.space.key(p)]])
    ids=[lookup[graph.space.key(r["design"])] for r in opt.history]
    for j,(i,r) in enumerate(zip(ids,opt.history)):
        if (r["detail"]["candidates"]!=len(points)-j
                or r["objective"]!=obs[i][graph.objective]
                or r["feasible"]!=(i in valid)):
            raise ValueError("Candidate enumeration or cached response changed")
    weights=[r["detail"]["structures"]["terminal"] for r in
             opt.history[v015.old.INITIAL:]]
    return dict(ids=ids,**v015.old._score(ids,valid,min(valid.values())),
                selection_s=float(sum(r["selection_s"] for r in opt.history)),
                terminal_weights=weights)


def source_row(route,seed,points,valid,pair,prior_graphs,fraction):
    reference=v015.baseline(route,seed,points,valid,fraction)
    prior_path=v015.OUT/str(route)/f"{seed}.json"
    prior=read(prior_path)
    v015.validate(prior,route,seed,points,valid,prior_graphs,fraction,reference)
    return reference,prior


def validate_run(run,graph,points,valid,start):
    ids=run.get("ids",[])
    if (len(ids)!=v015.old.BUDGET or len(set(ids))!=len(ids)
            or ids[:v015.old.INITIAL]!=start
            or any(type(i) is not int or not 0<=i<len(points) for i in ids)):
        raise ValueError("Invalid paired trajectory")
    if any(run.get(k)!=v for k,v in v015.old._score(
            ids,valid,min(valid.values())).items()):
        raise ValueError("Cached outcome score mismatch")
    if not math.isfinite(run["selection_s"]) or run["selection_s"]<0:
        raise ValueError("Invalid selection time")
    weights=run["terminal_weights"]
    names=set(graph.specs["terminal"].effects.names)
    if len(weights)!=v015.old.BUDGET-v015.old.INITIAL:
        raise ValueError("Incomplete posterior weights")
    for step in weights:
        if (set(step)!=names or not all(
                math.isfinite(x["log_evidence"]) and math.isfinite(x["weight"])
                and 0<=x["weight"]<=1 for x in step.values())
                or not math.isclose(sum(x["weight"] for x in step.values()),1.,
                                    abs_tol=1e-12)):
            raise ValueError("Invalid posterior weight record")
    return run


def block(job):
    root,route,seed=job
    _,points,bank,lookup,obs,valid,pair,graphs,fraction=route_context(route)
    reference,prior=source_row(route,seed,points,valid,pair,
                               v015.route_data(route)[7],fraction)
    raw=reference["trend_pair"]
    if prior["replicated_ids"]!=raw["ids"]:
        raise ValueError("v0.15 did not preserve the v0.12 trend_pair baseline")
    start=raw["ids"][:v015.old.INITIAL]
    path=root/str(route)/f"{seed}.json"
    if path.exists():
        row=read(path)
        expected=dict(route=route,seed=seed,fraction=fraction,optimum=min(valid.values()),
                      revision=REVISION,replicated_ids=raw["ids"])
        if any(row.get(k)!=v for k,v in expected.items()) or set(row["runs"])!=set(NEW):
            raise ValueError("Incompatible v0.16 checkpoint")
        for name,run in row["runs"].items():
            validate_run(run,graphs[name],points,valid,start)
        return route,seed
    runs={}
    for name,graph in graphs.items():
        runs[name]=validate_run(replay(graph,points,bank,lookup,obs,valid,seed),
                                graph,points,valid,start)
    row=dict(route=route,seed=seed,fraction=fraction,optimum=min(valid.values()),
             revision=REVISION,replicated_ids=raw["ids"],runs=runs)
    write(path,row)
    return route,seed


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest():
    files=[*sorted((ROOT/"aacbo").glob("*.py")),
           ROOT/"experiments"/"route_transfer_v015.py",
           ROOT/"experiments"/"validate_trend_pair_v012.py",
           ROOT/"experiments"/"validate_mechanism_v013.py",
           ROOT/"experiments"/"validate_v011.py",
           ROOT/"experiments"/"residual.py",
           ROOT/"experiments"/"residual_fit.py",
           ROOT/"experiments"/"launch_v010.py",
           ROOT/"experiments"/"pilot_v010.py",
           Path(__file__),ROOT/"run_v016.cmd",v015.ARCHIVE/"manifest.json",
           v015.OUT/"manifest.json",v015.OUT/"summary.json"]
    for route in ROUTES:
        for seed in SEEDS:
            files.extend((v015.ARCHIVE/str(route)/f"{seed}.json",
                          v015.OUT/str(route)/f"{seed}.json"))
    priors={}
    for route in ROUTES:
        _,points,_,_,_,_,pair,_,_=route_context(route)
        raw=pair.specs["terminal"].effects.options[0].sd
        domain=v015.scale_rule(pair,points)["scaled"]
        priors[str(route)]=dict(raw_dh_sd=raw[3],domain_dh_sd=domain[3],
                                domain_factor=domain[3]/raw[3])
    return dict(revision=REVISION,python=sys.version,numpy=np.__version__,
                scipy=scipy.__version__,routes=list(ROUTES),seeds=list(SEEDS),
                factors=[1.,*FACTORS,"domain"],new=list(NEW),
                structures=["pair","terminal_shared"],budget=v015.old.BUDGET,
                initial=v015.old.INITIAL,draws=v015.old.DRAWS,priors=priors,
                v012_manifest_sha256=digest(v015.ARCHIVE/"manifest.json"),
                v015_manifest_sha256=digest(v015.OUT/"manifest.json"),
                v015_summary_sha256=digest(v015.OUT/"summary.json"),
                hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files})


def _source_runs(route,seed):
    _,points,_,_,_,valid,pair,prior_graphs,fraction=route_context(route)
    reference,prior=source_row(route,seed,points,valid,pair,prior_graphs,fraction)
    return reference,prior


def collect(root,routes=ROUTES,seeds=SEEDS):
    rows={}
    for route in routes:
        _,points,_,_,_,valid,pair,graphs,fraction=route_context(route)
        for seed in seeds:
            reference,prior=source_row(route,seed,points,valid,pair,
                                       v015.route_data(route)[7],fraction)
            row=read(root/str(route)/f"{seed}.json")
            if (row["replicated_ids"]!=reference["trend_pair"]["ids"]
                    or set(row["runs"])!=set(NEW)):
                raise ValueError("Missing paired source/checkpoint")
            for name,run in row["runs"].items():
                validate_run(run,graphs[name],points,valid,
                             reference["trend_pair"]["ids"][:v015.old.INITIAL])
            rows[route,seed]={**reference,**row["runs"],
                "pair_f1":reference["trend_pair"],
                "pair_domain":prior["runs"]["scaled_pair"],
                "shared_domain":prior["runs"]["scaled_terminal_shared"]}
    return rows


def summarize(root,routes=ROUTES,seeds=SEEDS):
    rows=collect(root,routes,seeds)
    rng=np.random.default_rng(4160)
    boot=rng.integers(len(seeds),size=(BOOTSTRAP,len(seeds)))
    def values(name,key):
        return np.asarray([[rows[t,s][name][key] for s in seeds] for t in routes],float)
    def stat(name):
        hit=values(name,"within005")
        exact=values(name,"exact")
        regret=values(name,"final_regret")
        finite=np.isfinite(regret)
        return dict(first005=float(hit.mean()),
                    hits={str(k):int((hit<=k).sum()) for k in (4,5,6,8,12)},
                    exact_hits=int((exact<=v015.old.BUDGET).sum()),
                    exact_first=float(exact.mean()),
                    final_regret=float(regret[finite].mean()) if finite.any() else None,
                    no_feasible=int((~finite).sum()),
                    selection_s=float(values(name,"selection_s").mean()))
    def paired(a,b,key):
        d=values(a,key)-values(b,key)
        samples=d.mean(axis=0)[boot].mean(axis=1)
        return dict(mean=float(d.mean()),ci95=np.percentile(samples,[2.5,97.5]).tolist(),
                    worse=float((d>1e-9).mean()))
    names={"pair_f1":"v0.12 trend_pair","shared_f1":"factor1 terminal_shared",
           "pair_domain":"v0.15 scaled_pair","shared_domain":"v0.15 terminal_shared"}
    for f in FACTORS:
        names[f"pair_f{int(f)}"]=f"pair x{int(f)}"
        names[f"shared_f{int(f)}"]=f"terminal_shared x{int(f)}"
    stats={label:stat(key) for key,label in names.items()}
    comparisons={}
    for suffix in ("f1","f2","f4","f8","f12","f16","domain"):
        a="pair_"+suffix
        b="shared_"+suffix
        comparisons[suffix]=dict(pair_minus_shared_first005=paired(a,b,"within005"),
                                 pair_minus_shared_regret=paired(a,b,"final_regret"))
    posterior={}
    for suffix in ("f1","f2","f4","f8","f12","f16","domain"):
        name="pair_"+suffix
        # Historical baselines use the same serialized posterior-weight schema.
        means=[]
        for step in range(v015.old.BUDGET-v015.old.INITIAL):
            means.append(float(np.mean([
                rows[t,s][name]["terminal_weights"][step]["residual"]["weight"]
                for t in routes for s in seeds])))
        posterior[suffix]=means
    per_route={}
    for t in routes:
        per_route[str(t)]={}
        for suffix in ("f1","f2","f4","f8","f12","f16","domain"):
            a,b="pair_"+suffix,"shared_"+suffix
            per_route[str(t)][suffix]=dict(
                pair_first005=float(np.mean([rows[t,s][a]["within005"] for s in seeds])),
                shared_first005=float(np.mean([rows[t,s][b]["within005"] for s in seeds])),
                pair_minus_shared=float(np.mean([rows[t,s][a]["within005"]-
                                                 rows[t,s][b]["within005"] for s in seeds])))
    return dict(blocks=len(rows),new_trajectories=len(rows)*len(NEW),
                methods=stats,paired=comparisons,
                posterior_mean_residual_weight=posterior,per_route=per_route,
                caveat="Same eight development caches and seeds as v0.12-v0.15; scale selection is exploratory, not independent validation.")


def report(summary,config):
    lines=["# AACBO v0.16 终端先验尺度敏感性实验结果","",
           "本轮只改变 terminal 物理系数 dh 的先验标准差，比较相同图结构下的两假设 pair 与单一 terminal-shared。固定倍数 1/2/4/8/12/16，另列 v0.15 的逐航程 domain 倍数。倍数1的 pair 使用 v0.12 已验证 trend_pair，domain pair/shared 使用 v0.15 已验证轨迹；其余倍数及 factor1 terminal-shared 新执行。所有新模型共用 v0.12 trend_pair 的四个初始点。无新 RCAIDE 仿真、无正式留出读取。",
           "",f"共 {summary['blocks']} 个航程-种子块，{summary['new_trajectories']} 条新增轨迹。24种子、8航程；12次预算、4次初始化、128后验样本。95%区间按种子跨航程同步 bootstrap {BOOTSTRAP} 次。","",
           "## 总体结果","",
           "| 模型 | 首次近优 | 第5次 | 第6次 | 第8次 | 精确命中 | regret kWh | 选点秒 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,m in summary["methods"].items():
        lines.append(f"| {name} | {m['first005']:.3f} | {m['hits']['5']} | {m['hits']['6']} | {m['hits']['8']} | {m['exact_hits']}/{summary['blocks']} | {m['final_regret']:.6f} | {m['selection_s']:.4f} |")
    lines.extend(["","## 同尺度 pair 与 terminal-shared 配对差","",
                  "差值为 pair 减 terminal-shared；负值有利于自适应 pair。","",
                  "| dh尺度 | 首次近优差 [95%区间] | regret差 [95%区间] | pair更慢比例 |",
                  "|---|---:|---:|---:|"])
    for f,c in summary["paired"].items():
        a=c["pair_minus_shared_first005"];r=c["pair_minus_shared_regret"]
        lines.append(f"| {f} | {a['mean']:+.3f} [{a['ci95'][0]:+.3f},{a['ci95'][1]:+.3f}] | {r['mean']:+.6f} [{r['ci95'][0]:+.6f},{r['ci95'][1]:+.6f}] | {a['worse']:.1%} |")
    lines.extend(["","## Pair模型残差机制后验权重","",
                  "每列为每条轨迹第k次新增观测后的 residual 假设后验概率均值。","",
                  "| 新增观测序号 | "+ " | ".join(summary["posterior_mean_residual_weight"])+" |",
                  "|---:|"+ "|".join(["---:"]*len(summary["posterior_mean_residual_weight"]))+"|"])
    for i in range(8):
        vals=[summary["posterior_mean_residual_weight"][k][i] for k in summary["posterior_mean_residual_weight"]]
        lines.append("| "+str(i+1)+" | "+" | ".join(f"{v:.3f}" for v in vals)+" |")
    lines.extend(["","## 逐航程 pair - shared 首次近优差","",
                  "| 航程 km | "+ " | ".join(summary["per_route"][str(ROUTES[0])])+" |",
                  "|---:|"+ "|".join(["---:"]*len(summary["per_route"][str(ROUTES[0])]))+"|"])
    for route in ROUTES:
        lines.append("| "+str(route)+" | "+" | ".join(
            f"{summary['per_route'][str(route)][k]['pair_minus_shared']:+.3f}"
            for k in summary["per_route"][str(route)])+" |")
    lines.extend(["","## 解释边界","",
                  "本轮只在已用过的八个开发航程上做先验敏感性分析，不能用于宣称跨机型泛化。不得根据本轮结果再对这些航程报告无偏性能。下一轮独立验证必须冻结尺度规则、结构与超参数后使用全新任务/配置，且不能读取320个正式预留设计。",""])
    return "\n".join(lines)


def execute(root,check=False):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    mp=root/"manifest.json"
    config=json.loads(json.dumps(manifest(),allow_nan=False))
    if mp.exists():
        if read(mp)!=config: raise ValueError("Manifest changed; do not mix scale-sweep runs")
    else:
        if any(root.glob("*/*.json")): raise ValueError("Checkpoints without manifest")
        write(mp,config)
    pairs=[(ROUTES[0],SEEDS[0]),(ROUTES[-1],SEEDS[1])] if check else [
        (route,seed) for route in ROUTES for seed in SEEDS]
    jobs=[(root,t,s) for t,s in pairs]
    with ProcessPoolExecutor(2,initializer=_worker_init) as pool:
        done=[]
        for i,item in enumerate(pool.map(block,jobs),1):
            done.append(item)
            if i%8==0 or i==len(jobs): print(f"v016 {i}/{len(jobs)} blocks",flush=True)
        if check:
            stamps={root/str(t)/f"{s}.json":(root/str(t)/f"{s}.json").stat().st_mtime_ns
                    for t,s in pairs}
            if list(pool.map(block,jobs))!=done or any(
                    p.stat().st_mtime_ns!=stamp for p,stamp in stamps.items()):
                raise ValueError("Resume changed a checkpoint")
            print("CHECK PASSED",flush=True)
            return
    expected={root/str(t)/f"{s}.json" for t,s in pairs}
    if set(root.glob("*/*.json"))!=expected:
        raise ValueError("Unexpected checkpoint set")
    result=summarize(root)
    write(root/"summary.json",result)
    REPORT.write_text(report(result,config),encoding="utf-8")
    for name,m in result["methods"].items():
        print(name,m["first005"],m["hits"]["8"],m["final_regret"],flush=True)
    print("DONE",result["blocks"],"blocks",result["new_trajectories"],"new trajectories",flush=True)


class Tee:
    def __init__(self,*streams):
        self.streams=streams
    def write(self,value):
        for stream in self.streams: stream.write(value)
        return len(value)
    def flush(self):
        for stream in self.streams: stream.flush()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("check","all"),nargs="?",default="check")
    args=p.parse_args()
    if os.name!="nt": raise SystemExit("Use the Windows development archive workstation.")
    from experiments.launch_v010 import bind
    import msvcrt
    bind("v0.16 prior scale sensitivity")
    lock=ROOT/"results"/".v016-scale-sweep.lock"
    lock.parent.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with lock.open("a+b") as f:
        try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError: raise SystemExit("Another v0.16 run is active.")
        with (OUT/"run_v016.log").open("a",encoding="utf-8") as log:
            tee=Tee(sys.stdout,log)
            tee_err=Tee(sys.stderr,log)
            with redirect_stdout(tee),redirect_stderr(tee_err):
                print(datetime.now().astimezone().isoformat(timespec="seconds"),
                      "starting",args.stage,"|",REVISION,flush=True)
                if args.stage=="check":
                    with TemporaryDirectory() as tmp: execute(Path(tmp)/"check",True)
                else: execute(OUT)
                print(datetime.now().astimezone().isoformat(timespec="seconds"),
                      "finished",args.stage,flush=True)


if __name__=="__main__":
    main()
