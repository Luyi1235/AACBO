"""Audit and analyze the three v0.10 stages without invoking the flight solver."""
from dataclasses import replace
from itertools import product

from experiments.launch_v010 import bind

if __name__ == "__main__":
    bind()

import numpy as np

from aacbo import Config, Graph
from aacbo.search import select
from experiments.pilot_v010 import (CASES, KM, MAIN, OUT, SEEDS, SETTINGS, case_data,
                                    manifest, preflight, read, write)

DEST = OUT/"analysis"
BOOT = np.random.default_rng(314).integers(len(SEEDS),size=(10000,len(SEEDS)))


def audited():
    if not (OUT/"manifest.json").is_file():
        raise FileNotFoundError("Missing run manifest")
    manifest()
    preflight()
    data,counts = {},{}
    for stage in (1,2,3):
        folder = OUT/f"stage{stage}"
        blocks = trajectories = 0
        for label,setting in product(CASES if stage==1 else KM,
                                     ("main",) if stage!=3 else list(SETTINGS)[1:]):
            initial,draws,modes = SETTINGS[setting]
            _,points,_,_,obs,valid = case_data(label)
            best = min(valid.values())
            rows = data[label,setting] = []
            for seed in SEEDS:
                row = read(folder/setting/str(label)/f"{seed}.json")
                assert (row["seed"],row["label"],row["setting"],row["draws"],row["initial"]) == (
                    seed,label,setting,draws,initial)
                assert (row["feasible"],row["failed"],row["optimum"]) == (
                    len(valid),len(points)-len(obs),best)
                runs = row["runs"]
                assert set(runs)==set(modes)
                start = runs[modes[0]]["ids"][:initial]
                if stage==3:
                    assert start[:4]==data[label,"main"][seed-SEEDS.start]["adaptive"]["ids"][:4]
                for a in runs.values():
                    ids = a["ids"]
                    assert len(ids)==len(set(ids))==12 and ids[:initial]==start
                    assert all(0<=i<len(points) for i in ids)
                    assert a["values"]==[valid.get(i) for i in ids]
                    assert a["failures"]==sum(i not in obs for i in ids)
                    for k,ratio in (("within005",1.005),("exact",1.)):
                        assert a[k]==next((j for j,i in enumerate(ids,1)
                                           if valid.get(i,np.inf)<=best*ratio+1e-9),13)
                    if stage==1:
                        n = len(points)//2
                        perm = np.random.default_rng(seed).permutation(n).tolist()
                        for t in (2,4,6):
                            assert a["probe"][str(t)]["train"]==[i+j for i in perm[:t] for j in (0,n)]
                if "adaptive" in runs:
                    structures = runs["adaptive"]["structures"]
                    assert len(structures)==12-initial
                    for step in structures:
                        for options in step.values():
                            assert abs(sum(e["weight"] for e in options.values())-1)<1e-8
                rows.append(runs)
                trajectories += len(runs)
                blocks += 1
        counts[stage] = dict(blocks=blocks,trajectories=trajectories)
        assert counts[stage]==read(folder/"DONE.json")
        assert len(list(folder.glob("*/*/*.json")))==blocks
    return data,counts


def paired(d):
    block = np.array(d).reshape(-1,len(SEEDS)).mean(axis=0)
    ci = np.quantile(block[BOOT].mean(axis=1),[.025,.975]).tolist()
    return dict(delta=float(np.mean(d)),ci95=ci,
                earlier_equal_later=[int((np.sign(d)==i).sum()) for i in (-1,0,1)])


def summarize(data,labels,setting):
    rows = []
    for label in labels:
        for i,r in enumerate(data[label,setting]):
            if setting=="main" and label in KM:
                r = {**r,**data[label,"ablation"][i]}
            rows.append((label,r))
    summary = {}
    for mode in rows[0][1]:
        runs = [r[mode] for _,r in rows]
        m = summary[mode] = dict(failures=sum(a["failures"] for a in runs),
                                seconds=float(np.mean([a["seconds"] for a in runs])))
        for k in ("within005","exact"):
            x = np.array([a[k] for a in runs])
            d = np.array([r["adaptive"][k] for _,r in rows])-x
            m[k] = dict(mean=float(x.mean()),hits=[int((x<=j).sum()) for j in range(1,13)],
                        **paired(d))
        for t in (6,8,12):
            gaps = [min(v for v in a["values"][:t] if v is not None)-min(case_data(label)[-1].values())
                    for a,(label,_) in zip(runs,rows) if any(v is not None for v in a["values"][:t])]
            m[f"budget{t}"] = dict(no_feasible=len(rows)-len(gaps),
                                    gap_kwh=float(np.mean(gaps)) if gaps else None)
    return summary


def avg_weights(states):
    return {k:{name:float(np.mean([s[k][name]["weight"] for s in states]))
               for name in states[0][k]} for k in ("terminal","gap")}


def mechanism(rows):
    a = [r["adaptive"] for r in rows]
    stats = {"bo":{i+4:avg_weights([v["structures"][i] for v in a]) for i in range(8)}}
    if "probe" in a[0]:
        for n in ("2","4","6"):
            summary = stats[n] = {"weights":avg_weights([v["probe"][n]["weights"] for v in a])}
            for m in MAIN:
                errors = [r[m]["probe"][n]["errors"] for r in rows]
                summary[m] = {k:{metric:float(np.mean([e[k][metric] for e in errors]))
                                 for metric in values} for k,values in errors[0].items()}
    return stats


def sixth(km,rows):
    gs,pts,bank,lookup,obs,valid = case_data(km)
    g = gs["adaptive"]
    def swap(node,spec=None):
        spec = spec or gs["grouped"].specs[node]
        paths = {b:[spec if n.name==node else n for n in path]
                 for b,path in g.paths.items()}
        return Graph(g.space,paths,g.objective,g.constraints)
    methods = {m:gs[m] for m in ("adaptive","shared","grouped","binary")}
    methods.update({k:swap(k) for k in ("terminal","gap")})
    spec = g.specs["terminal"]
    f = spec.effects
    assert f.names==("shared","offset","private")
    methods["no_private"] = swap("terminal",replace(spec,effects=replace(
        f,names=f.names[:2],options=f.options[:2],prior=(.5,.5))))
    records = []
    for seed,r in zip(SEEDS,rows):
        a = r["adaptive"]
        if a["within005"]<=5:
            continue
        ids = a["ids"][:5]
        history = [dict(design=pts[i],status="complete",values=bank[i]["values"],
                        objective=obs[i]["energy"],feasible=i in valid) for i in ids]
        incumbent = min((valid[i] for i in ids if i in valid),default=None)
        cfg = Config(seed=seed,budget=12,initial=4,draws=128,refine=0)
        result = {}
        for m,graph in methods.items():
            p,_ = select(graph,history,incumbent,cfg)
            i = lookup[g.space.key(p)]
            if m=="adaptive":
                assert i==a["ids"][5]
            result[m] = dict(id=i,hit=valid.get(i,np.inf)<=1.005*min(valid.values())+1e-9)
        records.append(dict(seed=seed,picks=result,
                            private=a["structures"][1]["terminal"]["private"]["weight"]))
    return dict(records=records,hits={m:sum(r["picks"][m]["hit"] for r in records) for m in methods})


def main():
    data,counts = audited()
    summary = dict(counts=counts,main={},mechanism={},grids={},sixth={},robust={})
    for label in (*CASES,*KM):
        _,pts,_,_,obs,valid = case_data(label)
        target = [i for i,v in valid.items() if v<=min(valid.values())*1.005]
        grid = summary["grids"][label] = dict(usable=len(obs),feasible=len(valid),target=target,
                    optimum=min(valid.values()),design=pts[min(valid,key=valid.get)])
        if label in KM:
            summary["sixth"][label] = sixth(label,data[label,"main"])
            grid["mda_seconds"] = sum(read(OUT/f"native{label}"/f"{i:03}.jsonl")["elapsed"]
                                      for i in range(len(pts)))
        s = summary["main"][label] = summarize(data,[label],"main")
        summary["mechanism"][label] = mechanism(data[label,"main"])
        print(label,[(m,round(a["within005"]["mean"],3),a["within005"]["hits"][-1])
                     for m,a in s.items()])
    for setting in ("main","draw64","draw256","init6"):
        result = summary["robust"][setting] = {"both":summarize(data,KM,setting)}
        for k in KM:
            result[k] = summarize(data,[k],setting)
        for m,a in result["both"].items():
            r = a["within005"]
            print(setting,m,np.round([r["mean"],*r["ci95"],a["exact"]["mean"]],4),
                  r["earlier_equal_later"],r["hits"][5])
    print("same history",[(k,v["hits"]) for k,v in summary["sixth"].items()])
    pts = case_data("local")[1]
    summary["local_visits"] = {m:{t:sum(any(pts[i]["branch"]=="lfp" and pts[i]["speed"]==61.5
                      for i in r[m]["ids"][:t]) for r in data["local","main"])
                      for t in (4,6,8,11,12)} for m in MAIN}
    print(summary["local_visits"])
    write(DEST/"summary.json",summary)
    plot(summary)


def plot(summary):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":10,
                         "axes.unicode_minus":False,"text.color":"#213346",
                         "axes.labelcolor":"#213346","xtick.color":"#455768","ytick.color":"#455768"})
    fig,(a,b) = plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={"width_ratios":[1.15,1]})
    fig.subplots_adjust(left=.07,right=.965,top=.80,bottom=.21,wspace=.42)
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
    a.grid(axis="y",color="#e5e9ed")
    a.set_title("A   两航程累计达标率  ·  48 组",loc="left",pad=16,weight="bold")
    for m,name,color,marker in [("private","独立","#8594a4","v"),("shared","全共享","#157a75","s"),
                                ("grouped","固定分组","#ad7041","^"),("adaptive","v0.10","#3456b3","o")]:
        y = summary["robust"]["main"]["both"][m]["within005"]["hits"]
        a.plot(range(4,11),np.array(y[3:10])*100/48,label=name,marker=marker,color=color,
               lw=2.5 if m=="adaptive" else 1.6,ms=5)
    a.set(xlim=(3.8,10.2),ylim=(-2,105),xticks=range(4,11),yticks=range(0,101,20),
          xlabel="累计 MDA 次数",ylabel="达到最优能耗上方 0.5% 以内（%）")
    a.legend(ncol=4,frameon=False,loc="lower center",bbox_to_anchor=(.5,-.36),columnspacing=1)
    b.set_title("B   相同前五次历史下，第六次达标组数",loc="left",pad=16,weight="bold")
    modes = ["adaptive","gap","binary","no_private","terminal","shared"]
    names = ["原 v0.10","仅损耗改独立","去掉端口偏置","去掉端口独立","端口全共享","所有节点全共享"]
    hits = [sum(v["hits"][m] for v in summary["sixth"].values()) for m in modes]
    b.barh(range(6),hits,color=["#3456b3","#8d9caf","#8d9caf","#157a75","#157a75","#157a75"],height=.62)
    b.set(yticks=range(6),yticklabels=names,xticks=range(0,25,6),xlim=(0,24),
          xlabel="尚未达标的 24 组，固定历史重选一次")
    b.invert_yaxis()
    b.grid(axis="x",color="#e5e9ed")
    for i,v in enumerate(hits):
        b.text(v+.4,i,str(v),va="center",weight="bold")
    for ext in ("png","pdf"):
        fig.savefig(DEST/f"early.{ext}",dpi=160,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
