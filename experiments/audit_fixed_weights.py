"""Read-only verification of the stored runs; write derived tables and figure separately."""
if __name__ == "__main__":
    from experiments.launch_v010 import bind
    bind("weight audit")

import csv
from itertools import product
import numpy as np
from experiments.fixed_weights import (OUT, SUITES, WEIGHTS, key, read, write, setup,
                                       path_for, manifest, references, summarize, ANCHORS)

DEST = OUT/"analysis"


def audit():
    jobs = [(OUT,s,t,i) for s,(tasks,seeds) in SUITES.items() for t,i in product(tasks,seeds)]
    assert read(OUT/"manifest.json")==manifest()
    assert read(OUT/"DONE.json")==dict(blocks=len(jobs),trajectories=len(jobs)*len(WEIGHTS))
    assert set((OUT/"blocks").rglob("*.json"))=={path_for(*job) for job in jobs}
    calls = 0
    for root,s,t,i in jobs:
        row = read(path_for(root,s,t,i))
        pts,_,_,valid,*_ = setup(s,t)
        budget = 12 if s=="air" else 16
        assert (row["suite"],row["task"],row["seed"],row["budget"])==(s,t,i,budget)
        assert set(row["runs"])==set(map(key,WEIGHTS))
        ref = references(s)[t,i]["runs"]
        optimum = min(valid.values())
        assert optimum==row["optimum"]
        for w in WEIGHTS:
            r = row["runs"][key(w)]
            ids = r["ids"]
            assert len(set(ids))==len(ids)==budget and set(ids)<=set(range(len(pts)))
            assert ids[:4]==ref["fixed"]["ids"][:4]
            if w in ANCHORS:
                prev = ref[ANCHORS[w]]["ids"]
                assert ids[:len(prev)]==prev
            vals = np.array([valid.get(j,np.inf) for j in ids])
            assert np.isfinite(vals).sum()==r["feasible_count"]
            assert vals.min()==r["final_best"] and vals.min()-optimum==r["final_regret"]
            for metric,mask in (("first_feasible",np.isfinite(vals)),
                                ("within005",vals<=optimum*1.005+1e-9),("exact",vals<=optimum+1e-9)):
                assert np.flatnonzero(np.r_[mask,True])[0]+1==r[metric]
            calls+=budget
    summary = read(OUT/"summary.json")
    assert summarize(jobs)==summary
    print("Verified",len(jobs),"blocks,",calls,"evaluations")
    return summary


def review(stats):
    DEST.mkdir(exist_ok=True)
    checks = {}
    with (DEST/"by_task.csv").open("w",newline="",encoding="utf-8-sig") as f:
        table = csv.writer(f)
        table.writerow(["suite","group","w","mean","delta_vs_half","lo","hi","n","hit6","hits",
                        "exact","regret_kWh","extra_misses","faster","slower"])
        for suite,(tasks,_) in SUITES.items():
            for name,group in stats[suite].items():
                for k,r in group.items():
                    table.writerow([suite,name,k,r["first"],r["vs_half"]["mean"],*r["vs_half"]["ci95"],
                                    *[r[j] for j in ("n","hit6","hits","exact","regret","extra_misses","faster","slower")]])
            tests = checks[suite] = {}
            for w in (.25,.4,.6,.75):
                r = stats[suite]["all"][key(w)]
                effects = [stats[suite][str(t)][key(w)]["vs_half"]["mean"] for t in tasks]
                tests[key(w)] = dict(within_margin=max(map(abs,r["vs_half"]["ci95"]))<=.25,
                                     extra_misses=r["extra_misses"],faster_tasks=sum(x<0 for x in effects),
                                     slower_tasks=sum(x>0 for x in effects),min_delta=min(effects),max_delta=max(effects))
                print(suite,w,tests[key(w)],"hit6",r["hit6"])
    write(DEST/"checks.json",checks)


def plot(stats):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig,axes=plt.subplots(1,3,figsize=(12.6,3.9))
    for ax,suite,title,color in zip(axes,SUITES,("航空开发集","v0.17 解析任务","v0.18 解析任务"),
                                    ("#146d87","#a74727","#38774e")):
        rows = [stats[suite]["all"][key(w)] for w in WEIGHTS]
        avg = [r["first"] for r in rows]
        ax.axvspan(.4,.6,color="#cde7f4",alpha=.6)
        ax.grid(axis="y",color="#e1e6eb")
        ax.set_axisbelow(True)
        ax.plot(WEIGHTS,avg,color=color,lw=2,marker="o",ms=4)
        ax.scatter([.5],[avg[4]],s=60,c="#13283d",zorder=4)
        ax.annotate(f"{avg[4]:.3f}",(.5,avg[4]),xytext=(0,15),textcoords="offset points",ha="center")
        ax.set_title(title,pad=12)
        ax.set_xticks([0,.25,.5,.75,1])
        ax.margins(y=.22)
    axes[0].set_ylabel("首次近优的平均评估次数（越小越好）")
    fig.supxlabel("完全共享模型权重 w    ·    浅蓝区为 0.4 至 0.6，黑点为等权，各图纵轴不同",fontsize=10)
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(DEST/f"weights.{ext}",dpi=160,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    data = audit()
    review(data)
    plot(data)
