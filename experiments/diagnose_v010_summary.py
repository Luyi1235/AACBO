"""Summarize fixed-history attribution; no simulator or optimization runs."""
from experiments.launch_v010 import bind

if __name__=="__main__":
    bind()

import numpy as np

from experiments.diagnose_v010 import OUT, KM, read, write, case_data


def selected(r,k="full"):
    return r["details"][str(r["picks"][k])]


def stats(rows):
    return dict(n=len(rows),hits={k:sum(r["hits"][k] for r in rows) for k in rows[0]["hits"]},
                changes=sum(r["picks"]["full"]!=r["picks"]["no_private"] for r in rows),
                raw_difference=sum(r["picks"]["original"]!=r["picks"]["full"] for r in rows),
                ties=sum(r["tie"]["full"]>1 or r["tie"]["no_private"]>1 for r in rows),
                feasibility_only=sum(r["incumbent"] is None for r in rows),
                mean_realized={k:float(np.mean([r["realized"][k] for r in rows]))
                               for k in ("full","no_private")})


def main():
    raw = [r for k in KM for r in read(OUT/f"{k}.json")]
    early = [r for r in raw if r["step"]==6 and r["pending"]]
    study = [r for r in early if r["draws"]==1024]
    assert len(study)==24
    paired = [(r,next(x for x in early if x["draws"]==128 and (x["label"],x["seed"])==
                     (r["label"],r["seed"]))) for r in study]
    summary = {"early":{n:stats([r for r in early if r["draws"]==n]) for n in (128,1024)},
               "stability":{k:sum(r["picks"][k]==s["picks"][k] for r,s in paired)
                            for k in study[0]["picks"]},
               "pending":{t:stats([r for r in raw if r["step"]==t and r["draws"]==128 and r["pending"]])
                          for t in (5,6,7)}}
    changes = [r for r in study if r["picks"]["full"]!=r["picks"]["no_private"]]
    summary["changed"] = stats(changes)
    diagnostics = []
    for r in changes:
        k,s = r["label"],r["seed"]
        prior = next(x for x in raw if x["label"]==k and x["seed"]==s and x["step"]==5)
        _,pts,_,_,obs,_ = case_data(k)
        a = selected(r)
        i = r["picks"]["full"]
        p = a["parts"]
        truth = obs[i]["terminal"]
        actual = next(x for x in early if x["label"]==k and x["seed"]==s and x["draws"]==128)
        parts = selected(actual,"original")["parts"]
        spec = case_data(k)[0]["adaptive"].specs["terminal"]
        fifth = prior["picks"]["original"]
        predictions = selected(prior,"original")["parts"]
        err = np.array([x["mu"]-obs[fifth]["terminal"] for x in predictions])
        sd = np.sqrt([x["var"]+spec.sd**2*spec.nugget for x in predictions])
        likelihood = np.exp(-.5*(err/sd)**2)/sd
        pred = likelihood*prior["weights"]
        np.testing.assert_allclose(pred/pred.sum(),r["weights"],rtol=1e-6,atol=1e-9)
        ratio = likelihood[2]/np.average(likelihood[:2],weights=prior["weights"][:2])
        diagnostics.append(dict(km=k,seed=s,w4=prior["weights"][2],w5=r["weights"][2],
            h1_abs5=abs(err[0]),h3_abs5=abs(err[2]),h1_z5=abs(err[0]/sd[0]),
            h3_z5=abs(err[2]/sd[2]),h3_better5=int(abs(err[2])<abs(err[0])),bayes_factor=ratio,
            same_branch=int(pts[fifth]["branch"]==pts[i]["branch"]),
            threshold=r["flip_threshold"],h3_share=p[2]["contribution"]/sum(x["contribution"] for x in p),
            h3_raw=parts[2]["actual_score"]/sum(x["actual_score"] for x in parts),
            h1_error=p[0]["mu"]-truth,h3_error=p[2]["mu"]-truth,
            h1_sd=p[0]["var"]**.5,h3_sd=p[2]["var"]**.5,
            feasible=int(a["feasible"]),h3_pf=p[2]["feasible"],
            true_gain=r["realized"]["full"],alt_gain=r["realized"]["no_private"],
            h3_score=p[2]["conditional"],h1_score=p[0]["conditional"],
            h3_delta=r["margin"][2],shared_delta=sum(r["margin"][:2]),
            design=pts[i]))
    summary["ranges"] = {k:np.array([min(v),np.median(v),max(v),np.mean(v)]).tolist()
                         for k in diagnostics[0] if k not in ("design","km","seed")
                         for v in [[d[k] for d in diagnostics]]}
    summary["synthetic"] = {}
    for c in ("same","shape","local"):
        rows = read(OUT/f"{c}.json")
        summary["synthetic"][c] = stats(rows)
    print(summary)
    summary["cases"] = diagnostics
    write(OUT/"summary.json",summary)
    plot(diagnostics,summary["early"][1024]["hits"])


def plot(rows,hits):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":10,"axes.unicode_minus":False})
    fig,(a,b) = plt.subplots(1,2,figsize=(12,4.5))
    fig.subplots_adjust(wspace=.53)
    rows = sorted(rows,key=lambda r:r["w5"])
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dce4ec")
        ax.tick_params(length=0,pad=5)
    y = np.arange(len(rows))
    for j,d in enumerate(rows):
        a.plot([d["w5"]*100,d["h3_raw"]*100],[j,j],color="#c4cfd8",lw=1.5)
    for k,label,color in (("w5","独立假设后验概率","#3859ad"),("h3_raw","原始采集得分占比","#c45526")):
        a.scatter([100*r[k] for r in rows],y,color=color,s=27,label=label,zorder=3)
    a.set(yticks=y,yticklabels=[f'{r["km"]} / {r["seed"]}' for r in rows],
          xlabel="百分比（%）",xlim=(-2,103))
    a.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2)
    a.set_title("12 组排序反转  |  航程 / 种子",loc="left",pad=15)
    keys = ["original","sd_reset","mean_reset","no_private"]
    b.barh(range(4),[hits[k] for k in keys],color=["#3859ad","#6097ac","#168172","#667887"],height=.55)
    b.set(yticks=range(4),yticklabels=["原始选择","仅替换标准差","仅替换均值","移除独立假设"],
          xlabel="第六次达标组数（共 24 组）",xticks=range(0,25,6),xlim=(0,24))
    b.invert_yaxis()
    for j,k in enumerate(keys):
        b.text(hits[k]+.5,j,str(hits[k]),va="center")
    b.set_title("相同历史下的单步重选",loc="left",pad=15)
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"attribution.{ext}",dpi=140,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
