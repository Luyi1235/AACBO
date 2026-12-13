"""Derive the paper tables, paired intervals and figures from replay and raw logs."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from replay import ROOT, load, observation
from campaign import checks


def write(name,rows):
    with (ROOT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def report():
    data = read(ROOT/"replay.json")
    table,pairs,mesh,online = [],[],[],[]
    for km in (95,105,102):
        item = data[str(km)]
        x,y,audit = load(km)
        scores = item["scores"]
        ref = scores["mass_local"]["paths"]
        n = len(ref)
        boot = np.random.default_rng(730).integers(n,size=(10000,n))
        target = 1.01*item["audit"]["best_kWh"]
        print(km,"target",target,"eligible",np.sum((y[:,2]>=0)&(y[:,:2].sum(1)<=target)),
              "initial",sum((p["first"] or 99)<=4 for p in ref))
        for method,s in scores.items():
            paths = s["paths"]
            assert all(p["seed"]==q["seed"] and p["ids"][:4]==q["ids"][:4] for p,q in zip(paths,ref))
            diff = np.array([(q["first"] or 16)-(p["first"] or 16) for p,q in zip(paths,ref)])
            ci = np.quantile(diff[boot].mean(axis=1),[.025,.975])
            row = dict(km=km,method=method,seeds=n,hits=s["hits"],calls=s["capped_calls"],
                       no_feasible=s["no_feasible"],failed_calls=sum(p["failed"] for p in paths),
                       mean_final_kWh=np.mean([p["best"][-1] for p in paths if p["best"][-1] is not None]),
                       local_minus_method=diff.mean(),lower=ci[0],upper=ci[1],
                       wins=int((diff<0).sum()),ties=int((diff==0).sum()),losses=int((diff>0).sum()))
            for count in ("0","2"):
                groups = item["predictions"].get(method,{}).get(count,[])
                for metric in ("mae","coverage"):
                    row[metric+count] = np.mean([g[metric] for g in groups]) if groups else ""
            table.append(row)
        rows = [read(ROOT/f"native{km}"/f"{i:03}.jsonl") for i in range(64)]
        for i,r in enumerate(rows):
            mass = x[i,1]*120*1.42*(.048 if x[i,0]==0 else .03)
            assert abs(mass-r["battery_kg"])<1e-6
            fine = ROOT/"refine"/f"{km}_{i:03}.jsonl"
            if fine.exists():
                f = read(fine)
                assert checks(r,km)==checks(f,km)
                ok = "solver" not in checks(r,km)
                mesh.append(dict(km=km,id=i,valid=ok,change_Wh=f["depletion_Wh"]-r["depletion_Wh"] if ok else "",
                                 soc_change=f["min_soc"]-r["min_soc"] if ok else ""))
        for i in range(8):
            a,b = rows[i],rows[40+i]
            assert abs(a["zfw"]-b["zfw"])<1e-6
            if np.isfinite(y[[i,40+i]]).all():
                delta = y[40+i]-y[i]
                pairs.append(dict(km=km,speed=x[i,2],climb=x[i,3],port=delta[0],gap=delta[1],soc=delta[2]))
        if km==102:
            for method in ("mass_local","mass_shared"):
                folder = ROOT/"online102"/method
                ids = read(folder/"ids.json")
                path = scores[method]["paths"][0]
                assert ids==path["ids"],(ids,path["ids"])
                for step,i in enumerate(ids):
                    r = read(folder/f"{step:02}.jsonl")
                    assert r["design"]==rows[i]["design"]
                    np.testing.assert_allclose(observation(r,km),y[i],rtol=0,atol=1e-7,equal_nan=True)
                    online.append(dict(method=method,step=step+1,id=i,flags=";".join(checks(r,km)),
                                       best_kWh=path["best"][step],seconds=r["elapsed"]))
                print("online",method,ids,path["first"],path["best"][-1])
    for name,values in [("summary",table),("pairs",pairs),("mesh",mesh),("online",online)]:
        write(name+".csv",values)
    print("max valid mesh change",max(abs(r["change_Wh"]) for r in mesh if r["valid"]))
    fig,ax = plt.subplots(1,2,figsize=(11,4.25),layout="constrained")
    for km,marker in [(95,"o"),(105,"s"),(102,"^")]:
        subset = [p for p in pairs if p["km"]==km]
        ax[0].scatter([r["port"]*1000 for r in subset],[r["gap"] for r in subset],
                      s=36,marker=marker,label=f"{km} km")
    ax[0].set(xlabel="Terminal energy difference (Wh)",ylabel="Energy gap difference (kWh)",
              title="A   Equal pack mass: LFP minus NMC")
    for m,label in [("mass_local","Mass + local"),("mass_shared","Mass + shared"),
                    ("mass_half","Mass + partial"),("pooled","Pooled"),("random","Random")]:
        steps = np.arange(1,17)
        times = np.array([p["first"] or 99 for p in scores[m]["paths"]])
        ax[1].step(steps,(times[:,None]<=steps).mean(0),where="post",label=label,lw=2)
    ax[1].set(xlabel="Charged mission evaluations",ylabel="Fraction reaching target",
              title="B   102 km: 100 paired initializations",ylim=(0,1.04),xlim=(1,16))
    for a in ax:
        a.grid(alpha=.2)
        a.spines[["top","right"]].set_visible(False)
        a.legend(frameon=False,fontsize=8)
    for ext in ("png","pdf"):
        fig.savefig(ROOT/("evidence."+ext),dpi=190)
    files = [*ROOT.rglob("*.jsonl"),*Path(__file__).parent.glob("*.py"),ROOT.parent/"protocol.md",
             ROOT/"replay.json",ROOT/"sensitivity.json",*ROOT.glob("*.csv")]
    hashes = {p.relative_to(ROOT.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    (ROOT/"sha256.json").write_text(json.dumps(hashes,indent=2),encoding="utf-8")


if __name__=="__main__":
    report()
