"""Standard-library verification and paired summaries. Run next to trajectories.csv."""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean, stdev


def write(dest,rows):
    with dest.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(root):
    with (root/"trajectories.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    methods=("AACBO","MixedBO","GA","Random")
    seeds=list(range(713000,723000,1000))
    assert len(rows)==1920
    blocks=[]
    forecasts=[]
    curves=[]
    for seed in seeds:
        init=None
        for m in methods:
            g=[r for r in rows if int(r["seed"])==seed and r["method"]==m]
            assert [int(r["step"]) for r in g]==list(range(1,49))
            current=[{k:v for k,v in r.items() if k!="method"} for r in g[:12]]
            if init is None:
                init=current
            assert current==init
            best=None
            for r in g:
                if r["status"]=="complete":
                    assert bool(int(r["feasible"]))==(not r["issues"])
                else:
                    assert not r["J"] and not int(r["feasible"])
                if int(r["feasible"]) and (best is None or float(r["J"])<best):
                    best=float(r["J"])
                assert (float(r["best"]) if r["best"] else None)==best
            a=g[12:]
            win=min((r for r in g if int(r["feasible"])),key=lambda r:float(r["J"]))
            c=Counter(r["issues"] for r in a)
            blocks.append(dict(seed=seed,method=m,
                **{f"J_{i}":float(g[i-1]["best"]) for i in (12,16,24,32,36,48)},
                early=mean(float(r["best"]) for r in a[:12]),
                first_feasible=next(int(r["step"]) for r in g if int(r["feasible"])),
                winner_step=win["step"],chem=win["branch"],parallel=win["parallel"],
                winner_soc=win["soc"],active_ok=c[""],active_soc_only=c["soc"],
                failed=sum(r["status"]!="complete" for r in a),
                **{f"rescreen_{cut}":min(float(r["J"]) for r in g if int(r["feasible"])
                                     and float(r["soc"])>=cut) for cut in (.655,.66)}))
            if m in methods[:2]:
                assert all(r["draws"]=="128" and r["status"]=="complete" for r in a)
                low=[r for r in a if float(r["pred_soc"])<.65]
                forecasts.append(dict(seed=seed,method=m,p_feasible=mean(float(r["p_feasible"]) for r in a),
                    feasible=c[""]/36,mean_sd_J=mean(float(r["sd_J"]) for r in a),
                    mse_J=mean((float(r["J"])-float(r["pred_J"]))**2 for r in a),
                    mae_soc_pp=100*mean(abs(float(r["soc"])-float(r["pred_soc"])) for r in a),
                    expected_joint=sum(float(r["p_joint"]) for r in a),
                    improved=sum(float(r["best"])<float(r["incumbent"]) for r in a),
                    low_n=len(low),low_expected=sum(float(r["p_feasible"]) for r in low),
                    low_feasible=sum(int(r["feasible"]) for r in low),
                    low_improved=sum(float(r["best"])<float(r["incumbent"]) for r in low)))
    means=[]
    for m in methods:
        b=[r for r in blocks if r["method"]==m]
        means.append(dict(method=m,**{k:mean(r[k] for r in b) for k in
            ("J_12","J_16","J_24","J_32","J_36","J_48","early","rescreen_0.655","rescreen_0.66")},
            sd_J48=stdev(r["J_48"] for r in b),feasible=sum(r["active_ok"] for r in b),
            failed=sum(r["failed"] for r in b)))
        for step in range(12,49):
            vals=[float(r["best"]) for r in rows if r["method"]==m and int(r["step"])==step]
            curves.append(dict(method=m,step=step,mean=mean(vals),sd=stdev(vals)))
    pairs=[]
    for seed in seeds:
        b={r["method"]:r for r in blocks if r["seed"]==seed}
        for m in methods[1:]:
            pairs.append(dict(seed=seed,comparator=m,**{k:b[m][k]-b["AACBO"][k] for k in ("early","J_24","J_48")}))
    for name,table in [("by_seed",blocks),("forecast_audit",forecasts),("summary",means),
                       ("curves",curves),("paired_differences",pairs)]:
        write(root/(name+".csv"),table)
    print("Verified 10 paired seeds / 40 runs / 1920 records.")
    for r in means:
        print(r["method"],round(r["early"],4),round(r["J_48"],4),r["feasible"],r["failed"])
    for m in methods[1:]:
        print(m,[(k,sum(r[k]>0 for r in pairs if r["comparator"]==m)) for k in ("early","J_24","J_48")])


if __name__=="__main__":
    summarize(Path(__file__).resolve().parent)
