"""Offline audit for the 20 DEV wing records. No RCAIDE evaluations or refitting."""
import csv
import math
from statistics import mean
from .wing_run import OUT, HERE, WINGS, jobs, read, sha

DEST = OUT/"analysis"
PROFILES = ("NMC1", "NMC2", "LFP1", "LFP2")


def integrate(a, b):
    return math.fsum(x*y for x,y in zip(a,b,strict=True))


def rms(a):
    return math.sqrt(mean(i*i for i in a))


def audit(row):
    j, r = row["job"], row["result"]
    lfp = j["chem"] == "lfp"
    assert list(r["segments"]) == [leg["tag"] for leg in j["legs"]]
    assert set(r["flags"]) <= {"energy"}
    assert abs(r["area"]-j["area"]) < 1e-6 and abs(r["ar"]-j["ar"]) < 1e-6
    assert abs(r["area"]-r["mac_m"]*r["span_m"]) < 1e-6
    assert abs(r["distance_m"]-102000) < 1 and abs(r["capacity_kWh"]-j["capacity_kWh"]) < 1e-6
    C = j["capacity_kWh"]
    throughput, factor, previous = 0., 1., 1.
    parts = []
    for tag, s in r["segments"].items():
        assert s["ok"] and min(s["power_W"]) > 0 and min(s["volts"]) > 0
        assert all(len(v)==9 and all(map(math.isfinite,v)) for v in s.values() if isinstance(v,list))
        t, e, u = s["time"], s["energy_kWh"], s["soc"]
        w = s["weights_s"]
        assert abs(sum(w)-(t[-1]-t[0])) < 1e-5
        # At index zero the carried energy is still on the previous segment's basis.
        # Predict each capacity factor independently, without fitting it to energy.
        assert abs(e[0]/u[0]/C-previous) < 1e-9
        err = max(abs(a/b/C-factor) for a,b in zip(e[1:],u[1:]))
        assert err < 1e-9, (j["uid"],tag,err)
        cap_change = C*u[0]*(previous-factor)
        terminal = integrate(w,s["power_W"])/3.6e6
        heat = integrate(w,s["heat_abs_W"])/3.6e6
        loss = heat if lfp else 0.
        raw = e[0]-e[-1]-terminal-loss
        parts.append(dict(uid=j["uid"], leg=tag, basis=factor, factor_error=err,
                          energy_kWh=e[0]-e[-1], terminal_kWh=terminal, heat_kWh=heat,
                          capacity_term_kWh=cap_change, original_residual_kWh=raw,
                          residual_kWh=raw-cap_change))
        # RCAIDE update_{nmc,lfp}_cell_age: new pack, calendar day zero, 120s x p.
        i = [x/j["parallel"] for x in s["current_A"]]
        throughput += sum((a+b)*(y-x)/7200 for a,b,x,y in zip(i,i[1:],t,t[1:]))
        if lfp:
            T = s["temp_K"][-1]
            decay = (2.0916e-8*T*T-1.2179e-5*T+.0018)*math.exp(
                (-1.7082e-6*T+.0556)*rms(i)/2.6)*throughput
        else:
            beta = .007348*(rms(s["volts"])/120-3.667)**2+.00076+.004081*abs(u[-1]-u[0])
            decay = beta*math.sqrt(throughput)
        previous, factor = factor, min(factor,1-decay)
    def total(key):
        return sum(p[key] for p in parts)
    for key in ("energy_kWh","terminal_kWh","heat_kWh"):
        assert abs(total(key)-r[key]) < 1e-7
    assert abs(total("original_residual_kWh")-r["closure_kWh"]) < 1e-7
    values = dict(uid=j["uid"], profile=j["profile"], variant=j["uid"].split("_")[1],
                  **{k:r[k] for k in ("area","ar","span_m","mac_m","wet_m2","tc","wing_kg","kg",
                    "pack_kg","capacity_kWh","energy_kWh","terminal_kWh","heat_kWh","min_soc",
                    "throttle_min","throttle_max","distance_m")})
    c = r["segments"]["cruise"]
    for key in ("cl","drag_N","induced_N","parasite_N"):
        values[key] = integrate(c["weights_s"],c[key])/sum(c["weights_s"])
    values["other_N"] = values["drag_N"]-values["induced_N"]-values["parasite_N"]
    umin = min(min(seg["soc"]) for seg in r["segments"].values())
    throttle = [v for s in r["segments"].values() for k in ("left","right") for v in s[k]]
    feasible = umin>=.65 and r["kg"]<=5670 and min(throttle)>=0 and max(throttle)<=1
    values.update(physical_constraints_met=feasible, original_flag=",".join(r["flags"]),
                  original_feasible=r["feasible"], original_residual_kWh=r["closure_kWh"],
                  capacity_term_kWh=total("capacity_term_kWh"),
                  residual_kWh=total("residual_kWh"), flow_kWh=r["energy_kWh"]-total("capacity_term_kWh"),
                  audit_ok=abs(total("residual_kWh")) <= .001*r["energy_kWh"],
                  seconds=row["seconds"])
    return values,parts


def export(name, rows):
    with (DEST/name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze():
    manifest = read(OUT/"manifest.json")
    status = read(OUT/"status.json")
    assert status["codes"] == [0,0] and status["state"]=="done"
    assert manifest["evaluator"] == sha(HERE/"wing_mda.py") and manifest["jobs"]==jobs()
    rows,legs = [],[]
    for j in manifest["jobs"]:
        row = read(OUT/(j["uid"]+".json"))
        assert row["job"] == j
        entry, parts = audit(row)
        rows.append(entry)
        legs.extend(parts)
    assert len(rows)==20 and len(legs)==90
    lookup = {r["uid"]:r for r in rows}
    paired = []
    for r in rows:
        ref = lookup[r["profile"]+"_ref"]
        q = dict(uid=r["uid"],variant=r["variant"])
        for k in ("wing_kg","kg","induced_N","parasite_N","other_N","drag_N","energy_kWh",
                  "terminal_kWh","flow_kWh","capacity_term_kWh","min_soc","throttle_max"):
            q[k] = r[k]-ref[k]
        q["pct"] = 100*q["energy_kWh"]/ref["energy_kWh"]
        paired.append(q)
    summary = []
    for variant,area,ar in WINGS:
        group = [q for q in paired if q["variant"]==variant]
        summary.append(dict(variant=variant,area=area,ar=ar,
            **{k:mean(q[k] for q in group) for k in list(group[0])[2:]},
            min_delta=min(q["energy_kWh"] for q in group), max_delta=max(q["energy_kWh"] for q in group)))
    DEST.mkdir(exist_ok=True)
    for name,data in [("cases",rows),("segments",legs),("paired",paired),("summary",summary)]:
        export(name+".csv",data)
    print("Wall seconds",status["ended"]-status["started"])
    for data,k in [(rows,"kg"),(rows,"min_soc"),(rows,"throttle_min"),(rows,"throttle_max"),
                   (rows,"residual_kWh"),(legs,"residual_kWh"),(legs,"factor_error")]:
        print(len(data),k,min(r[k] for r in data), max(r[k] for r in data))
    for chem in ("NMC","LFP"):
        g = [r for r in rows if r["profile"].startswith(chem)]
        for k in ("capacity_term_kWh","original_residual_kWh","residual_kWh"):
            print(chem,k,min(r[k] for r in g),max(r[k] for r in g))
    print("Physical, audit:",sum(r["physical_constraints_met"] for r in rows),sum(r["audit_ok"] for r in rows))
    for p in PROFILES:
        print(p,[[r["variant"] for r in sorted([r for r in rows if r["profile"]==p],key=lambda r:r[k])]
                 for k in ("energy_kWh","flow_kWh","terminal_kWh")])
    for r in summary:
        print(r["variant"],{k:round(v,5) for k,v in list(r.items())[3:]})
    for k in ("energy_kWh","terminal_kWh","flow_kWh"):
        vals = [lookup[f"{d}2_{v}"][k]-lookup[f"{d}1_{v}"][k] for d in ("NMC","LFP") for v,*_ in WINGS]
        print("two minus one", k, min(vals),max(vals))
    return rows, summary


if __name__=="__main__":
    analyze()
