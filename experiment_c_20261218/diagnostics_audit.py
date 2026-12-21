"""Offline paired audit of C64 and the 12 registered wing20 controls."""
import csv
from collections import Counter
from statistics import mean

from .diagnostics import HERE, OLD, OUT, design, read, sha
from .wing_audit import audit, integrate

DEST = OUT / "analysis"
DRAG = "drag_N induced_N parasite_N form_N miscellaneous_N trim_N compressible_N cooling_N drag_adjustment_N".split()
METRICS = ("kg pack_kg capacity_kWh energy_kWh terminal_kWh heat_kWh capacity_term_kWh flow_kWh "
           "common_heat_proxy_kWh vi_kWh min_soc terminal_soc_proxy common_heat_soc_proxy "
           "throttle_min throttle_max peak_kW climb_kWh cruise_kWh climb_s climb_dx_m").split()


def write(name, rows):
    with (DEST / (name+".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def process(row, old=False):
    j, r = row["job"], row["result"]
    uid, ss = j["uid"], r["segments"]
    if old:
        control, _ = audit(row)
        assert control["audit_ok"] and control["physical_constraints_met"]
    failed = [tag for tag,s in ss.items() if not s["ok"]]
    if not old:
        assert set(r["flags"]) == ({"solver", "energy"} if failed else set()), uid
        assert not j["fixed_health"] or r["max_health_change"] < 1e-10
    u = [v for s in ss.values() for k in ("left", "right") for v in s[k]]
    soc = min(min(s["soc"]) for s in ss.values())
    assert (min(u), max(u), soc) == (r["throttle_min"], r["throttle_max"], r["min_soc"])
    limits = [key for key, bad in (("soc",soc < .65), ("mass",r["kg"] > 5670),
                                  ("throttle",min(u)<0 or max(u)>1)) if bad]
    verdict = "invalid" if failed else "+".join(limits) or "feasible"
    assert old or r["feasible"] == (verdict == "feasible")
    legs = []
    basis = previous = 1.
    C = r["capacity_kWh"]
    for tag,s in ss.items():
        w = s["weights_s"]
        assert abs(sum(w)-(s["time"][-1]-s["time"][0])) < 1e-5
        t = integrate(w,s["power_W"])/3.6e6
        q = integrate(w,s["heat_abs_W"])/3.6e6
        vi = integrate(w,[a*b for a,b in zip(s["volts"],s["current_A"],strict=True)])/3.6e6
        b = C*s["soc"][0]*(previous-basis)
        if not old:
            assert abs(b-s["capacity_term_kWh"]) < 1e-8
            previous, basis = basis, mean(s["fade_end"])
        legs.append(dict(uid=uid, verdict=verdict, leg=tag, converged=s["ok"], seconds=sum(w),
                         dx_m=s["x_m"][-1]-s["x_m"][0], terminal_kWh=t, heat_kWh=q, vi_kWh=vi,
                         peak_kW=max(s["power_W"])/1000, min_soc=min(s["soc"]),
                         throttle_max=max(s["left"]+s["right"]), throttle_min=min(s["left"]+s["right"]),
                         capacity_term_kWh=b if not old else None,
                         **{k:integrate(w,s[k])/sum(w) if k in s else None for k in DRAG}))
    climb = [x for x in legs if x["leg"].startswith("climb")]
    t,q,vi = (sum(z[k] for z in legs) for k in ("terminal_kWh","heat_kWh","vi_kWh"))
    b = control["capacity_term_kWh"] if old else sum(z["capacity_term_kWh"] for z in legs)
    e = sum(s["energy_kWh"][0]-s["energy_kWh"][-1] for s in ss.values())
    residual = e-t-b-(q if j["chem"]=="lfp" else 0.)
    for k,v in dict(terminal_kWh=t,heat_kWh=q,vi_kWh=vi,capacity_term_kWh=b,energy_kWh=e).items():
        if k in r:
            assert abs(v-r[k])<1e-7, (uid,k)
    if not old:
        assert abs(residual-r["closure_kWh"]) < 1e-7
    assert failed or abs(residual) < .001*e
    data = dict(uid=uid,stage=j.get("stage","baseline"),chem=j["chem"],parallel=j["parallel"],
                wing=uid.split("_")[1] if old else j["wing"],speed=j["legs"][0]["tas_mps"],
                fixed_health=j.get("fixed_health",False),verdict=verdict,failed_legs=";".join(failed),
                residual_Wh=residual*1000,points=j["points"],panels=r.get("panels"),
                **{k:r[k] for k in METRICS if k in r and k not in
                   ("vi_kWh","capacity_term_kWh","flow_kWh","common_heat_proxy_kWh",
                    "terminal_soc_proxy","common_heat_soc_proxy")})
    data.update(capacity_term_kWh=b, flow_kWh=e-b, common_heat_proxy_kWh=t+q, vi_kWh=vi,
                terminal_soc_proxy=1-t/C, common_heat_soc_proxy=1-(t+q)/C,
                peak_kW=max(x["peak_kW"] for x in legs),climb_kWh=sum(x["terminal_kWh"] for x in climb),
                cruise_kWh=ss["cruise"]["terminal_kWh"],climb_s=sum(x["seconds"] for x in climb),
                climb_dx_m=sum(x["dx_m"] for x in climb))
    data.update({k:next(x[k] for x in legs if x["leg"]=="cruise") for k in DRAG})
    return data, legs


def main():
    status, manifest = read(OUT/"status.json"), read(OUT/"manifest.json")
    assert status["state"]=="done" and status["codes"]==[0,0]
    assert manifest["jobs"]==design()
    assert all(sha(HERE/file)==h for file,h in manifest["hashes"].items())
    rows, legs = {}, []
    for j in manifest["jobs"]:
        raw = read(OUT/(j["uid"]+".json"))
        assert raw["job"]==j
        rows[j["uid"]], parts = process(raw)
        legs.extend(parts)
    for uid,h in manifest["baseline"].items():
        path = OLD/(uid+".json")
        assert sha(path)==h
        rows[uid],_ = process(read(path),True)
    good = [r for r in rows.values() if r["stage"]!="baseline" and r["verdict"]!="invalid"]
    errors = sum((OUT/f"worker{i}.log").read_bytes().count(b"Singular matrix C in LSQ subproblem") for i in range(2))
    assert errors == sum(not s["converged"] for s in legs)
    print("Verdicts",Counter(r["verdict"] for r in rows.values() if r["stage"]!="baseline"),
          "segments",len(legs),"singular",errors, "max closure Wh",max(abs(r["residual_Wh"]) for r in good))
    print("SOC proxy flips", [sum((r[k]>=.65)!=(r["min_soc"]>=.65) for r in good)
                              for k in ("terminal_soc_proxy","common_heat_soc_proxy")])

    def diff(label, a, b):
        x,y = rows[a],rows[b]
        assert "invalid" not in (x["verdict"],y["verdict"])
        return dict(contrast=label,plus=a,minus=b,feasible=x["verdict"]==y["verdict"]=="feasible",
                    **{k:x[k]-y[k] if None not in (x[k],y[k]) else None for k in METRICS+DRAG},
                    terminal_pct=100*(x["terminal_kWh"]/y["terminal_kWh"]-1))

    climb, battery, resolution, effects = [],[],[],[]
    for d in ("nmc","lfp"):
        ref = d.upper()+"1_ref"
        climb.extend([diff("native_split","split_equal_"+d,ref),
                      diff("fixed_split","health_equal_"+d,"health_single_"+d),
                      diff("rate","climb_mid_one_"+d,"health_single_"+d),
                      diff("net","climb_mid_two_"+d,"health_single_"+d)])
        for speed in ("mid","low"):
            for strategy in ("equal","two","strong","late"):
                prefix = "climb_"+speed+"_"
                climb.append(diff(speed+"_"+strategy,prefix+strategy+"_"+d,prefix+"one_"+d))
    for uid,r in rows.items():
        if r["chem"]=="lfp" and r["verdict"]!="invalid":
            n = uid.replace("LFP","NMC").replace("_lfp","_nmc")
            battery.append(diff(r["stage"],uid,n))
    for j in manifest["jobs"]:
        if j["stage"] in ("time","grid"):
            resolution.append(diff(j["stage"],j["uid"],j["paired_wing20"]))
    for stage in ("baseline","time","grid"):
        for d in ("nmc","lfp"):
            def key(v,i):
                return f"{d.upper()}{i}_{v}" if stage=="baseline" else f"{stage}_{v}{i}_{d}"
            for v in ("ref","S42","AR11"):
                effects.append(diff(stage+"_split_"+v,key(v,2),key(v,1)))
                if v!="ref":
                    for i in (1,2):
                        effects.append(diff(stage+"_"+v,key(v,i),key("ref",i)))
    DEST.mkdir(exist_ok=True)
    for name,data in (("cases",list(rows.values())),("segments",legs),("climb",climb),
                      ("battery",battery),("resolution",resolution),("effects",effects)):
        write(name,data)
    for tag in ("time","grid"):
        for k in ("terminal_kWh","terminal_pct","energy_kWh","min_soc","throttle_max"):
            vals = [x[k] for x in resolution if x["contrast"]==tag]
            print(tag,k,min(vals),max(vals))
    for tag in dict.fromkeys(x["contrast"] for x in effects):
        group = [x for x in effects if x["contrast"]==tag]
        print(tag, *(round(mean(x[k] for x in group),6) for k in ("terminal_kWh","energy_kWh","drag_N")))
    for x in climb+battery:
        if x["contrast"] not in ("time","grid"):
            print(x["plus"],*(round(1000*x[k],3) for k in ("terminal_kWh","energy_kWh","capacity_term_kWh","common_heat_proxy_kWh","vi_kWh")),round(x["peak_kW"],3))


if __name__=="__main__":
    from experiments.launch_v010 import bind
    bind("C64 offline audit")
    main()
