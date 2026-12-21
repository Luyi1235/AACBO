"""Offline verification and paired contrasts for the fixed C9/96 DEV matrix."""
import csv
import math
from collections import Counter
from statistics import mean
from .space_run import OUT, prepare, read, sha

DEST = OUT/"analysis"
CHEM = ("nmc", "lfp")
DRAG = "drag_N induced_N parasite_N form_N miscellaneous_N trim_N compressible_N cooling_N drag_adjustment_N".split()
KEYS = "J_kWh min_soc throttle_max kg wing_kg peak_kW cl alpha_deg".split()+DRAG


def save(name, rows):
    with (DEST/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def audit(j):
    path = OUT/(j["uid"]+".json")
    raw = read(path)
    assert raw["job"]==j
    r = raw["result"]
    ss = r["segments"]
    assert list(ss)==[l["tag"] for l in j["legs"]]
    assert not r["flags"] and r["max_health_change"]==0 and r["grid"]==j["grid"]
    assert r["panels"]==5*math.prod(j["grid"])
    stations = r["stations"]
    assert len(stations)==len(j["geometry"]["stations"])
    area = 0.
    for (u,c,t),(v,d,w) in zip(stations,stations[1:]):
        assert v>u and abs(t-3-u*j["twist"])<1e-8 and abs(w-3-v*j["twist"])<1e-8
        area += (v-u)*(c+d)*r["root"]*r["span_m"]/2
    assert abs(area-j["area"])<1e-6 and abs(r["tip"]/r["root"]-j["taper"])<1e-8
    legs = []
    for leg in j["legs"]:
        s = ss[leg["tag"]]
        weights = s["weights_s"]
        assert s["ok"] and len(weights)==j["points"]
        assert abs(sum(weights)-(s["time"][-1]-s["time"][0]))<1e-6
        assert abs(s["x_m"][-1]-s["x_m"][0]-leg["dx_m"])<.1
        def integral(k):
            return math.fsum(a*b for a,b in zip(weights,s[k],strict=True))
        out = integral("power_W")/3.6e6
        q = integral("heat_abs_W")/3.6e6
        assert abs(out-s["terminal_kWh"])<1e-8
        u = s["left"]+s["right"]
        legs.append(dict(uid=j["uid"],leg=leg["tag"],J_kWh=out,Q_kWh=q,
                         min_soc=min(s["soc"]),throttle_min=min(u),throttle_max=max(u),
                         peak_kW=max(s["power_W"])/1000,network_raw=s["max_network_residual"],
                         balance=max(map(abs,s["ax_residual"]+s["az_residual"])),
                         **{k:integral(k)/sum(weights) for k in DRAG+["cl","alpha_deg"]}))
    J = sum(l["J_kWh"] for l in legs)
    Q = sum(l["Q_kWh"] for l in legs)
    E = ss["climb_1"]["energy_kWh"][0]-ss["descent"]["energy_kWh"][-1]
    err = E-J-(Q if j["chem"]=="lfp" else 0.)
    assert abs(J-r["objective_kWh"])<1e-8 and abs(err-r["closure_kWh"])<1e-8 and abs(err)<.001*E
    soc = min(l["min_soc"] for l in legs)
    lo,hi = min(l["throttle_min"] for l in legs),max(l["throttle_max"] for l in legs)
    issues = [k for k,bad in (("soc",soc<.65),("mass",r["kg"]>5670),("throttle",lo<0 or hi>1)) if bad]
    assert issues==r["violations"] and r["feasible"]==(not issues)
    cruise = ss["cruise"]["spanwise_cl"]
    assert len(cruise)==j["points"] and all(len(x)==5*j["grid"][0] for x in cruise)
    span = [mean(col) for col in zip(*cruise,strict=True)]
    data = {k:j[k] for k in ("uid","stage","case","chem","parallel","area","ar","taper","eta","twist","speed","climb1")}
    data.update(grid=j["grid"][0],panels=r["panels"],J_kWh=J,min_soc=soc,kg=r["kg"],wing_kg=r["wing_kg"],
                pack_kg=r["pack_kg"],capacity_kWh=r["capacity_kWh"],peak_kW=max(l["peak_kW"] for l in legs),
                throttle_min=lo,throttle_max=hi,status="+".join(issues) or "pass",
                soc_T=1-J/r["capacity_kWh"],soc_TQ=1-(J+Q)/r["capacity_kWh"],closure_Wh=err*1000,
                seconds=raw["seconds"],sha256=sha(path))
    data.update({k:legs[1][k] for k in DRAG+["cl","alpha_deg"]})
    return data,legs,span


def main():
    m = read(OUT/"manifest.json")
    state = read(OUT/"status.json")
    assert state["state"]=="done" and state["codes"]==[0,0] and m==prepare()
    rows,legs,spans = {},[],{}
    for j in m["jobs"]:
        case,parts,span = audit(j)
        rows[j["uid"]]=case
        spans[j["uid"]]=span
        legs.extend(parts)
    assert len(rows)==96 and len(legs)==384
    def diff(label,u,v):
        a,b = rows[u],rows[v]
        z = dict(contrast=label,plus=u,minus=v,grid=a["grid"],chem=a["chem"],
                 **{k:a[k]-b[k] for k in KEYS},J_pct=100*(a["J_kWh"]/b["J_kWh"]-1))
        if a["grid"]==b["grid"]:
            z["max_spanwise_cl_diff"]=max(abs(i-j) for i,j in zip(spans[u],spans[v],strict=True))
        else:
            z["max_spanwise_cl_diff"]=None
        return z
    effects,mesh,bounds,pairs = [],[],[],[]
    for d in CHEM:
        def key(name,g):
            return f"shape_{name}_{d}" if g==10 else f"mesh_{name}_{g}_{d}"
        for g in (10,16,20):
            for name in ("trap","knee","tip5","S42","AR11","dummy","tip0","edge","half","S36","AR9"):
                if key(name,g) not in rows:
                    continue
                base = "trap" if name in ("knee","half") else "ref"
                effects.append(diff(name,key(name,g),key(base,g)))
            if g!=10:
                for name in ("ref","trap","knee","tip5","S42","AR11"):
                    mesh.append(diff(name,key(name,g),key(name,16 if g==20 else 10)))
        for a,b in (("v73warm","v73"),("fastclimb","slowclimb"),("v74fast","v74")):
            bounds.append(diff(a,f"limits_{a}_{d}",f"limits_{b}_{d}"))
    for i in range(16):
        a,b = [rows[f"joint_{i:02}_{d}"] for d in CHEM]
        assert all(a[k]==b[k] for k in ("area","ar","taper","twist","eta","speed","climb1"))
        pairs.append(dict(block=a["case"],nmc=a["status"],lfp=b["status"],
                          feasible="+".join(d for d,x in zip(CHEM,(a,b)) if x["status"]=="pass") or "none",
                          delta_kg=b["kg"]-a["kg"],delta_J_kWh=b["J_kWh"]-a["J_kWh"]))
    summary = []
    for g,name in dict.fromkeys((x["grid"],x["contrast"]) for x in effects):
        pair = [x for x in effects if x["grid"]==g and x["contrast"]==name]
        assert len(pair)==2
        summary.append(dict(grid=g,contrast=name,base="trap" if name in ("knee","half") else "ref",
                     **{k:mean(x[k] for x in pair) for k in KEYS+["J_pct"]},
                     spread_Wh=1000*abs(pair[0]["J_kWh"]-pair[1]["J_kWh"])))
    DEST.mkdir(exist_ok=True)
    for name,table in (("cases",list(rows.values())),("segments",legs),("paired",effects),
                       ("effects",summary),("mesh",mesh),("limits",bounds),("joint_pairs",pairs)):
        save(name,table)
    print(Counter((r["stage"],r["status"]) for r in rows.values()),Counter(x["feasible"] for x in pairs))
    print("balance / closure",max(x["balance"] for x in legs),max(abs(x["closure_Wh"]) for x in rows.values()))
    print("weight demand order",sum(p["delta_kg"]*p["delta_J_kWh"]>0 for p in pairs))
    for x in summary:
        print(x["grid"],x["contrast"],*(round(x[k],5) for k in
            ("J_kWh","J_pct","wing_kg","drag_N","induced_N","form_N","spread_Wh")))
    for g in (16,20):
        for k in ("J_kWh","min_soc","J_pct"):
            a = [x[k] for x in mesh if x["grid"]==g]
            print(g,k,min(a),max(a))
    for d in CHEM:
        for stage in ("shape","joint"):
            valid = [r for r in rows.values() if r["stage"]==stage and r["chem"]==d and r["status"]=="pass"]
            print(d,stage,len(valid),min((r["J_kWh"],r["uid"]) for r in valid))
    print("SOC flips",[(r["uid"],k) for r in rows.values() for k in ("soc_T","soc_TQ") if (r[k]>=.65)!=(r["min_soc"]>=.65)])


if __name__=="__main__":
    from experiments.launch_v010 import bind
    bind("C9 offline audit")
    main()
