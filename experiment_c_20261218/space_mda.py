"""C9: frozen-health flight, variable wing, bounded throttle, task electrical demand."""
from copy import deepcopy
import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]/"RCAIDE开发/.acceptance/rcaide-shallow"
sys.path.insert(0, str(SRC))
import numpy as np
import RCAIDE
from VnV.Verification.network_electric import battery_electric_aircraft_test as ref


def hold_health(segment):
    """Skip only the inter-leg aging update. SOC, temperature and current still evolve."""
    return None


def configure_wing(v, job):
    area, ar = job["area"], job["ar"]
    span = math.sqrt(area*ar)
    g = job["geometry"]
    w = v.wings.main_wing
    v.reference_area = w.areas.reference = area
    w.spans.projected, w.aspect_ratio, w.taper = span, ar, job["taper"]
    w.chords.root, w.chords.tip, w.chords.mean_aerodynamic = g["root"],g["tip"],g["mac"]
    w.twists.tip = math.radians(3.+job["twist"])
    if len(g["stations"]) == 3:
        tip = w.segments.pop("tip")
        knee = deepcopy(w.segments.inboard)
        knee.tag = "knee"
        w.append_segment(knee)
        w.append_segment(tip)
    for seg,(u,c,t) in zip(w.segments,g["stations"],strict=True):
        seg.percent_span_location = u
        seg.root_chord_percent = c
        seg.twist = math.radians(t)
    # Stay on the unswept quarter chord, with the template's vertical MAC offset.
    x, _, z = w.origin[0]
    v.mass_properties.center_of_gravity = [[x+.25*g["root"], 0., z-.2*g["mac"]]]


def evaluate(job):
    d, p = job["chem"], job["parallel"]
    area, ar = job["area"], job["ar"]
    span, g = math.sqrt(area*ar), job["geometry"]
    v = ref.vehicle_setup("lithium_ion_"+d, None)
    configure_wing(v,job)
    net = next(iter(v.networks))
    pack = net.sources.battery_pack
    if len(pack.modules) != 12 or p % 5:
        raise ValueError("Unexpected pack topology")
    for m in pack.modules:
        m.cell.nominal_capacity = {"nmc": 3.8, "lfp": 2.6}[d]
        m.electrical_configuration.parallel = p
        m.geometric_configuration.normal_count = p//5
        m.nominal_capacity = m.cell.nominal_capacity*p
        if (m.electrical_configuration.series, m.geometric_configuration.parallel_count) != (10, 50):
            raise ValueError("Unexpected cell layout")
    pack.initialize(net)
    v.mass_properties.takeoff = None
    a = ref.analyses_setup(ref.configs_setup(v))
    settings = a.base.aerodynamics.settings
    settings.number_of_spanwise_vortices, settings.number_of_chordwise_vortices = job["grid"]
    mission = RCAIDE.Framework.Mission.Sequential_Segments()
    S = RCAIDE.Framework.Mission.Segments
    for leg in job["legs"]:
        rate = leg["vertical_mps"]
        if rate > 0:
            s = S.Climb.Constant_Speed_Constant_Rate()
            s.altitude_start, s.altitude_end, s.climb_rate = leg["start_m"], leg["end_m"], rate
        elif rate < 0:
            s = S.Descent.Constant_Speed_Constant_Rate()
            s.altitude_start, s.altitude_end, s.descent_rate = leg["start_m"], leg["end_m"], -rate
        else:
            s = S.Cruise.Constant_Speed_Constant_Altitude()
            s.altitude, s.distance = leg["start_m"], leg["dx_m"]
        if leg["tag"] == "climb_1":
            s.initial_battery_conditions.state_of_charge = 1.
        s.tag, s.air_speed = leg["tag"], leg["tas_mps"]
        s.analyses.extend(a.base)
        if job["fixed_health"]:
            s.process.post_process.energy = hold_health
        s.state.numerics.number_of_control_points = job["points"]
        s.flight_dynamics.force_x = s.flight_dynamics.force_z = True
        ctrl = s.assigned_control_variables
        ctrl.throttle.active = ctrl.pitch_angle.active = True
        ctrl.throttle.assigned_propulsors = [["starboard_propulsor", "port_propulsor"]]
        ctrl.throttle.bounds = [[0.,1.]]
        if job["guess"] is not None and rate > 0:
            ctrl.throttle.initial_guess_values = [[job["guess"]]]
        mission.append_segment(s)
    res = mission.evaluate()
    first = next(iter(res.segments))
    vehicle = first.analyses.vehicle
    mp, wing = vehicle.mass_properties, vehicle.wings.main_wing
    pack = next(iter(vehicle.networks)).sources.battery_pack
    info = dict(kg=float(mp.weight_breakdown.zero_fuel_weight), mtow=float(mp.max_takeoff),
                wing_kg=float(wing.mass_properties.mass), payload_kg=float(mp.payload),
                pack_kg=float(pack.mass_properties.mass), capacity_kWh=float(pack.maximum_energy)/3.6e6,
                area=float(wing.areas.reference), wet_m2=float(wing.areas.wetted),
                ar=float(wing.aspect_ratio), span_m=float(wing.spans.projected),
                mac_m=float(wing.chords.mean_aerodynamic), vehicle_area=float(vehicle.reference_area),
                tc=float(wing.thickness_to_chord), segments={})
    aero = first.analyses.aerodynamics
    info["grid"] = [int(aero.settings.number_of_spanwise_vortices),
                    int(aero.settings.number_of_chordwise_vortices)]
    info["panels"] = int(aero.vortex_distribution.XC.shape[-1])
    info.update(root=float(wing.chords.root),tip=float(wing.chords.tip),taper=float(wing.taper),
                stations=[[float(q.percent_span_location),float(q.root_chord_percent),
                           math.degrees(float(q.twist))] for q in wing.segments],
                station_xyz=np.asarray([q.origin[0] for q in wing.segments],float).tolist(),
                ac=np.asarray(wing.aerodynamic_center,float).reshape(-1).tolist(),
                cg=np.asarray(mp.center_of_gravity,float).reshape(-1).tolist())
    legs = info["segments"]
    last_basis = basis = 1.
    basis_errors = []
    frozen_errors = []
    for s in res.segments:
        c = s.conditions
        b = c.energy.sources.battery_pack
        drag = c.aerodynamics.coefficients.drag
        prop = c.energy.propulsors
        qS = c.freestream.dynamic_pressure*vehicle.reference_area
        heat = sum(np.abs(b[m.tag].heat_energy_generated) for m in pack.modules)
        power = b.outputs.power.electrical
        weights = np.asarray(s.state.numerics.time.integrate)[-1]
        def values(a):
            return np.asarray(a, dtype=float).reshape(-1).tolist()
        legs[s.tag] = dict(ok=bool(s.state.numerics.mission_solver.converged),
            x_m=values(c.frames.inertial.position_vector[:, 0]), height=values(c.freestream.altitude),
            time=values(c.frames.inertial.time), kg=values(c.weights.vehicle.mass),
            soc=values(b.state_of_charge), energy_kWh=values(b.energy/3.6e6),
            power_W=values(power), heat_abs_W=values(heat), volts=values(b.voltage_under_load),
            current_A=values(b.current_draw), temp_K=values(b.temperature),
            left=values(prop.port_propulsor.throttle), right=values(prop.starboard_propulsor.throttle),
            cl=values(c.aerodynamics.coefficients.lift.total), cd=values(drag.total),
            drag_N=values(qS*drag.total), induced_N=values(qS*drag.induced.total),
            parasite_N=values(qS*drag.parasite.total), weights_s=values(weights),
            terminal_kWh=float(weights @ power[:, 0])/3.6e6, heat_kWh=float(weights @ heat[:, 0])/3.6e6)
        rec = legs[s.tag]
        residuals = s.state.residuals.mission
        rec.update(ax_residual=values(residuals.force_x),az_residual=values(residuals.force_z),
                   thrust_N=values(c.frames.body.total_force_vector[:,0]),
                   alpha_deg=values(np.rad2deg(c.aerodynamics.angles.alpha)))
        if s.tag == "cruise":
            spanwise = c.aerodynamics.coefficients.lift.spanwise
            rec["spanwise_cl"] = None if spanwise is None else np.asarray(spanwise,float).tolist()
        net_r = np.asarray(s.state.residuals.network.pack_array(),float).reshape(-1)
        rec["max_network_residual"] = float(np.max(np.abs(net_r),initial=0.))
        for key in ("form", "trim", "miscellaneous", "compressible", "cooling"):
            rec[key+"_N"] = values(qS*drag[key].total)
        rec["drag_adjustment_N"] = values(qS*(drag.total-sum(drag[k].total for k in
            ("parasite", "induced", "form", "trim", "miscellaneous", "compressible", "cooling"))))
        rec["vi_kWh"] = float(weights @ (b.voltage_under_load[:,0]*b.current_draw[:,0]))/3.6e6
        rec["heat_signed_kWh"] = float(weights @ b.heat_energy_generated[:,0])/3.6e6
        fades = [float(np.asarray(b[m.tag].cell.capacity_fade_factor).flat[-1]) for m in pack.modules]
        growth = [float(np.asarray(b[m.tag].cell.resistance_growth_factor).flat[-1]) for m in pack.modules]
        frozen_errors.extend(abs(z-1) for z in fades+growth)
        rec.update(fade_end=fades, resistance_end=growth, basis=basis)
        C = info["capacity_kWh"]
        rec["capacity_term_kWh"] = C*rec["soc"][0]*(last_basis-basis)
        basis_errors.extend(abs(e-C*u*(last_basis if i==0 else basis))
                            for i,(e,u) in enumerate(zip(rec["energy_kWh"],rec["soc"])))
        rec["closure_kWh"] = (rec["energy_kWh"][0]-rec["energy_kWh"][-1]
                              -rec["terminal_kWh"]-rec["capacity_term_kWh"]
                              -(rec["heat_kWh"] if d=="lfp" else 0.))
        last_basis, basis = basis, sum(fades)/len(fades)
    rows = list(legs.values())
    def all_values(*keys):
        return [v for row in rows for k in keys for v in row[k]]
    u = all_values("left", "right")
    E = rows[0]["energy_kWh"][0]-rows[-1]["energy_kWh"][-1]
    T = sum(r["terminal_kWh"] for r in rows)
    Q = sum(r["heat_kWh"] for r in rows)
    B = sum(r["capacity_term_kWh"] for r in rows)
    R = E-T-(Q if d == "lfp" else 0.)-B
    # Common boundary diagnostics; neither is substituted into native SOC.
    info.update(capacity_term_kWh=B, max_basis_error_kWh=max(basis_errors),
                max_health_change=max(frozen_errors), flow_kWh=E-B,
                vi_kWh=sum(r["vi_kWh"] for r in rows),
                common_heat_proxy_kWh=T+Q, terminal_soc_proxy=1-T/info["capacity_kWh"],
                common_heat_soc_proxy=1-(T+Q)/info["capacity_kWh"])
    info.update(energy_kWh=E, terminal_kWh=T, heat_kWh=Q, closure_kWh=R,
                min_soc=min(all_values("soc")), throttle_min=min(u), throttle_max=max(u),
                distance_m=sum(r["x_m"][-1]-r["x_m"][0] for r in rows))
    def jump(k):
        return max(abs(a[k][-1]-b[k][0]) for a, b in zip(rows, rows[1:]))
    checks = {
        "grid": info["grid"]==job["grid"] and info["panels"]>0,
        "health": not job["fixed_health"] or max(frozen_errors)<1e-10,
        "basis": max(basis_errors)<1e-6,
        "solver": all(r["ok"] for r in rows),
        "geometry": all(abs(info[k]-v) < 1.e-5 for k, v in (
            ("area", area), ("ar", ar), ("span_m", span), ("vehicle_area", area), ("mac_m", g["mac"]),
            ("root",g["root"]),("tip",g["tip"]),("taper",job["taper"])))
            and np.allclose(info["stations"],g["stations"],atol=1e-7,rtol=0)
            and np.allclose(info["station_xyz"],[[.25*g["root"]*(1-c),u*span/2,
                              u*span/2*math.tan(math.radians(3))] for u,c,_ in g["stations"]],atol=1e-6,rtol=0),
        "balance": max(map(abs,all_values("ax_residual","az_residual"))) < 1e-4,
        "mass": info["wing_kg"] > 0 and max(abs(m-info["kg"]) for m in all_values("kg")) < .01
                and abs(info["payload_kg"]-100) < .01 and abs(info["mtow"]-5670) < .01,
        "capacity": abs(info["capacity_kWh"]-job["capacity_kWh"]) < .001,
        "range": abs(info["distance_m"]-102000) < 1 and jump("x_m") < .1,
        "segments": list(legs) == [l["tag"] for l in job["legs"]] and all(
            len(r["time"]) == job["points"] and min(np.diff(r["time"])) > 0
            and abs(r["height"][-1]-l["end_m"]) < .1 for r, l in zip(rows, job["legs"])),
        "continuity": jump("energy_kWh") < 1.e-6 and jump("soc") < 1.e-6
                      and jump("time") < .001 and jump("height") < .1,
        "energy": E > 0 and abs(R) <= .001*E and min(all_values("volts", "power_W")) > 0
                  and all(abs(r["closure_kWh"]) < .001*r["terminal_kWh"] for r in rows),
    }
    info["flags"] = [k for k in checks if not checks[k]]
    info["objective_kWh"] = T if not info["flags"] else None
    info["violations"] = None if info["flags"] else [name for name,bad in (
        ("soc",info["min_soc"]<.65),("mass",info["kg"]>info["mtow"]),("throttle",min(u)<0 or max(u)>1)) if bad]
    info["feasible"] = (not info["flags"] and info["min_soc"] >= .65 and info["kg"] <= info["mtow"]
                        and min(u) >= 0 and max(u) <= 1)
    return info
