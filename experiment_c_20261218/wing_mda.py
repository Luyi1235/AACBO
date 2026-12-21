"""RCAIDE DEV wing sensitivity. Import only after the worker is pinned."""
import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]/"RCAIDE开发/.acceptance/rcaide-shallow"
sys.path.insert(0, str(SRC))
import numpy as np
import RCAIDE
from VnV.Verification.network_electric import battery_electric_aircraft_test as ref


def evaluate(job):
    d, p = job["chem"], job["parallel"]
    area, ar = job["area"], job["ar"]
    span = math.sqrt(area*ar)
    chord = area/span
    v = ref.vehicle_setup("lithium_ion_"+d, None)
    w = v.wings.main_wing
    # Rectangular, same airfoil and twist, reference CG follows the template.
    v.reference_area = w.areas.reference = area
    w.spans.projected, w.aspect_ratio, w.taper = span, ar, 1.
    w.chords.root = w.chords.tip = w.chords.mean_aerodynamic = chord
    for segment in w.segments:
        segment.root_chord_percent = 1.
    x, _, z = w.origin[0]
    v.mass_properties.center_of_gravity = [[x+.25*chord, 0., z-.2*chord]]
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
        s.state.numerics.number_of_control_points = job["points"]
        s.flight_dynamics.force_x = s.flight_dynamics.force_z = True
        ctrl = s.assigned_control_variables
        ctrl.throttle.active = ctrl.pitch_angle.active = True
        ctrl.throttle.assigned_propulsors = [["starboard_propulsor", "port_propulsor"]]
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
    legs = info["segments"]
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
    rows = list(legs.values())
    def all_values(*keys):
        return [v for row in rows for k in keys for v in row[k]]
    u = all_values("left", "right")
    E = rows[0]["energy_kWh"][0]-rows[-1]["energy_kWh"][-1]
    T = sum(r["terminal_kWh"] for r in rows)
    Q = sum(r["heat_kWh"] for r in rows)
    R = E-T-(Q if d == "lfp" else 0.)
    info.update(energy_kWh=E, terminal_kWh=T, heat_kWh=Q, closure_kWh=R,
                min_soc=min(all_values("soc")), throttle_min=min(u), throttle_max=max(u),
                distance_m=sum(r["x_m"][-1]-r["x_m"][0] for r in rows))
    def jump(k):
        return max(abs(a[k][-1]-b[k][0]) for a, b in zip(rows, rows[1:]))
    checks = {
        "solver": all(r["ok"] for r in rows),
        "geometry": all(abs(info[k]-v) < 1.e-5 for k, v in (
            ("area", area), ("ar", ar), ("span_m", span), ("vehicle_area", area), ("mac_m", chord))),
        "mass": info["wing_kg"] > 0 and max(abs(m-info["kg"]) for m in all_values("kg")) < .01
                and abs(info["payload_kg"]-100) < .01 and abs(info["mtow"]-5670) < .01,
        "capacity": abs(info["capacity_kWh"]-job["capacity_kWh"]) < .001,
        "range": abs(info["distance_m"]-102000) < 1 and jump("x_m") < .1,
        "segments": list(legs) == [l["tag"] for l in job["legs"]] and all(
            len(r["time"]) == job["points"] and min(np.diff(r["time"])) > 0
            and abs(r["height"][-1]-l["end_m"]) < .1 for r, l in zip(rows, job["legs"])),
        "continuity": jump("energy_kWh") < 1.e-6 and jump("soc") < 1.e-6
                      and jump("time") < .001 and jump("height") < .1,
        "energy": E > 0 and abs(R) <= .001*E and min(all_values("volts", "power_W")) > 0,
    }
    info["flags"] = [k for k in checks if not checks[k]]
    info["feasible"] = (not info["flags"] and info["min_soc"] >= .65 and info["kg"] <= info["mtow"]
                        and min(u) >= 0 and max(u) <= 1)
    return info
