"""Short airborne RCAIDE screening mission; no ground operations."""
import contextlib
import sys
import time
import json
import traceback
from pathlib import Path
from atr import np, RCAIDE, SRC
from scipy.integrate import trapezoid
from VnV.Verification.network_electric import battery_electric_aircraft_test as ref
from VnV.Vehicles import NASA_X57


def evaluate(plane, speed=60., distance=20000., points=5, parallel=None, cooling=None, climb=2.,
             cell_Ah=None):
    tic = time.perf_counter()
    if plane == "x57":
        v = NASA_X57.vehicle_setup("Blade_Element_Momentum_Theory_Helmholtz_Wake")
        configs = NASA_X57.configs_setup(v)
    else:
        v = ref.vehicle_setup("lithium_ion_"+plane, cooling)
        if parallel is not None:
            if parallel <= 0 or parallel % 5:
                raise ValueError("Pack geometry requires a positive multiple of five")
            net = next(iter(v.networks))
            pack = net.sources.battery_pack
            for module in pack.modules:
                if cell_Ah is not None:
                    module.cell.nominal_capacity = cell_Ah
                module.electrical_configuration.parallel = parallel
                module.geometric_configuration.normal_count = parallel//5
                module.nominal_capacity = module.cell.nominal_capacity * parallel
            pack.initialize(net)
            v.mass_properties.takeoff = None
        configs = ref.configs_setup(v)
    a = ref.analyses_setup(configs)
    mission = RCAIDE.Framework.Mission.Sequential_Segments()
    S = RCAIDE.Framework.Mission.Segments
    for tag in ["climb", "cruise", "reserve", "descent"]:
        if tag == "climb":
            s = S.Climb.Constant_Speed_Constant_Rate()
            s.altitude_start, s.altitude_end, s.climb_rate = 0., 600., climb
            s.initial_battery_conditions.state_of_charge = 1.
        elif tag == "descent":
            s = S.Descent.Constant_Speed_Constant_Rate()
            s.altitude_start, s.altitude_end, s.descent_rate = 600., 0., 1.5
        else:
            s = S.Cruise.Constant_Speed_Constant_Altitude()
            s.altitude, s.distance = 600., distance if tag == "cruise" else 5000.
        s.tag, s.air_speed = tag, speed
        s.analyses.extend(a.base)
        s.state.numerics.number_of_control_points = points
        s.flight_dynamics.force_x = s.flight_dynamics.force_z = True
        ctrl = s.assigned_control_variables
        ctrl.throttle.active = ctrl.pitch_angle.active = True
        ctrl.throttle.assigned_propulsors = [["starboard_propulsor", "port_propulsor"]]
        mission.append_segment(s)
    res = mission.evaluate()
    mp = res.segments.climb.analyses.vehicle.mass_properties
    pack = next(iter(res.segments.climb.analyses.vehicle.networks)).sources.battery_pack
    info = dict(zfw=float(mp.weight_breakdown.zero_fuel_weight), mtow=float(mp.max_takeoff),
                battery_kg=float(pack.mass_properties.mass), nominal_Wh=float(pack.maximum_energy)/3600,
                payload=float(mp.payload), elapsed=time.perf_counter()-tic, segments={})
    for s in res.segments:
        c = s.conditions
        b = c.energy.sources.battery_pack
        info["segments"][s.tag] = dict(
            ok=bool(s.state.numerics.mission_solver.converged),
            x_m=c.frames.inertial.position_vector[:,0].tolist(),
            mass=c.weights.vehicle.mass[:,0].tolist(), soc=b.state_of_charge[:,0].tolist(),
            energy=(b.energy[:,0]/3600).tolist(), power=b.outputs.power.electrical[:,0].tolist(),
            time=c.frames.inertial.time[:,0].tolist(), volts=b.voltage_under_load[:,0].tolist(),
            temp_K=b.temperature[:,0].tolist(),
            throttle=c.energy.propulsors.starboard_propulsor.throttle[:,0].tolist(),
            cl=c.aerodynamics.coefficients.lift.total[:,0].tolist(),
            cd=c.aerodynamics.coefficients.drag.total[:,0].tolist())
    legs = list(info["segments"].values())
    info["depletion_Wh"] = legs[0]["energy"][0]-legs[-1]["energy"][-1]
    info["min_soc"] = min(min(q["soc"]) for q in legs)
    info["mass_gap_kg"] = max(abs(m-info["zfw"]) for q in legs for m in q["mass"])
    info["terminal_Wh"] = sum(float(trapezoid(q["power"], q["time"]))/3600 for q in legs)
    info["continuity_Wh"] = max(abs(a["energy"][-1]-b["energy"][0]) for a,b in zip(legs,legs[1:]))
    info["range_m"] = sum(q["x_m"][-1]-q["x_m"][0] for q in legs)
    return info


def record(out, **design):
    tic = time.perf_counter()
    row = dict(design=design)
    with out.with_suffix(".log").open("a", encoding="utf-8") as log:
        print(design, file=log)
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                row.update(evaluate(**design))
                json.dumps(row, allow_nan=False)
            except Exception:
                row = dict(design=design, error=traceback.format_exc(), elapsed=time.perf_counter()-tic)
                print(row["error"])
    with out.open("a", encoding="utf-8") as f:
        print(json.dumps(row, allow_nan=False), file=f)
    print(design, row.get("zfw"), row.get("elapsed"), row.get("error","")[-250:], flush=True)
    return row


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.touch(exist_ok=False)
    for plane in sys.argv[2:]:
        record(out, plane=plane)
