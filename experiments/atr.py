"""RCAIDE hybrid ATR 72 evaluation. Keep the upstream verification case read-only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ["MPLBACKEND"] = "Agg"
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.getenv("AACBO_RCAIDE", ROOT.parent / "RCAIDE开发/.acceptance/rcaide-shallow"))
sys.path.insert(0, str(SRC))
import numpy as np
import scipy
import RCAIDE
from VnV.Verification.network_hybrid import hybrid_network_test as ref

TRUTH = {"series": .6941115346516136, "parallel": .6938790189419209}


def run(arch, split=.5):
    tic = time.perf_counter()
    vehicle = getattr(ref, arch + "_hybrid_vehicle_setup")()
    configs = getattr(ref, arch + "_hybrid_configs_setup")(vehicle)
    analyses = ref.analyses_setup(configs, weights_method="electric")
    mission = ref.missions_setup(analyses, "optimize", "energy").base_mission
    mission.segments.cruise.hybrid_power_split_ratio = split
    results = mission.evaluate()
    seg = results.segments.cruise
    c = seg.conditions
    net = seg.analyses.vehicle.networks.network
    mp = seg.analyses.vehicle.mass_properties
    pack = next(s for s in net.sources if "battery" in s.tag)
    bat = c.energy.sources[pack.tag]
    cl = float(c.aerodynamics.coefficients.lift.total[2,0])
    mass = c.weights.vehicle.mass[:,0]
    fuel = c.energy.sources.fuel_tank.fuel_mass[:,0]
    zfw = float(mp.weight_breakdown.zero_fuel_weight)
    return dict(converged=bool(seg.state.numerics.mission_solver.converged),
                batt_kg=float(pack.mass_properties.mass), payload_kg=float(mp.payload),
                zero_fuel_kg=zfw, mtow_kg=float(mp.max_takeoff), fuel_kg=fuel.tolist(),
                fuel_burn_kg=float(fuel[0]-fuel[-1]), mass_decrease_kg=float(mass[0]-mass[-1]),
                mass_mismatch_kg=float(zfw+fuel[0]-mass[0]),
                battery_depletion_MJ=float(bat.energy[0,0]-bat.energy[-1,0])/1e6,
                throttle=c.energy.propulsors.starboard_propulsor.throttle[:,0].tolist(),
                cl=cl, relative_error=abs(cl/TRUTH[arch]-1) if split == .5 else None,
                mass_kg=mass.tolist(), mdot=c.weights.vehicle.mass_rate[:,0].tolist(),
                soc=bat.state_of_charge[:,0].tolist(), energy_MJ=(bat.energy[:,0]/1e6).tolist(),
                time_s=c.frames.inertial.time[:,0].tolist(), power_kW=(bat.outputs.power.electrical[:,0]/1e3).tolist(),
                elapsed_s=time.perf_counter()-tic)


def provenance():
    files = [Path(ref.__file__), *(Path(getattr(ref, a+"_hybrid_vehicle_setup").__code__.co_filename)
                                   for a in TRUTH)]
    return dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                rcaide=RCAIDE.__file__, sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--splits", type=float, nargs="+", default=[.5])
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as f:
        for rep in range(args.repeat):
            for split in args.splits:
                for arch in TRUTH:
                    row = dict(arch=arch, split=split, rep=rep, environment=provenance())
                    try:
                        row.update(run(arch, split))
                    except Exception:
                        row.update(error=traceback.format_exc())
                        print(row["error"])
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    print(arch, split, row.get("cl"), row.get("elapsed_s"), flush=True)
