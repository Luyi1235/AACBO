"""Exploratory longitudinal trim sensitivity on six C10 recommendations.

Assumed elevator only. No tuning of the reference stability margin or CG.
This is not a new definition of the objective used in the optimization.
"""
from pathlib import Path
import math
import sys
from unittest.mock import patch
import numpy as np
from .flight import solver, save, c
from .physics import cases


def trimmed(x, name):
    from experiment_c_20261218 import space_mda as mda
    api = mda.RCAIDE
    ref = mda.ref
    mission = api.Framework.Mission.Sequential_Segments
    vehicle_setup, solve = ref.vehicle_setup, mission.evaluate
    trace = {}

    def vehicle(*args):
        v = vehicle_setup(*args)
        tail = v.wings.horizontal_stabilizer
        elevator = api.Library.Components.Wings.Control_Surfaces.Elevator()
        elevator.tag = 'elevator'
        elevator.span_fraction_start = .10
        elevator.span_fraction_end = .90
        elevator.chord_fraction = .35
        tail.append_control_surface(elevator)
        return v

    def static_balance(segment):
        # Steady legs: solve My/(q S MAC)=0 directly. Do not divide by a
        # dynamics-only inertia tensor, which is undefined for these tails.
        segment.flight_dynamics.moment_y = False
        try:
            api.Library.Mission.Common.Residuals.flight_dynamics(segment)
        finally:
            segment.flight_dynamics.moment_y = True
        state = segment.state
        cond = state.conditions
        q = cond.freestream.dynamic_pressure[:,0]
        cm = cond.frames.wind.total_moment_vector[:,1] / (q*x['area']*job['geometry']['mac'])
        state.residuals.mission.moment_y = cm[:,None]

    def run(self, *args, **kwargs):
        for seg in self.segments:
            seg.flight_dynamics.moment_y = True
            seg.process.iterate.residuals.flight_dynamics = static_balance
            ele = seg.assigned_control_variables.elevator_deflection
            ele.active = True
            ele.assigned_surfaces = [['elevator']]
            ele.bounds = [[-math.radians(25.),math.radians(25.)]]
        result = solve(self, *args, **kwargs)
        for seg in result.segments:
            cond = seg.conditions
            trace[seg.tag] = dict(
                moment_Nm=cond.frames.wind.total_moment_vector[:,1].tolist(),
                residual=seg.state.residuals.mission.moment_y[:,0].tolist(),
                q_Pa=cond.freestream.dynamic_pressure[:,0].tolist(),
                aerodynamic_Nm=cond.frames.wind.moment_vector[:,1].tolist(),
                elevator_deg=np.rad2deg(cond.control_surfaces.elevator.deflection[:,0]).tolist())
        return result

    job = c.job(x, name)
    with patch.object(ref, 'vehicle_setup', vehicle), \
            patch.object(mission, 'evaluate', run):
        r = c.evaluate(job)
    ok = (not r['flags'] and len(trace)==4 and all(
        min(t['q_Pa']) > 0 and max(map(abs,t['residual'])) <= 1.e-5 and
        max(map(abs,t['elevator_deg'])) <= 25. and max(map(abs,t['moment_Nm'])) < 1.
        for t in trace.values()))
    return dict(job=job, result=r, trim=trace, trim_valid=ok)


if __name__ == '__main__':
    solver(sys.argv[1])
    for job, x in cases():
        if job['uid'].startswith('grid_'):
            name = job['uid'].replace('grid_', 'trim_')
            out = Path(sys.argv[2]) / (name+'.json')
            if not out.exists():
                d = trimmed(x, name)
                save(out, d)
                print(name, d['trim_valid'], d['result']['flags'], flush=True)
