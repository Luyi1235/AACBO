"""Two-sided wing mass sensitivity. Only changes a process-local return value."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

from .flight import c, solver, evaluate
from .physics import cases


def sensitivity(task):
    from RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Conventional.General_Aviation import FLOPS
    directory, prefix, scale, x = task
    original = FLOPS.compute_wing_weight
    def perturbed(*args, **kwargs):
        return scale*original(*args, **kwargs)
    name = f'wing{round(100*scale)}_{prefix}'
    job = c.job(x, name)
    with patch.object(FLOPS,'compute_wing_weight',perturbed):
        evaluate(directory/(name+'.json'),x,dict(wing_factor=scale),job)


if __name__ == '__main__':
    tasks = [(Path(sys.argv[2]),job['uid'][5:],factor,x)
             for job,x in cases() if job['uid'].startswith('grid_') for factor in (.95,1.05)]
    with ProcessPoolExecutor(2,initializer=solver,initargs=(sys.argv[1],)) as pool:
        list(pool.map(sensitivity,tasks))
