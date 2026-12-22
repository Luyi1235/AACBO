"""Single process check. Time the planning stage only, without model fitting."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from research_v2.report import export
from .competition import future
from .flight import law, sparse_integral
from .replay import C_SEEDS, load, repeated
from .screen import search, cascade


def timing(staged=False):
    group = repeated()
    for seed in C_SEEDS:
        for pool in ('random', 'repeat'):
            hist, candidates = load(seed, group if pool == 'repeat' else None)
            e, _ = law(hist, [r['row']['design'] for _, r in candidates])
            if staged:
                start = perf_counter()
                selected, first, exact = cascade(e)
                yield dict(seed=seed, pool=pool, x=selected, survivors=first,
                           integrated=exact, seconds=perf_counter()-start)
                continue
            def full():
                return int(np.argmax([sparse_integral(future(e, x, 40, 13)[0], 15)
                                      for x in range(e.n)]))
            def filtered():
                return search(e)[0]
            methods = [full, filtered]
            if (seed//1000) % 2:
                methods.reverse()
            for method in methods:
                start = perf_counter()
                selected = method()
                yield dict(seed=seed, pool=pool, method=method.__name__, x=selected,
                           seconds=perf_counter()-start)


if __name__ == '__main__':
    staged = sys.argv[2:] == ['staged']
    export(Path(sys.argv[1]), 'staged' if staged else 'timings', list(timing(staged)))
