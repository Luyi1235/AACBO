"""After-policy calibration audit. Never imported by selection code."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from research_v2.report import export
from .replay import C_SEEDS, load
from .flight import law, observe


def run(s):
    hist, pool = load(s, None)
    out = []
    for mode in ("excitation", "constant", "fit"):
        e, meta = law(hist, [d['row']['design'] for _, d in pool], uniform=mode == 'constant', refit=mode == 'fit')
        for i, (_, d) in enumerate(pool):
            if d['row']['status'] != 'complete':
                continue
            obs = observe(d, i, meta)
            ids = e.indices(i, 3)
            # Conditional on ordinary J,W, are the innovations calibrated?
            L = np.linalg.cholesky(e.cov[np.ix_(ids, ids)])
            z = np.linalg.solve(L[:2, :2], obs[:2]-e.mean[ids[:2]])
            mu = e.mean[ids].copy()
            mu[2:] += L[2:, :2]@z
            sd = np.sqrt(e.cov.diagonal()[ids])
            sd[2:] = np.linalg.norm(L[2:, 2:], axis=1)
            for j, ch in enumerate(['J', 'W', 'A|JW', 'P|JW']):
                err = abs(obs[j]-mu[j])
                out.append(dict(seed=s, x=i, noise=mode,
                                channel=ch, actual=obs[j], mean=mu[j], sd=sd[j], error=err,
                                covered=int(err <= 1.95996398454*sd[j]),
                                logloss=.5*np.log(2*np.pi*sd[j]**2)+.5*(err/sd[j])**2))
    return out


if __name__ == '__main__':
    with ProcessPoolExecutor(int(sys.argv[2])) as proc:
        export(Path(sys.argv[1]), 'prediction', [r for batch in proc.map(run, C_SEEDS) for r in batch])
