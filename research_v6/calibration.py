"""Post-hoc calibration stress. Freeze both selected first design and gauge."""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.special import ndtri, softmax
from scipy.stats import qmc
from research_v2.report import export
from research_v5.value import gain
from .support import ANGLES, make
from .interval import continuous


def guarded(Q, p):
    """Choose a successor that cannot hurt relative to ignoring the gauge.

    Axis order: plausible calibration, observation, successor.
    The true conditional response must be among these scenarios.
    """
    i = np.arange(len(p))
    margin = (Q - Q[:, i, p, None]).min(axis=0)
    return margin.argmax(axis=1)


def stress(job):
    seed, x, h = job
    e, _ = make(seed)
    ids = e.indices(x, 2)
    y = np.delete(np.arange(e.n), x)
    L = np.linalg.cholesky(e.cov[np.ix_(ids, ids)])
    A = np.linalg.solve(L, e.cov[np.ix_(ids, y)]).T
    z, t, u = ndtri(qmc.Sobol(3, scramble=True, seed=seed+70000).random_base2(12)).T
    j = e.mean[x]+L[0, 0]*z
    b = np.where(j <= e.cap[x], np.clip(j, 0., e.best), e.best)
    m = e.mean[y]+z[:, None]*A[:, 0]
    v = e.cov.diagonal()[y]-A[:, 0]**2
    T = e.mean[ids[1:], None]+L[1:, :1]*z
    q = gain(m, np.sqrt(v), e.cap[y], b[:, None])
    p = q.argmax(axis=1)
    i = np.arange(len(p))
    # Two independent physical readouts are a relaxation, not an equal-budget method.
    pair = gain(m+t[:, None]*A[:, 1]+u[:, None]*A[:, 2],
                np.sqrt(np.maximum(0., v-np.sum(A[:, 1:]**2, axis=1))), e.cap[y], b[:, None])
    extra = np.mean(pair.max(axis=1)-pair[i, p])
    def observation(error):
        angle = ANGLES[h]+np.deg2rad(error)
        a = np.array([np.cos(angle), np.sin(angle)])
        sd = np.linalg.norm(a@L[1:, 1:])
        return a@T, sd, A[:, 1:]@(a@L[1:, 1:])/sd
    grid = [observation(angle) for angle in (-15, 0, 15)]
    rows = []
    for angle in (-15, 0, 15, 7.5, 30):
        centre, sigma, d = observation(angle)
        measured = centre+sigma*t
        true = gain(m+t[:, None]*d, np.sqrt(np.maximum(0., v-d*d)), e.cap[y], b[:, None])
        Q, logp = [], []
        for mu, s, slope in grid:
            zeta = (measured-mu)/s
            Q.append(gain(m+zeta[:, None]*slope, np.sqrt(np.maximum(0., v-slope*slope)),
                          e.cap[y], b[:, None]))
            logp.append(-np.log(s)-.5*zeta*zeta)
        Q = np.array(Q)
        mix = np.sum(softmax(np.array(logp), axis=0)[:, :, None]*Q, axis=0)
        actions = dict(nominal=Q[1].argmax(axis=1), mixture=mix.argmax(axis=1),
                       guard=guarded(Q, p), calibrated=true.argmax(axis=1))
        actions['interval'] = continuous(p, actions['guard'], m, v, A[:, 1:], e.cap[y],
                                         b, T, L[1:, 1:], measured, ANGLES[h])
        for policy, choice in actions.items():
            diff = true[i, choice]-true[i, p]
            rows.append(dict(seed=seed, x=x, h=h, angle=angle, policy=policy,
                             against_ignored=np.mean(diff), frequency=np.mean(choice != p),
                             harm=np.mean(diff < -1e-10), both=extra))
    return rows


if __name__ == '__main__':
    root = Path(sys.argv[1])
    with (root/'support.csv').open() as f:
        jobs = [(int(r['seed']), int(r['x']), int(r['h'])) for r in csv.DictReader(f)
                if r['policy'] == 'Joint' and r['mode'] == 'normal']
    with ProcessPoolExecutor(int(sys.argv[2])) as proc:
        export(root, 'calibration', [r for rows in proc.map(stress, jobs) for r in rows])
