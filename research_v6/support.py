"""Controlled three-axis compliance experiment. One gauge, one load, two decisions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from research_v2.report import export
from research_v5.operator import Experiment, inner
from research_v5.value import gain
from .competition import bounds, coefficients, future, project

ANGLES = np.arange(8)*np.pi/8
DIRECTIONS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], 1)
SEEDS = range(2610000, 2610256)


def make(seed, mode='normal'):
    """Four material families. Unit loads, four different material allocations each."""
    rng = np.random.default_rng(seed)
    n = 16
    family = np.repeat(np.arange(4), 4)
    # Unit length, fixed total area. Three uncertain material compliances per family.
    area = .4+1.8*rng.dirichlet([2., 2., 2.], n)
    mean = rng.uniform(2.6, 3.4, (4, 3))[family] / area
    sd = mean*rng.uniform(.06, .16, (4, 3))[family]
    limit = rng.uniform(8.7, 11.3, n)
    same = family[:, None] == family
    K = [np.outer(s, s)*same for s in sd.T]
    # Small independent assembly compliance deviation in the third stage.
    J = sum(K)+.04**2*np.eye(n)
    noise = {'normal': .06, 'weak': 1.2, 'null': .06}[mode]
    zero = np.zeros_like(J)
    X, Y = K[:2] if mode != 'null' else (zero, zero)
    # Null instrument is disconnected. Neither J nor its prior changes.
    T = np.block([[J, X, Y], [X, X+noise**2*np.eye(n), zero],
                  [Y, zero, Y+noise**2*np.eye(n)]])
    return Experiment(np.r_[mean.sum(axis=1), mean[:, 0], mean[:, 1]], T, limit, 10.), noise


def compress(f):
    """For each first outcome keep one best unaffected outside option, exactly."""
    changed = np.any(f.D != 0., axis=1)
    if not changed.any() or changed.all():
        return f
    # Unaffected costs have constant conditional means, but the best may depend on b.
    other = np.flatnonzero(~changed)
    q = f.ordinary()[:, other]
    i = np.unique(other[q.argmax(axis=1)])
    ids = np.r_[np.flatnonzero(changed), i]
    return f._replace(mu=f.mu[:, ids], sd=f.sd[ids], cap=f.cap[ids], D=f.D[ids])


def scores(e, x, k=20, l=25):
    raw, L = future(e, x, k)
    f = compress(raw)
    q = f.ordinary()
    ref = q.argmax(axis=1)
    z, w = inner(1, l)
    loading = project(f, L, DIRECTIONS)
    pre = coefficients(f, 6)
    tab = [bounds(f._replace(D=row[:, None]), precomputed=pre) for row in loading]
    sd = np.sqrt(np.maximum(0., f.sd**2-loading**2))
    mu = f.mu[:, None, None, :]+z[None, None, :, :]*loading[:, None, :]
    val = gain(mu, sd[:, None, :], f.cap, f.b[:, None, None, None])
    keep = val[np.arange(len(q)), :, :, ref]
    inc = (val.max(axis=-1)-keep) @ w
    joint = f.base()+f.w @ inc
    # Unconstrained posterior-mean KG on the same scalar readout; include observed x.
    # Cost threshold 10 is the previously observed feasible baseline.
    all_rows = project(raw, L, DIRECTIONS)
    means = raw.mu[:, None, None, :]+z[None, None, :, :]*all_rows[:, None, :]
    # Reuse outer nodes, including draws failing the cap for x.
    from research_v5.operator import outer
    u, _ = outer(e.mean[x], np.sqrt(e.cov[x, x]), e.best, e.cap[x], k)
    j = e.mean[x]+np.sqrt(e.cov[x, x])*u
    kg = f.w @ (np.maximum(0., e.best-np.minimum(j[:, None, None], means.min(axis=-1))) @ w)
    info = np.sum((DIRECTIONS@L)**2, axis=1)
    return [dict(**row, joint=joint[h], immediate=f.w@f.first, kg=kg[h], variance=info[h])
            for h, row in enumerate(tab)]


def nominate(t):
    def table(k):
        return np.array([[r[k] for r in row] for row in t])
    def pick(a):
        return tuple(map(int, np.unravel_index(a.argmax(), a.shape)))
    joint, base = table('joint'), table('base')
    x = int(base[:, 0].argmax())
    d = int(joint[:, 0].argmax())
    j = pick(joint)
    v = table('variance')
    # At null all angles are equivalent. Treat machine ties consistently.
    h = int(np.round(v[x], 12).argmax())
    moves = dict(Ordinary=(x, 0), Hidden=(x, -1),
                 Gauge=(x, int(joint[x].argmax())), Design=(d, 0), Joint=j,
                 Pair=pick(table('proposal')), Greedy=(int(table('immediate')[:, 0].argmax()), 0),
                 Variance=(x, h), KG=pick(table('kg')), Info=pick(np.round(v, 12)),
                 Reorient=(d, int(joint[d].argmax())))
    return moves, table('upper') < table('lower').max()-1.e-12


def verify(e, x, h, sample, angle_error=0.):
    """Score a committed action independently. Integrate the last cost analytically.

    The true gauge is rotated in the calibration stress test. The decision maker
    conditions on the nominal reading, including its nominal offset and scale.
    """
    ids = e.indices(x, 2)
    L = np.linalg.cholesky(e.cov[np.ix_(ids, ids)])
    A = np.linalg.solve(L, e.cov[ids, :e.n]).T
    mean = e.mean[:e.n] + sample[:, :1]*A[:, 0]
    b = np.where(mean[:, x] <= e.cap[x], np.clip(mean[:, x], 0., e.best), e.best)
    v = e.cov.diagonal()[:e.n]-A[:, 0]**2
    choice, spread = mean, v
    if h >= 0:
        def direction(angle):
            return np.array([np.cos(angle), np.sin(angle)])
        w, u = direction(ANGLES[h]), direction(ANGLES[h]+angle_error)
        norm = np.linalg.norm(w@L[1:, 1:])
        actual = np.linalg.norm(u@L[1:, 1:])
        d = A[:, 1:]@(w@L[1:, 1:])/norm
        t = A[:, 1:]@(u@L[1:, 1:])/actual
        offset = (u-w)@(e.mean[ids[1:], None]+L[1:, :1]*sample[:, 0])
        choice = mean + (offset+actual*sample[:, 1])[:, None]/norm*d
        spread = v-d*d
        mean = mean+sample[:, 1:2]*t
        v = v-t*t
    q = gain(choice, np.sqrt(np.maximum(0., spread)), e.cap, b[:, None])
    q[:, x] = -np.inf
    y = q.argmax(axis=1)
    g = gain(mean[np.arange(len(y)), y], np.sqrt(np.maximum(0., v[y])), e.cap[y], b)
    return float(np.mean(e.best-b+g))


def run(job):
    seed, mode = job
    e, _ = make(seed, mode)
    t = [scores(e, x) for x in range(e.n)]
    moves, pruned = nominate(t)
    rows = []
    probes = [ndtri(qmc.Sobol(2, scramble=True, seed=seed+shift).random_base2(12))
              for shift in (20000, 40000)]
    cache = {}
    for name, (x, h) in moves.items():
        if (x, h) not in cache:
            a, b = [verify(e, x, h, sample) for sample in probes]
            miss = (verify(e, x, h, probes[0], np.pi/12)
                    if mode == 'normal' and h >= 0 else a)
            cache[x, h] = (a, b, miss)
        a, b, miss = cache[x, h]
        r = t[x][max(h, 0)]
        rows.append(dict(seed=seed, mode=mode, policy=name, x=x, h=h, value=(a+b)/2,
            repeat1=a, repeat2=b, rotated=miss, planned=r['joint'] if h >= 0 else r['base'],
            base=r['base'], lower=r['lower'] if h >= 0 else r['base'],
            upper=r['upper'] if h >= 0 else r['base'], excluded=int(pruned.sum()),
            screened_winner=int(pruned[moves['Joint']])))
    return rows


if __name__ == '__main__':
    jobs = [(s, mode) for s in SEEDS for mode in ('normal', 'weak', 'null')]
    with ProcessPoolExecutor(int(sys.argv[2])) as workers:
        export(Path(sys.argv[1]), 'support', [r for t in workers.map(run, jobs) for r in t])
