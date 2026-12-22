"""Flight adapter. Only completed history and proposed designs enter the posterior."""
import numpy as np
from research_v4.bridge import graph
from research_v4.data import record
from research_v5.model import fit, build, aux
from research_v5.operator import Experiment, inner
from research_v5.value import gain
from .physics import read
from .competition import bounds, future, project


def derivative_kernel(gp, Z, step):
    change = np.zeros_like(Z)
    k = gp.spec.parents.index('induced')
    change[:, k] = (1.+Z[:, k])*step
    P = np.vstack([Z, Z+change, Z-change])
    K = gp.kernel(P, P, True)
    d = len(Z)
    C = (K[:d, d:2*d]-K[:d, 2*d:])/(2*step)
    U = (K[d:2*d, d:2*d]+K[2*d:, 2*d:]-K[d:2*d, 2*d:]-K[2*d:, d:2*d])/(4*step**2)
    return np.block([[K[:d, :d], C], [C.T, U]])


def variance_components(delta, covariance, strength):
    """History-only Gaussian discrepancy with nonnegative floor and inverse excitation."""
    from scipy.optimize import minimize
    a = len(delta)
    scale = max(float(np.mean(delta**2)), 1.e-12)
    basis = np.column_stack([np.ones(len(strength)), strength**-2])
    basis *= scale/basis[:a].mean(axis=0)
    K = covariance+np.eye(a)*(1.e-10*scale)
    def loss(v):
        M = K+np.diag(basis[:a]@v)
        L = np.linalg.cholesky(M)
        alpha = np.linalg.solve(M, delta)
        grad = .5*(np.diag(np.linalg.inv(M))-alpha**2)@basis[:a]
        return np.log(np.diag(L)).sum()+.5*(delta@alpha), grad
    fits = [minimize(loss, init, method='L-BFGS-B', jac=True, bounds=[(0., None)]*2)
            for init in ([0., 0.], [1., 0.], [0., 1.], [1., 1.])]
    good = [f for f in fits if f.success and np.isfinite(f.fun)]
    if not good:
        raise ArithmeticError('Variance fit did not converge')
    return basis@min(good, key=lambda f:f.fun).x+1.e-10*scale


def channel(prior, y, strength, n, refit=False):
    """Condition once on historical slopes, estimate variance from history only."""
    a = len(y)
    idx = np.arange(n, n+a)
    pick = np.r_[:n, n+a:2*n+a]
    # Error scale proportional to inverse excitation. This is a discrepancy model.
    delta = y-prior.mean[idx]
    variance = max(np.mean((delta*strength[:a])**2), 1e-20)/strength**2
    if refit:
        variance = variance_components(delta, prior.cov[np.ix_(idx, idx)], strength)
    C = prior.cov[np.ix_(pick, idx)]
    V = prior.cov[np.ix_(idx, idx)] + np.diag(variance[:a])
    B = np.linalg.solve(V, C.T).T
    mean = prior.mean[pick] + B@delta
    cov = prior.cov[np.ix_(pick, pick)]-B@C.T
    cov[n:, n:] += np.diag(variance[a:])
    return mean, (cov+cov.T)/2, variance[a:]


def law(history, points, step=.001, uniform=False, refit=False):
    rows = [record(d) for d in history if d['row']['status'] == 'complete']
    if len(rows) != len(history):
        raise ValueError('C10 initialization must be complete')
    post, best = graph(rows, (102, 750), 'S1', 128, 77)
    base = build(rows, points, (102, 750))
    gp, = post.models['terminal'].components
    n, a = len(points), len(rows)
    X = np.empty((n, gp.x.shape[1]))
    for branch in post.graph.space.branches:
        ids = [i for i, x in enumerate(points) if x['branch'] == branch]
        if ids:
            draws = post.sample([points[i] for i in ids])
            X[ids] = np.column_stack([draws[k].mean(axis=1) for k in gp.spec.parents])
    Z = np.vstack([gp.x, X])
    K = derivative_kernel(gp, Z, step)
    noise = gp.spec.nugget*gp.spec.sd**2
    measurements, strengths = zip(*(read(d) for d in history))
    j, w, s, beta = np.array(measurements).T
    beta0 = np.mean(beta)
    prior = fit(K, w, noise)[0]
    # The conversion slope proxy uses only the work-only posterior, not the future A.
    scale = prior.mean[n:].copy()
    branch = np.array([d['row']['design']['branch'] for d in history]+[x['branch'] for x in points])
    mask = np.tile(branch[:, None] == branch, (2, 2))
    residual = fit(K*mask, j-beta0*w, noise)[0]
    strength = []
    for sy in np.log(np.array(strengths)).T:
        mu = aux(Z/np.array(gp.spec.scales), sy).mean
        strength.append(np.ones(a+n) if uniform else np.exp(np.r_[sy, mu]-np.mean(sy)))
    W, CW, va = channel(prior, s, strength[0], n, refit)
    R, CR, vp = channel(residual, (beta-beta0)*scale[:a], strength[1], n, refit)
    # Transform independent blocks (W,A) and (R,P) to the report (J,W,A,P).
    I = np.eye(n)
    O = np.zeros_like(I)
    G = np.block([[beta0*I, O], [I, O], [O, I], [O, O]])
    H = np.block([[I, O], [O, O], [O, O], [O, I]])
    cap = base.cap.copy()
    for gate in base.gate:
        cap[gate.mean > 0] = -1.
    e = Experiment(G@W+H@R, G@CW@G.T+H@CR@H.T, cap, best)
    return e, dict(beta0=beta0, scale=scale[a:], va=va, vp=vp)


def observe(d, i, meta):
    (j, w, a, beta), _ = read(d)
    return np.array([j, w, a, (beta-meta['beta0'])*meta['scale'][i]])


def sparse_integral(f, order):
    """Exact finite product rule, skipping successors dominated on its node box."""
    z, w = inner(f.D.shape[1], order)
    shifts = f.D @ z.T
    var = f.sd**2 - np.sum(f.D**2, axis=1)
    if min(var) < -1e-8:
        raise ValueError('Invalid extra projection')
    sd = np.sqrt(np.maximum(0., var))
    lo = gain(f.mu+shifts.max(axis=1), sd, f.cap, f.b[:, None])
    hi = gain(f.mu+shifts.min(axis=1), sd, f.cap, f.b[:, None])
    q = f.ordinary()
    ref = q.argmax(axis=1)
    active = hi >= lo.max(axis=1, keepdims=True)
    idx = np.arange(len(ref))
    active[idx, ref] = True
    # If the same successor wins everywhere there is no incremental value.
    use = (active.sum(axis=1) > 1) & (f.w > 0)
    a, b = np.nonzero(active[use])
    i = idx[use][a]
    inc = 0.
    if len(a):
        starts = np.r_[0, 1+np.flatnonzero(np.diff(a))]
        g = gain(f.mu[i, b, None]+shifts[b], sd[b, None], f.cap[b, None], f.b[i, None])
        inc = f.w[use] @ (np.maximum.reduceat(g, starts, axis=0)-g[b == ref[i]]) @ w
    return float(f.w@(f.first+q.max(axis=1))+inc)


def score(e, x, k, l, order):
    f, L = future(e, x, k, l)
    a, p = project(f, L, np.eye(2))
    b = bounds(f)
    return dict(x=x, **b, A=sparse_integral(f._replace(D=a[:, None]), order),
                P=sparse_integral(f._replace(D=p[:, None]), order),
                AP=sparse_integral(f, order))
