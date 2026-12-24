"""Information controls and likelihood-fitted mixed-variable GP baseline."""
from dataclasses import replace
import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.optimize import minimize

from aacbo import Known, Learned
from experiment_c_20261218 import c4_problem as c
from .policy import PolicyGraph


def evidence(theta, d2, different, z, nugget):
    """Negative log marginal likelihood with analytic derivatives.

    d2 is (feature, row, row). theta = log length scales and a two-task correlation.
    """
    scaled = d2 * np.exp(-2 * theta[:-1, None, None])
    r = np.sqrt(5. * scaled.sum(axis=0))
    base = (1. + r + r*r/3.) * np.exp(-r)
    task = np.where(different, theta[-1], 1.)
    eye = np.eye(len(z))
    L = cholesky(base * task + nugget * eye, lower=True)
    alpha = cho_solve((L, True), z)
    nll = .5 * z @ alpha + np.log(np.diag(L)).sum()
    weight = .5 * (cho_solve((L, True), eye) - np.outer(alpha, alpha))
    derivative = (5./3.) * (1. + r) * np.exp(-r) * task
    grad = np.einsum('ij,kij->k', weight * derivative, scaled)
    return float(nll), np.r_[grad, (weight * base * different).sum()]


def tune(node, observed, groups):
    x = np.array([[r[k] for k in node.parents] for r in observed])
    z = (np.array([r[node.name] for r in observed]) - node.mean) / node.sd
    different = groups[:, None] != groups
    d2 = ((x[:, None, :] - x[None, :, :])**2).transpose(2, 0, 1)
    d = x.shape[1]
    initial = np.r_[np.log(node.scales), .5]
    args = (d2, different, z, node.nugget)
    best = minimize(evidence, initial, args=args, jac=True, method='L-BFGS-B',
                    bounds=[(np.log(.05), np.log(5.))]*d + [(0.,1.)],
                    options={'maxiter': 60})
    if not np.isfinite(best.fun) or best.fun > evidence(initial, *args)[0]:
        raise ArithmeticError('Invalid GP likelihood optimum')
    return replace(node, scales=tuple(np.exp(best.x[:-1])), rho=float(best.x[-1]))


def control_graph(method, history):
    """Same legal space, budget and acquisition. No precomputed test responses."""
    network = method == 'Network'
    base = c.graph('AACBO' if network else 'MixedBO', history)
    targets = {'terminal'} if network else set(base.specs)
    paths = {}
    for b, path in base.paths.items():
        dims = ('area_n','ar_n','taper_n','twist_n','speed_n','climb_n','arc_cos','arc_sin')
        # Inactive knee maps to the origin, equally distant from every active knee.
        prefix = [
            Known('arc_cos', ('eta_n','taper'), lambda e,t: (t<1.)*np.cos(.5*np.pi*e)),
            Known('arc_sin', ('eta_n','taper'), lambda e,t: (t<1.)*np.sin(.5*np.pi*e))]
        if network:
            prefix.append(Known('total_n', ('mass',), lambda m: m/5670.))
            dims += ('total_n',)
        elif method == 'Features':
            kg, ah = c.CELLS[b]
            prefix += [Known('pack_n', ('parallel',), lambda p,k=kg: p*120*1.42*k/1500),
                       Known('cap_n', ('parallel',), lambda p,a=ah: p*120*3.6*a/320000),
                       Known('qS', ('speed','area'), lambda v,s: (v/64.5)**2*s/39),
                       Known('inv', ('qS','ar'), lambda q,a: 10/(q*a))]
            dims += ('parallel_n','pack_n','cap_n','qS','inv')
        elif method == 'ARD':
            dims += ('parallel_n',)
        else:
            raise ValueError(method)
        nodes = []
        for n in path:
            if n.name in targets:
                y = [r['values'][n.name] for r in history if r['status']=='complete']
                sd = float(np.std(y))
                n = Learned(n.name, dims, (.5,)*len(dims), float(np.mean(y)),
                            sd if sd > 1.e-12 else 1., rho=.5)
            nodes.append(n)
        paths[b] = prefix + nodes
    prior = PolicyGraph(base, paths, False)
    valid = [r for r in history if r['status']=='complete']
    observed = [prior.observed(r['design'], r['values']) for r in valid]
    groups = np.array([r['design']['branch'] for r in valid])
    fitted = {k:tune(prior.specs[k], observed, groups) for k in sorted(targets)}
    fitted_paths = {b:[fitted.get(n.name,n) for n in path] for b,path in paths.items()}
    return PolicyGraph(base, fitted_paths, False)
