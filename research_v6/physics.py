"""Extract the two matched responses and audit the separate reserve equation."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from research_v5.field import families
from research_v5.flight_operator import reading
from research_v5.trace import identify, polar
from research_v5.disjoint import records, C_SEEDS
from research_v2.report import export


def read(d):
    j, w, a = reading(d)
    _, contrast, _ = identify(d)
    legs = d['job']['legs']
    up, down = [d['result']['segments'][legs[k]['tag']] for k in (0, -1)]
    def delta(k):
        return np.asarray(up[k])-np.asarray(down[k])[::-1]
    u = delta('thrust_N') * legs[0]['tas_mps']
    if not u@u > 0:
        raise ValueError('No thrust contrast')
    beta = float((u @ delta('power_W'))/(u@u))
    strength = [np.linalg.norm(contrast), np.linalg.norm(u)]
    return np.array([j, w, a, beta]), np.array(strength)


def reserve(d):
    r, z = d['row'], d['result']
    chem = r['design']['branch']
    extra = (r['constraints']['reserve']+.35)*r['capacity']-r['objective']
    return extra, extra-(chem == 'lfp')*z['heat_kWh']


def audit():
    out = []
    for g, (group, _, seq) in enumerate(families()):
        for p, path, d in seq:
            (j, w, a, beta), strength = read(d)
            for q, target, other in seq:
                if abs(d['result']['kg']-other['result']['kg']) < 1e-7:
                    continue
                x = other['row']['design']
                z = polar(d, x)
                delta = z['match2']-w
                pj = j+beta*delta
                same = x['branch'] == d['job']['branch']
                n = d['job']['parallel']/x['parallel']
                heat = d['result']['heat_kWh']
                # Only compare heat for like chemistry. The true target is for scoring.
                out.append(dict(group=group, g=g, source=p+'/'+path, target=q+'/'+target,
                    same=int(same), A=a, beta=beta, lift=strength[0], thrust=strength[1],
                    unchanged=j, ratio=z['match2_J'], thrust_slope=pj,
                    linear=j+beta*(z['match1']-w), J=other['row']['objective'],
                    H0=heat, scaled=heat*n*(pj/j)**2, H=other['result']['heat_kWh']))
    return out


def summary(rows):
    for group in sorted(set(r['group'] for r in rows)):
        for method in ('unchanged', 'ratio', 'thrust_slope', 'linear', 'H0', 'scaled'):
            heat = method in ('H0', 'scaled')
            groups = defaultdict(list)
            for r in rows:
                if group == r['group'] and (not heat or r['same']):
                    groups[r['g']].append(abs(r[method]-r['H' if heat else 'J']))
            if groups:
                yield dict(group=group, method=method, groups=len(groups),
                    pairs=sum(map(len, groups.values())), mae=np.mean([np.mean(v) for v in groups.values()]),
                    maximum=max(map(max, groups.values())))


def closure():
    for s in C_SEEDS:
        hist, pool = records(s)
        for k, d in enumerate(hist+pool, 1):
            if d['row']['status'] == 'complete':
                extra, error = reserve(d)
                yield dict(seed=s, i=k, chemistry=d['job']['branch'], extra=extra, residual=error)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    data = audit()
    export(out, 'transfer', data)
    export(out, 'physics', list(summary(data)))
    export(out, 'closure', list(closure()))
