"""Synthetic stress tests with hidden, independently integrated responses.

This is a dimensionally consistent test function, not a validated aircraft model.
Its functional forms are deliberately different from the fitted GP basis.
"""
import math
from random import Random
from experiment_c_20261218 import c4_problem as c

MISSIONS = ((94,600), (114,900))
MECHANISMS = ('common','local','reverse')


def simulate(x, km, h, case, intervals=40):
    if case not in MECHANISMS:
        raise ValueError(case)
    b, p = x['branch'], x['parallel']
    s, ar, v, climb = (x[k] for k in ('area','ar','speed','climb'))
    taper, eta, twist = (x[k] for k in ('taper','eta','twist'))
    kg, ah = c.CELLS[b]
    cap = p * 120 * 3.6 * ah / 1000
    pack = p * 120 * 1.42 * kg
    wing = 1080*(s/39)**.72*(ar/10)**1.1*(1+.22*(taper-.75)+.08*eta*(1-taper))
    airframe = 3000 + wing
    mass = airframe + pack
    span_eff = .87 - .42*(taper-.66)**2 - .003*(twist+3)**2 - .05*eta*(1-taper)
    cruise = 1000*km-5000-h*sum(math.sqrt((v/w)**2-1) for w in (climb,1.5))
    if cruise <= 0:
        raise ValueError('Negative cruise')
    legs = [(0.,h,climb,h/climb), (h,h,0.,cruise/v),
            (h,h,0.,5000/v), (h,0.,-1.5,h/1.5)]
    j = loss = peak = 0.
    for lo, hi, w, dt in legs:
        for i in range(intervals):
            height = lo+(hi-lo)*(i+.5)/intervals
            q = .5*1.225*math.exp(-height/8500)*v*v
            cl = mass*9.81*math.sqrt(1-(w/v)**2)/(s*q)
            drag = q*s*(.030+.008*cl**4+cl**2/(math.pi*ar*span_eff))
            power = max(0., (drag*v+mass*9.81*w)/1000)
            u, z = power/850, (v-64)/10
            efficiency = .86-.09*(u-.6)**2-.025*z*z
            if case == 'local':
                center = .43 if b=='nmc' else .72
                efficiency -= .07*math.exp(-((u-center)/.13)**2)
            if case == 'reverse':
                efficiency += (.09 if b=='nmc' else -.09)*math.tanh(1.8*z)
            kw = power/max(.55,min(.95,efficiency))+4
            j += kw*dt/intervals/3600
            loss += .015*kw**2/500*200/p*dt/intervals/3600
            peak = max(peak,kw)
    cons = dict(overweight=mass-5670., reserve=(j+loss)/cap-.50, throttle=peak/900-1.)
    return dict(design=x, status='complete', objective=j, feasible=max(cons.values())<=0,
                constraints=cons, airframe=airframe, capacity=cap)


def inputs(seed, n=160):
    rng = Random(seed)
    return [c.wing_family(c.decode(b, [rng.random() for _ in range(8)]), rng.random())
            for _ in range(n//2) for b in c.LEVELS]


def adapted(method, rows, km, height):
    """Substitute declared mission parameters, never output-derived calibration."""
    from dataclasses import replace
    from aacbo import Known
    from .policy import prepare, PolicyGraph

    g, hist, best = prepare(method, rows)
    factor = .50/.35
    h_ratio = (height/(1000*km))/(750/102000)
    if 'soc_delta' in g.specs:
        # label = g - (J/C - allowed fraction). Translation preserves its sd.
        for row in hist:
            if row['values']:
                row['values']['soc_delta'] += .50-.35
    def adapt(node):
        if node.name == 'usage':
            return Known('usage', node.parents, lambda j,c: j/c-.50)
        if node.name == 'soc_delta':
            return replace(node, mean=node.mean+(.50-.35))
        if node.name == 'dh':
            return Known('dh', ('climb',), lambda c:(c/2.9-1)*height/(1000*km))
        if node.name != 'terminal' or not node.effects:
            return node
        scales = list(node.scales)
        scales[node.parents.index('dh')] *= h_ratio
        opts = []
        for opt in node.effects.options:
            sd = [v*factor for v in opt.sd]
            sd[1+node.parents.index('dh')] /= h_ratio
            opts.append(replace(opt, sd=tuple(sd)))
        return replace(node, scales=tuple(scales), sd=node.sd*factor,
                       effects=replace(node.effects, options=tuple(opts)))
    paths = {b:[adapt(n) for n in path] for b,path in g.paths.items()}
    graph = PolicyGraph(g, paths, g.estimate)
    graph.constraints['reserve'] = .5
    return graph, hist, best
