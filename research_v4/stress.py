"""Synthetic stress tests with hidden, independently integrated responses.

This is a dimensionally consistent test function, not a validated aircraft model.
Its functional forms are deliberately different from the fitted GP basis.
"""
import math
from random import Random
from experiment_c_20261218 import c4_problem as c

MISSIONS = ((94,600), (114,900))
MECHANISMS = ('common','local','reverse')


def flight(x, km, h, case, intervals=40):
    if case not in (*MECHANISMS,'broken','shift'):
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
    work = j = loss = peak = 0.
    for lo, hi, w, dt in legs:
        for i in range(intervals):
            height = lo+(hi-lo)*(i+.5)/intervals
            q = .5*1.225*math.exp(-height/8500)*v*v
            cl = mass*9.81*math.sqrt(1-(w/v)**2)/(s*q)
            drag = q*s*(.030+.008*cl**4+cl**2/(math.pi*ar*span_eff))
            if case == 'broken':
                drag *= 1.+(.12 if b=='nmc' else -.12)*math.tanh((v-64.)/5.)
            if case=='shift':
                # A localized drag-rise band moves between branches.
                center=61. if b=='lfp' else 67.
                drag*=1.+.16*math.exp(-((v-center)/3.)**2)
            work += drag*v*dt/intervals/3.6e6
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
    return dict(work=work,design=x, status='complete', objective=j, feasible=max(cons.values())<=0,
                constraints=cons, airframe=airframe, capacity=cap)
