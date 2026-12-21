"""Synthetic energy model and a development-only consistency check."""
import math
from pathlib import Path
import json
from examples.otter import CELLS

def simulate(x,L,H,case,n=40):
    b=x['chem'];p=x['parallel'];v=x['speed'];c=x['climb1'];f=x['switch_fraction'] or 1.
    kg,ah=CELLS[b];mass=4127.804798157522+p*120*1.42*kg;capacity=p*120*3.6*ah/1000
    climbs=[(0,f*H,c)]
    if f<1:climbs.append((f*H,H,x['climb2']))
    lengths=climbs+[(H,0,-1.5)]
    cruise=1000*L-5000-sum((hi-lo)/w*math.sqrt(v*v-w*w) for lo,hi,w in lengths)
    assert cruise>0 and case in ('S','R','X')
    segments=[(l,h,w,(h-l)/w) for l,h,w in climbs]+[(H,H,0,cruise/v),(H,H,0,5000/v),(H,0,-1.5,H/1.5)]
    t=e=peak=0.
    for lo,hi,w,dt in segments:
        for i in range(n):
            h=lo+(hi-lo)*(i+.5)/n
            q=.5*1.225*math.exp(-h/8500)*v*v
            cl=mass*9.81*math.sqrt(1-(w/v)**2)/(39*q)
            drag=39*q*(.030+.048*cl**2+.008*cl**4)
            P=max(0.,(drag+mass*9.81*w/v)*v)/1000
            u=P/850;z=(v-64)/10
            eta=.86-.09*(u-.6)**2-.025*z*z
            if case=='R':eta-=.07*math.exp(-((u-(.43 if b=='nmc' else .72))/.13)**2)
            if case=='X':eta+=(.09 if b=='nmc' else -.09)*math.tanh(1.8*z)
            pe=P/max(.55,min(.95,eta))+4
            pb=pe+.015*pe*pe/500*200/p
            e+=pb*dt/n/3600;t+=pe*dt/n/3600;peak=max(peak,pe)
    return dict(terminal=t,energy=e,gap=e-t,soc_delta=0.,min_soc=1-e/capacity,throttle_excess=peak/900-1)

if __name__=='__main__':
    from experiments.launch_v010 import bind
    bind('development only')
    from paper_smo_20261217.design import balanced
    pts=balanced(39100,64);out={}
    for case in 'SRX':
        a=[simulate(x,102,750,case,40) for x in pts];b=[simulate(x,102,750,case,80) for x in pts]
        def ok(r,lim):return bool(r['min_soc']>=lim and r['throttle_excess']<=0)
        out[case]=dict(n=len(pts),feasible65=sum(ok(r,.65) for r in a),feasible40=sum(ok(r,.40) for r in a),max_relative_error=max(abs(r['energy']/s['energy']-1) for r,s in zip(a,b)),flips=sum(ok(r,.4)!=ok(s,.4) for r,s in zip(a,b)))
    Path(__file__).with_name('development_check.json').write_text(json.dumps(out,indent=2),'utf8');print(out)
