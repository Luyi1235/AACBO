"""V15. Continuous adjustments conditional on architecture, pack and active reserve.
Only the current trajectory's observations are used. Every posterior query is counted.
"""
from math import sqrt
import numpy as np
from v14.search import c,architecture,transfer,unit,around,score,ranking,details
from v14 import search as legacy
from .model import fit

ARMS=('V15','Energy','RawMap','Within','Pair','All','State','FixedNoise')
def cell(x):
    return (architecture(x),x['parallel'])

def nominal(x):
    return (4079+15*(x['area']-39)+117*(x['ar']-10)+510*(x['taper']-.75)
            +82*x['eta']*(1-x['taper'])+120*1.42*c.CELLS[x['branch']][0]*x['parallel'])

def load_map(x,y,mass,enabled=True):
    """Preserve nominal M/(S V²); only the proposal uses the mass increment."""
    if not enabled or (x["area"]==y["area"] and nominal(x)==nominal(y)):return dict(y)
    target=mass+nominal(y)-nominal(x)
    speed=y['speed']*sqrt(max(1.,target)*x['area']/(mass*y['area']))
    return dict(y,speed=float(np.clip(speed,*c.BOUNDS['speed'])))

def margin(x,t,f,energy_only):
    energy=t[4]-f
    charge=t[2]-.35*x['parallel']*unit(x['branch'])
    return float(energy if energy_only else max(energy,charge))

def active(k):
    return [name for name in c.BOUNDS if not ((name=='eta' and k<4) or (name=='taper' and k<2))]

def bounds(name):
    lo,hi=c.BOUNDS[name]
    if name=='taper':hi-=1e-7
    if name=='eta':lo+=1e-7
    return lo,hi

def axis(x,name,r):
    lo,hi=bounds(name);a=x[name];step=(hi-lo)*r
    if a-lo<step*.25:return [min(hi,a+step*.5),min(hi,a+step)]
    if hi-a<step*.25:return [max(lo,a-step*.5),max(lo,a-step)]
    return [max(lo,a-step),min(hi,a+step)]

def vertex(base,deltas,losses):
    """Bounded minimizer of the axis quadratic, including its endpoints."""
    u,v=deltas
    a,b=losses
    if abs(u*v*(v-u))<1e-17:return (0.,u,v)[int(np.argmin([base,a,b]))]
    s=(a-base)/u;t=(b-base)/v
    h=(t-s)/(v-u);g=s-u*h
    if h>0:return float(np.clip(-.5*g/h,min(0.,u,v),max(0.,u,v)))
    return (0.,u,v)[int(np.argmin([base,a,b]))]

def make_menu(p,h,best,seed,arm):
    rng=np.random.default_rng([seed,len(h),15])
    def key(x):
        return cell(x)+tuple(round((x[name]-lo)/(hi-lo),9) for name,(lo,hi) in c.BOUNDS.items())
    seen={key(row['design']) for row in h}
    pts=[];values=[];source=[]
    aligned=arm!='RawMap'
    def add(batch,kind):
        start=len(pts)
        ids=[]
        for x in batch:
            ident=key(x)
            if ident in seen:
                ids.append(None);continue
            seen.add(ident);ids.append(len(pts));pts.append(x);source.append(kind)
        if len(pts)>start:values.extend(score(p,pts[start:],h,best))
        return ids
    coverage=[]
    for k in range(6):
        b=('nmc','lfp')[k%2]
        for count in c.LEVELS[b]:
            x=transfer(c.decode(b,rng.random(8)),k)
            coverage.append(dict(x,parallel=count))
    add(coverage,'global')
    inc=min((r for r in h if r['feasible']),key=lambda r:r['objective'],default=None)
    top=ranking(np.asarray(values))
    anchor=inc['design'] if inc else pts[top[0]]
    mass=5670+inc['constraints']['overweight'] if inc else nominal(anchor)
    fallback={}
    for i in top:fallback.setdefault(architecture(pts[i]),pts[i])
    matched=[]
    for x in coverage:
        k=architecture(x)
        ref,m=anchor,mass
        if arm=='Within' and k!=architecture(anchor):
            local=min((r for r in h if r['feasible'] and architecture(r['design'])==k),
                      key=lambda r:r['objective'],default=None)
            ref=local['design'] if local else fallback[k]
            m=5670+local['constraints']['overweight'] if local else nominal(ref)
        y=dict(transfer(ref,k),parallel=x['parallel'])
        matched.append(load_map(ref,y,m,aligned))
    add(matched,'matched')
    order=ranking(np.asarray(values))
    f=best if best is not None else float(values[order[0]][4])
    def binding(i):
        x=pts[i];v=values[i]
        return v[2]-.35*x['parallel']*unit(x['branch'])>v[4]-f
    def loss(i):
        return margin(pts[i],values[i],f,arm=='Energy')
    # A measured center may guide steps but is never rescored or returned.
    paid=None
    if inc:
        paid=len(pts)
        ref=np.zeros(9)
        ref[2]=inc['capacity']*(.35+inc['constraints']['reserve'])
        ref[4]=best
        pts.append(anchor);values.append(ref);source.append('observed')
    picks=[paid if inc else int(order[0])]
    # Compare the two limiting mechanisms in the incumbent architecture.
    # The second configuration minimizes the worse predicted excess on
    # the other side of the energy/reserve boundary, if represented.
    k0=architecture(pts[picks[0]])
    others=[int(i) for i in order if cell(pts[i])!=cell(pts[picks[0]])]
    same=[i for i in others if architecture(pts[i])==k0]
    opposite=[i for i in same if binding(i)!=binding(picks[0])]
    def joint_excess(i):
        return margin(pts[i],values[i],f,False)
    picks.append(min(opposite or same or others,key=joint_excess))
    # A third design tests transfer to another wing or chemistry.
    picks.append(next(int(i) for i in order if architecture(pts[i])!=k0))
    start_cells=[cell(pts[i]) for i in picks]
    # Centers are updated by the posterior mean; final ranking always uses constrained EI.
    for radius in (.24,.095,.038):
        requests=[];locations=[]
        for i in picks:
            x=pts[i];axes={}
            for name in active(architecture(x)):
                loc=[]
                for val in axis(x,name,radius):
                    y=dict(x,**{name:val})
                    loc.append(len(requests));requests.append(load_map(x,y,nominal(x),aligned))
                axes[name]=loc
            locations.append(axes)
        ids=add(requests,'stencil')
        def index(q):
            return ids[q]
        proposals=[];groups=[]
        for i,axes in zip(picks,locations):
            x=pts[i];y=dict(x);g=[i]
            for name,loc in axes.items():
                valid=[index(q) for q in loc if index(q) is not None]
                g.extend(valid)
                if len(valid)<2:
                    y[name]=pts[min([i]+valid,key=loss)][name]
                    continue
                du=[requests[q][name]-x[name] for q in loc]
                step=vertex(loss(i),du,[loss(q) for q in valid])
                y[name]=float(np.clip(x[name]+step,*bounds(name)))
            groups.append(g)
            proposals.append(load_map(x,y,nominal(x),aligned))
        updates=add(proposals,'joint')
        picks=[min(g+([] if j is None else [j]),key=loss) for g,j in zip(groups,updates)]
    limit=406+int(inc is not None)
    assert len(pts)<=limit
    # Spend the unused quota, including skipped duplicates, on local uncertainty.
    while len(pts)<limit:
        extra=[]
        for i in range(limit-len(pts)):
            x=pts[picks[i%len(picks)]]
            y=around(x,architecture(x),rng,.04)
            extra.append(load_map(x,y,nominal(x),aligned))
        add(extra,'local')
    if paid is not None:
        for seq in (pts,values,source):seq.pop(paid)
    return pts,np.asarray(values),source,start_cells

def propose(arm,rows,seed):
    if arm not in ARMS or not 12<=len(rows)<48:raise ValueError((arm,len(rows)))
    if sum(r['status']=='complete' for r in rows)<4:return legacy.propose('V14',rows,seed)
    seq=int(np.random.default_rng([seed,len(rows),1400]).integers(2**31))
    _,h,best,p=fit(rows,seq,arm if arm in ('All','State','Pair','FixedNoise') else 'Adaptive')
    pts,t,src,configs=make_menu(p,h,best,seed,arm)
    i=int(ranking(t)[0]);x=pts[i]
    c.job(x,'validation')
    detail=details(p,t,i,best)
    if hasattr(p,'smooth'):
        detail['smooth_probability']=dict(zip(detail['weights'],p.smooth.tolist()))
        detail['joint_weights']=dict(zip(detail['weights'],p.joint.tolist()))
    detail.update(arm=arm,source=src[i],architecture=architecture(x),positive_MC=int((t[:,3]>0).sum()),
                  starts=configs,expected_reserve_kWh=.35*x['parallel']*unit(x['branch'])-t[i,2])
    return x,detail
