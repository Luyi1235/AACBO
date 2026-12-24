"""A fixed 406-point budget for the six C10 architectures.
Each local geometry is scored at one reference count, then at two legal
counts near the consumption boundary predicted for that geometry.
"""
import numpy as np
from aacbo import Config
from experiment_c_20261218 import c4_problem as c
from v13.model import groups
from .decision import fit,ranking,score,details

ARMS=('V14','All','State','Tied','Pair','PoolOnly','IntegralOnly','Neighbor','V13B')
def architecture(x):return groups(x)[3]
def unit(b):return 120*3.6*c.CELLS[b][1]/1000
def transfer(x,k):
    b=('nmc','lfp')[k%2]; w=k//2
    target=x['parallel']*unit(x['branch'])/unit(b)
    p=min(c.LEVELS[b],key=lambda z:abs(z-target))
    t=x['taper'] if x['taper']<1 else np.mean(c.BOUNDS['taper'])
    e=x['eta'] if x['eta']>0 else np.mean(c.BOUNDS['eta'])
    return dict(x,branch=b,parallel=p,taper=float(t) if w else 1.,eta=float(e) if w==2 else 0.)

def around(x,k,rng,radius):
    q=transfer(x,k)
    for name,(lo,hi) in c.BOUNDS.items():
        if (name=='eta' and k<4) or (name=='taper' and k<2):continue
        h=radius*(hi-lo)
        q[name]=float(rng.uniform(max(lo,q[name]-h),min(hi,q[name]+h)))
    return q

def levels(x,used,project):
    P=c.LEVELS[x['branch']];p=x['parallel']
    target=used/(.35*unit(x['branch'])) if project else p
    others=[q for q in P if q!=p]
    # Reference plus floor/ceiling brackets, with adjacent legal levels if
    # one endpoint is already the reference or the crossing lies outside.
    lo=[q for q in P if q<=target];hi=[q for q in P if q>=target]
    order=([lo[-1]] if lo else [])+([hi[0]] if hi else [])
    order+=sorted(others,key=lambda q:(abs(q-target),q))
    out=list(dict.fromkeys(v for v in order if v!=p))[:2]
    return [dict(x,parallel=v) for v in out]

def pool(p,h,best,seed,project=True,integrate=True):
    space=p.graph.space
    rng=np.random.default_rng([seed,len(h),14])
    seen={space.key(t['design']) for t in h}
    points=[];table=[];sources=[]
    def add(batch,name):
        if not batch:raise ValueError('empty batch')
        for x in batch:
            k=space.key(x)
            if k in seen:raise RuntimeError('duplicate point')
            seen.add(k)
        points.extend(batch);sources.extend([name]*len(batch))
        a=score(p,batch,h,best,integrate)
        table.append(a)
        return a
    incumbent=next((t['design'] for t in h if t['feasible'] and t['objective']==best),None)
    global_points=[]
    for k in range(6):
        branch=('nmc','lfp')[k%2]
        for count in c.LEVELS[branch]:
            x=c.decode(branch,rng.random(8))
            x['parallel']=count
            global_points.append(transfer(x,k))
    add(global_points,'coverage')
    def top():
        order=ranking(np.vstack(table))
        local={}
        for j in order:local.setdefault(architecture(points[j]),points[j])
        return points[order[0]],local
    lead,local=top()
    center=incumbent if incumbent is not None else lead
    add([around(center,architecture(center),rng,.1)],'local')
    for radius,n in ((.21,48),(.055,47)):
        lead,local=top()
        centers=[]
        for k in range(6):
            centers.extend([(local[k],k),(center,k),(lead,k),(local[k],k)])
        for i in range(n-len(centers)):
            z=lead if i%2 else center
            centers.append((z,architecture(z)))
        probes=[around(x,k,rng,radius) for x,k in centers]
        values=add(probes,'probe')
        add([x for q,t in zip(probes,values) for x in levels(q,t[2],project)],
            'boundary' if project else 'neighbor')
    assert len(points)==406
    return points,np.vstack(table),sources

def old_pool(rows,seed):
    """Rebuild the V13-B pool before re-ranking; no extra candidate designs."""
    from aacbo import search
    from v13 import linked
    from unittest.mock import patch
    g,h,best=linked.prepare('Linked',rows)
    points=[];scores=[]
    orig=search.acquisition
    def observe(graph,posterior,pts,history,incumbent):
        v=orig(graph,posterior,pts,history,incumbent)
        if len(pts)<=64:points.extend(pts);scores.append(v)
        return v
    with patch.object(search,'acquisition',observe):
        x,d=search.select(g,h,best,Config(seed=seed,initial=12,budget=48,draws=128,candidates=512,refine=2))
    assert len(points)==d['candidates']==406
    return g.last,h,best,points,x,d

def propose(arm,rows,seed):
    if arm not in ARMS or not 12<=len(rows)<48:raise ValueError((arm,len(rows)))
    if sum(r['status']=='complete' for r in rows)<4:
        from v13.model import propose as original
        return original('Random',rows,seed)
    if arm in ('V13B','IntegralOnly'):
        p,h,best,pts,x0,d=old_pool(rows,seed)
        t=score(p,pts,h,best,arm=='IntegralOnly')
        if arm=='V13B':
            assert pts[ranking(t)[0]]==x0
        source=['legacy']*len(pts)
    else:
        mode=arm if arm in ('All','State','Tied','Pair') else 'Adaptive'
        s=int(np.random.default_rng([seed,len(rows),1400]).integers(2**31))
        g,h,best,p=fit(rows,s,mode)
        pts,t,source=pool(p,h,best,seed,arm!='Neighbor',arm!='PoolOnly')
    i=int(ranking(t)[0]);x=pts[i]
    if x in [r['design'] for r in rows]:raise ValueError('duplicate evaluation')
    c.job(x,'validation')
    detail=details(p,t,i,best)
    detail.update(arm=arm,source=source[i],architecture=architecture(x),positive_MC=int((t[:,3]>0).sum()),
                  target_count=float(t[i,2]/(.35*unit(x['branch']))))
    return x,detail
