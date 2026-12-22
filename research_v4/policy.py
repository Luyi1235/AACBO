"""Finite-candidate one-step BO. Inputs are observed rows and candidate designs only."""
import numpy as np
from aacbo import Known
from aacbo.search import usability
from .bridge import graph,bridges
from .score import gains,projection,realized,Ledger

REFERENCE=('S1','R1','I1','Network','P1')
TRANSFER=('Local','Work','Half','Gain','Energy','EI','FullGate','Direct')
MODES=REFERENCE+TRANSFER


def forward(post,points,link,best,alternative):
    """Common parent samples. Recompute native reserve discrepancy for each J draw."""
    b=points[0]['branch']
    assert all(p['branch']==b for p in points)
    if link is None:
        z=post.sample(points)
        ok=np.logical_and.reduce([z[k]<=0 for k in post.graph.constraints])
        return [(gains(z['terminal'],ok,best),z['terminal'].mean(axis=1))]
    x={k:np.array([p[k] for p in points])[:,None] for k in points[0] if k!='branch'}
    for node in post.graph.paths[b]:
        if node.name in ('usage','soc_delta','reserve'):
            continue
        pa=[x[k] for k in node.parents]
        if isinstance(node,Known):
            x[node.name]=np.asarray(node.fn(*pa))
            continue
        feat=np.stack(np.broadcast_arrays(*pa),axis=-1)
        if node.name=='terminal':
            xx=feat.reshape(-1,feat.shape[-1])
            first,second=link.predict(xx)
            if alternative=='Direct':
                p=post.models['terminal'].components[0]
                m,sd,_=p.project(xx,b)
                second=m,sd*np.sqrt(link.j.scale2)/p.spread
            if alternative=='FullGate':
                second=post.models['terminal'].components[0].project(xx,b)[:2]
            models=[(m.reshape(feat.shape[:2])+s.reshape(feat.shape[:2])*post.z['terminal'])
                    for m,s in (first,second)]
        else:
            x[node.name]=post._sample_node(node.name,feat,b)
    out=[]
    for j in models:
        x['terminal']=j
        for node in post.graph.paths[b]:
            if node.name not in ('usage','soc_delta','reserve'):
                continue
            pa=[x[k] for k in node.parents]
            if isinstance(node,Known):
                x[node.name]=node.fn(*pa)
            else:
                x[node.name]=post._sample_node(node.name,np.stack(np.broadcast_arrays(*pa),axis=-1),b)
        ok=np.logical_and.reduce(np.broadcast_arrays(*[x[k]<=0 for k in post.graph.constraints]))
        out.append((gains(j,ok,best),j.mean(axis=1)))
    return out


def forecast(rows,points,mission,kind,seed,draws=128):
    if kind not in MODES:
        raise ValueError(kind)
    if not points:
        raise ValueError('No points')
    post,best=graph(rows,mission,kind,draws,seed)
    links={} if kind in REFERENCE else bridges(post,rows)
    if kind not in REFERENCE and any(x['branch'] not in links for x in points):
        raise ValueError('Initialize every active target branch before using the bridge')
    pred=np.empty((2,len(points),draws))
    mu=np.empty((2,len(points)))
    for b in post.graph.space.branches:
        ids=[i for i,x in enumerate(points) if x['branch']==b]
        for k in range(0,len(ids),64):
            idx=ids[k:k+64]
            out=forward(post,[points[i] for i in idx],links.get(b),best,kind)
            for i in (0,1):
                pred[i,idx],mu[i,idx]=out[min(i,len(out)-1)]
    p,d=usability(post.graph.space,points,rows)
    if not np.isfinite(pred).all() or not np.isfinite(mu).all():
        raise ArithmeticError('Nonfinite prediction')
    return dict(best=best,draws=pred,mean=mu,p=p,distance=d,
                beta={b:o.beta for b,o in links.items()})


def update(model,book,pred,i,r):
    if r['status']!='complete':
        return None
    y=realized(r,pred['best'])
    a,b=pred['draws'][:,i,:]
    d,n,base=projection(a,b,y)
    w=book.weight
    if model=='Energy':
        u,v=pred['mean'][:,i]
        book.observe((v-u)**2,(v-u)*(r['objective']-u))
    elif model=='EI':
        u,v=a.mean(),b.mean()
        book.observe((v-u)**2,(v-u)*(y-u))
    else:
        book.observe(d,n)
    return dict(d=d,n=n,base=base,loss=base+w*w*d-2*w*n,full=base+d-2*n)


def initialize(rows,mission,seed,alternative='Work'):
    """Leave each initial design out of every graph node, incumbent and scale."""
    models=('FullGate',) if alternative=='FullGate' else ('Gain','EI','Energy')
    books={m:{b:Ledger() for b in ('lfp','nmc')} for m in models}
    for i,r in enumerate(rows):
        if r['status']!='complete':
            continue
        prefix=rows[:i]+rows[i+1:]
        x=r['design']
        if not any(t['status']=='complete' and t['design']['branch']==x['branch'] for t in prefix):
            continue
        pred=forecast(prefix,[x],mission,alternative,seed+1000+i)
        for m in models:
            update(m,books[m][x['branch']],pred,0,r)
    return books


def choice(kind,books,pred,points):
    b=[x['branch'] for x in points]
    if kind in ('Gain','Energy','EI','FullGate'):
        w=np.array([books[k].weight for k in b])
    else:
        w=np.full(len(b),dict(Local=0.,Half=.5).get(kind,1.))
    a,c=pred['draws'].mean(axis=2)*pred['p']
    def pick(scores):
        return int(np.lexsort((pred['distance'],scores))[-1])
    blended=(1.-w)*a+w*c
    return dict(chosen=pick(blended),private=pick(a),transfer=pick(c),
                w=w,scores=blended,base=a,shared=c)
