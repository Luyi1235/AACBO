"""Exploratory replay. Directional derivatives of W are noisy joint observations."""
import sys,json,zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .model import build,fit
from .field import families
from .trace import components,identify
from .operator import Experiment,condition,outer,inner
from .value import gain
from research_v2.flight import C10
from research_v2.pools import C_SEEDS
from research_v2.report import export
from research_v4.data import record
from research_v4.bridge import graph


def reading(d):
    # Coefficient on the relative squared mass at the observed design.
    w=components(d)[0]
    s=identify(d)[0]
    factor=0.
    for leg in d['job']['legs']:
        z=d['result']['segments'][leg['tag']]
        qs=np.asarray(z['drag_N'])/z['cd']
        factor+=leg['tas_mps']*(np.array(z['weights_s'])@(qs*np.square(z['cl'])))/3.6e6
    return np.array([d['row']['objective'],w,s*factor])


def law(history,points,step=.001):
    rows=[record(d) for d in history]
    post,best=graph(rows,(102,750),'S1',128,77)
    base=build(rows,points,(102,750))
    kernel,=post.models['terminal'].components
    Xt=kernel.x
    n,a=len(points),len(Xt)
    X=np.empty((n,Xt.shape[1]))
    for b in post.graph.space.branches:
        ids=[i for i,x in enumerate(points) if x['branch']==b]
        if not ids:
            continue
        z=post.sample([points[i] for i in ids])
        X[ids]=np.column_stack([z[k].mean(axis=1) for k in kernel.spec.parents])
    Z=np.vstack([Xt,X])
    u=kernel.spec.parents.index('induced')
    perturb=np.zeros_like(Z)
    perturb[:,u]=step*(1.+Z[:,u])
    P=np.vstack([Z,Z+perturb,Z-perturb])
    # Linear operator on the same latent W, no finite-difference simulator calls.
    K=kernel.kernel(P,P,True)
    d=n+a
    W=K[:d,:d]
    C=(K[:d,d:2*d]-K[:d,2*d:])/(2*step)
    U=(K[d:2*d,d:2*d]+K[2*d:,2*d:]-K[d:2*d,2*d:]-K[2*d:,d:2*d])/(4*step**2)
    joint=np.block([[W,C],[C.T,U]])
    measured=np.array([reading(o) for o in history])
    noise=kernel.spec.nugget*kernel.spec.sd**2
    init,_=fit(joint,measured[:,1],noise)
    # A training-only plug-in noise scale for the approximate load derivative.
    var=float(np.mean((measured[:,2]-init.mean[n:n+a])**2))
    ids=np.r_[:n,n+a:2*n+a]
    idx=np.arange(n,n+a)
    T=init.cov[np.ix_(idx,idx)]+np.eye(a)*var
    H=init.cov[np.ix_(ids,idx)]
    B=H@np.linalg.solve(T,np.eye(a))
    m=init.mean[ids]+B@(measured[:,2]-init.mean[idx])
    V=init.cov[np.ix_(ids,ids)]-B@H.T
    V=(V+V.T)/2
    M=np.r_[m[:n]+base.loss.mean,m]
    top=np.c_[V[:n,:n]+base.loss.cov,V[:n,:]]
    cov=np.vstack([top,np.c_[V[:,:n],V]])
    cov[2*n:,2*n:]+=var*np.eye(n)
    cap=base.cap.copy()
    for g in base.gate:
        cap[g.mean>0]=-1.
    return Experiment(M,cov,cap,best),var


def nested(e,i,k=18,l=7):
    """Same F, then F+W, then F+W+S. Each innovation priced against the previous action."""
    n=e.n
    Y=np.delete(np.arange(n),i)
    sel=e.indices(i,2)
    A=np.linalg.solve(np.linalg.cholesky(e.cov[np.ix_(sel,sel)]),e.cov[sel,:n]).T
    z,w=outer(e.mean[i],A[i,0],e.best,e.cap[i],k)
    t,p=inner(1,l)
    t=t.ravel()
    j=e.mean[i]+A[i,0]*z
    gain1=(j<=e.cap[i])*np.clip(e.best-j,0.,e.best)
    b=e.best-gain1
    v=e.cov.diagonal()[Y]
    m=e.mean[Y]+z[:,None]*A[Y,0]
    v=v-A[Y,0]**2
    q0=gain(m,np.sqrt(np.maximum(0,v)),e.cap[Y],b[:,None])
    m=m[:,None,:]+t[None,:,None]*A[Y,1]
    v=v-A[Y,1]**2
    q1=gain(m,np.sqrt(np.maximum(0,v)),e.cap[Y],b[:,None,None])
    m=m[:,:,None,:]+t[None,None,:,None]*A[Y,2]
    v=v-A[Y,2]**2
    q2=gain(m,np.sqrt(np.maximum(0,v)),e.cap[Y],b[:,None,None,None])
    base=w@(gain1+q0.max(axis=1))
    u0=np.take_along_axis(q1,q0.argmax(axis=1)[:,None,None],axis=-1)[...,0]
    inc1=w@(q1.max(axis=-1)-u0)@p
    u1=np.take_along_axis(q2,q1.argmax(axis=2)[:,:,None,None],axis=-1)[...,0]
    inc2=w@((q2.max(axis=-1)-u1)@p)@p
    return dict(J=base,JW=base+inc1,JWS=base+inc1+inc2,readW=inc1,readS=inc2,
                drift1=w@(u0@p-q0.max(axis=1)),drift2=w@(u1@p-q1.max(axis=2))@p)


def choose_second(e,i,obs,feasible):
    mu,V=condition(e,i,obs)
    v=gain(mu,np.sqrt(np.maximum(V.diagonal(),0.)),e.cap,
           min(obs[0],e.best) if feasible else e.best)
    v[i]=-np.inf
    return int(np.argmax(v))


def task(job):
    s,pool,k,l=job
    with zipfile.ZipFile(C10/'AACBO_C10_raw.zip') as z:
        hist=[json.loads(z.read(f'seed_{s}/init_{i:02d}.json')) for i in range(1,13)]
    pool=[r for r in pool if r[1]['row']['design'] not in [o['row']['design'] for o in hist]]
    pts=[r[1]['row']['design'] for r in pool]
    e,noise=law(hist,pts)
    m,v=law(hist,pts,step=.0005)
    for a,b in zip((e.mean,e.cov),(m.mean,m.cov)):
        np.testing.assert_allclose(a,b,atol=.002,rtol=.0005)
    # No candidate truth in either the fit or the selection.
    scores=[nested(e,i,k,l) for i in range(e.n)]
    actions={key:int(np.argmax([q[key] for q in scores])) for key in ('J','JW','JWS')}
    greedy=gain(e.mean[:e.n],np.sqrt(e.cov.diagonal()[:e.n]),e.cap,e.best)
    actions.update(Greedy=int(greedy.argmax()),UseJ=actions['J'],UseJW=actions['JW'])
    result=[]
    for name,i in actions.items():
        src,d=pool[i]
        obs=reading(d)
        j=choose_second(e,i,obs[:{'UseJ':1,'UseJW':2}.get(name,3)],d['row']['feasible'])
        src2,t=pool[j]
        best=min([e.best]+[u['row']['objective'] for u in (d,t) if u['row']['feasible']])
        result.append(dict(seed=s,n=e.n,model=name,first=src,second=src2,initial=e.best,
                          last=best,improvement=e.best-best,sigma=np.sqrt(noise),**scores[i]))
    return result,[dict(seed=s,i=i,name=pool[i][0],**q) for i,q in enumerate(scores)]


if __name__=='__main__':
    pool=[(p+'/'+s,d) for _,_,seq in families() for p,s,d in seq]
    rows=[]
    actions=[]
    k,l=(map(int,sys.argv[3:5]) if len(sys.argv)>3 else (18,7))
    tag="" if k==18 and l==7 else f"_{k}_{l}"
    with ProcessPoolExecutor(int(sys.argv[2])) as proc:
        for a,b in proc.map(task,[(s,pool,k,l) for s in C_SEEDS]):
            rows+=a
            actions+=b
    export(Path(sys.argv[1]),'flight'+tag,rows)
    export(Path(sys.argv[1]),'flight_actions'+tag,actions)
