"""Two nominees. Test only directions of borrowed work that affect their contrast."""
import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from .bridge import graph, bridges, Bridge
from .margin import press, band, Band, choose, intervals
from . import truss, policy

MODES=('Work','Local','Binary','Press','Margin','Pair','Point','Contrast','ContrastMid')


def relevance(L,target,direction):
    """Squared cosines in the donor conditional covariance metric.

    The i-th row of -Q_TD/Q_ii differentiates the pooled LOO prediction
    w.r.t. the donor readouts. Q is the joint precision. Positive row
    rescalings cancel, so omit Q_ii. C = inv(Q_DD).
    """
    n=len(L)
    Q=cho_solve((L,True),np.eye(n))
    if not np.any(~target):
        return np.zeros(target.sum())
    R=cholesky(Q[~target][:,~target],lower=True)
    G=-Q[target][:,~target]
    Z=solve_triangular(R,np.vstack([G,direction]).T,lower=True)
    H,z=Z[:,:-1],Z[:,-1]
    v=(H*H).sum(axis=0)*(z@z)
    return np.clip(np.divide((z@H)**2,v,out=np.zeros_like(v),where=v>0),0.,1.)


def directional(link,h):
    p=link.pooled
    mask=p.labels==link.branch
    if mask.sum()<2:
        return Band(0.,0.,1.)
    w=np.sqrt(relevance(p.L,mask,h))
    local=press(link.target.L,link.W[mask])
    pooled=press(p.L,link.W)[mask]
    return band(local*w,pooled*w)


def freeze(rows,pts,mission,seed):
    """No labels of any candidate. Never use the oracle for the nominees."""
    if mission=='truss':
        f,_=truss.forecast(rows,pts,seed)
        x=np.array([r['design']['z'] for r in rows])
        j,w=(np.array([r[k] for r in rows]) for k in ('objective','work'))
        b=np.array([r['design']['branch'] for r in rows])
        p=truss.gp(x,b,j)
        links={k:Bridge(p,truss.gp(x[b==k],b[b==k],j[b==k]),k,w,j) for k in set(b)}
        def features(x):
            return np.asarray([x['z']])
    else:
        f=policy.forecast(rows,pts,mission,'Work',seed)
        post,_=graph(rows,mission,'S1',128,seed)
        links=bridges(post,rows)
        def features(x):
            y=post.sample([x])
            return np.column_stack([y[k][0] for k in post.graph.specs['terminal'].parents])
    a,c=f['draws'].mean(axis=2)*f['p']
    b=[x['branch'] for x in pts]
    dist=f['distance']
    bands=intervals(links)
    z=choose(a,c,b,bands,dist,'Margin')
    i,j=z['private'],z['transfer']
    def fingerprint(idx):
        link=links[b[idx]]
        p=link.pooled
        k=p.kernel(p.x,features(pts[idx]),True).mean(axis=1)
        return link.beta*cho_solve((p.L,True),k)[p.labels!=b[idx]]
    point,contrast=dict(bands),dict(bands)
    if i!=j:
        u,v=fingerprint(i),fingerprint(j)
        if b[i]==b[j]:
            point[b[j]]=directional(links[b[j]],v)
            contrast[b[j]]=directional(links[b[j]],v-u)
        else:
            for t,g in ((b[i],u),(b[j],v)):
                contrast[t]=point[t]=directional(links[t],g)
    out={}
    for name in MODES:
        B={'Contrast':contrast,'ContrastMid':contrast,'Point':point}.get(name,bands)
        mode=dict(ContrastMid='Press',Binary='Binary',Press='Press').get(name,'Margin')
        ans=choose(a,c,b,B,dist,mode)
        idx=ans['chosen']
        if name=='Local':
            idx=i
        if name=='Work':
            idx=j
        if name in ('Pair','Point','Contrast','ContrastMid'):
            accept=(ans['scores'][j]>ans['scores'][i] if name=='ContrastMid' else ans['floor'][j]>0.)
            idx=j if accept else i
        out[name]=dict(index=int(idx),lower=float(ans['floor'][j]),
                       w0=B[b[i]].mid,w1=B[b[j]].mid)
    return out,dict(i=i,j=j,base_gap=float(a[i]-a[j]),shared_gap=float(c[j]-c[i]))
