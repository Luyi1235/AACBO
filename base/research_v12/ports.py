"""Small standalone architecture-sharing prototype on C10 thermal/energy conventions."""
from itertools import product
import numpy as np
from scipy.special import ndtr,softmax,logsumexp
from scipy.spatial.distance import cdist
from scipy.linalg import solve_triangular

INPUT='branch parallel area ar taper eta twist speed climb'.split()
PORTS=('airframe','energy','depletion','voltage')
PARTS=('all','wing','cell','pair')
ARMS=('Port','Tied','Graph','Fixed','All','Wing','Cell','Pair','State')
def rbf(*cols):
    x=np.column_stack(cols)
    return np.exp(-.5*cdist(x,x,'sqeuclidean'))

def energy(a,ar,taper,eta,twist,v,cw,mass):
    # Marginal of the existing V9 Gaussian flight integral at h=750 m.
    n=len(a)
    D=(v/64.5)**2*a/39
    z=mass/5100/D
    I=z*mass/5100*10/ar
    knee=eta*(1-taper)
    dv=v-64.5
    h=twist+3.5
    U=I*(21.+.15*h**2+.16*(ar-10)+.55*(taper-.75)-knee)
    H=np.c_[np.ones(n)*.35,h*.19,h*h*.055,(taper-.75)*2,knee*3,(ar-10)*.35,
            (a-39)*.06,(z-1)*1.5,(z-1)*h*1.5,h*knee]
    KU=(H@H.T+.24**2*rbf(taper/.22,knee/.10,twist/2,z/.3,ar,eta/.28)+np.eye(n)*.12**2)*np.outer(I,I)
    O=D*(37.56-.053*dv+3.18*z-.60*(a-39)+.094*(ar-10))
    KO=(.15**2*rbf(a/4,v/9,z/.23,cw/2)+.14**2+np.eye(n)*.08**2)*np.outer(D,D)
    R=2.10-.137*dv+.148*z+.057*(cw-3)
    KR=.15**2*rbf(v/7,z/.28,cw/2)+np.eye(n)*.07**2
    dens=np.exp(-np.linspace(0,750,5)/10100)
    dist=750*(np.sqrt((v/cw)**2-1)+np.sqrt((v/1.5)**2-1))/102000
    w=dist[:,None]*np.array([1,4,2,4,1])/12
    w[:,-1]+=1-dist
    s=z[:,None]/dens
    op=w*D[:,None]*dens
    F=(op*(4.8+58*(s-.96)**2)).sum(1)
    K=rbf(s.ravel()/.105)*1.6**2+rbf(s.ravel()/.30)*2.5**2
    L=s.ravel()-1
    K+=np.outer(16*L,16*L)+np.outer(40*L**2,40*L**2)
    KF=np.einsum('ip,ipjq,jq->ij',op,K.reshape(n,5,n,5),op,optimize=True)
    KF+=.25**2*rbf(a/3,ar,knee/.13,twist/3,cw/2,z/.2)+np.eye(n)*.12**2
    return 1.07*(U+F+O)+R,1.07**2*(KU+KF+KO)+KR

def priors(x):
    if set(x.columns)!=set(INPUT):raise ValueError('supply designs only')
    a,ar,t,e,w,v,c,p=(x[k].to_numpy(float) for k in 'area ar taper eta twist speed climb parallel'.split())
    l=(x.branch=='lfp').to_numpy()
    if not (x.branch.isin(['lfp','nmc']).all() and np.all(e[t==1]==0)):raise ValueError('invalid design')
    family=np.where(t==1,0,np.where(e==0,1,2))
    pair=2*family+l.astype(int)
    labels=np.stack([np.zeros(len(a)),family,l,pair])
    masks=(labels[:,:,None]==labels[:,None,:]).astype(float)
    pack=120*1.42*np.where(l,.030,.048)*p
    V=np.where(l,432.,504.)
    C=120*3.6*np.where(l,2.6,3.8)*p/1000
    M=4079+15*(a-39)+117*(ar-10)+510*(t-.75)+82*e*(1-t)
    kg=M+pack
    J,KJ=energy(a,ar,t,e,w,v,c,kg)
    eye=np.eye(len(x))
    KM=35**2*(.4+.6*rbf(a/4,ar,t/.30,e*(1-t)/.13))+eye*2**2
    # Charge accounting depends on the simulated chemistry; Q is not an extra observation.
    Q=l*1.4*200/p*(J/75)**2
    KQ=.35**2*(.5+.5*rbf(v/10,c/2,C/65,J/15))+eye*.035**2
    U=320.+3.5*(v-64.5)+6*(c-3)
    KU=18**2*(.4+.6*rbf(v/10,c/2,kg/450,a/4,ar))+eye*2**2
    return (np.array([M,J,Q,U]),np.array([KM,KJ,KQ,KU])[:,None]*masks,pack,C,V,pair)

def fit(mu,K,y,train,test):
    """Fit each admissible GP once. Shapes are port by partition by candidate."""
    nl,nm=K.shape[:2]
    ll=np.zeros((nl,nm))
    pred=np.broadcast_to(mu[:,None,test],(nl,nm,len(test))).copy()
    var=K.diagonal(axis1=2,axis2=3)[:,:,test].copy()
    if len(train):
        for i,j in product(range(nl),range(nm)):
            A=K[i,j][train]
            L=np.linalg.cholesky(A[:,train])
            z=solve_triangular(L,np.column_stack((y[i]-mu[i,train],A[:,test])),lower=True)
            r,B=z[:,0],z[:,1:]
            pred[i,j]+=r@B
            var[i,j]-=(B*B).sum(0)
            ll[i,j]=-.5*(r@r)-np.log(L.diagonal()).sum()
    if np.min(var)<=0: raise ArithmeticError('nonpositive predictive variance')
    return ll,pred,np.sqrt(var)

def routing(ll,method):
    if method=='Tied':return np.tile(softmax(ll.sum(0)),(4,1))
    if method=='Port':return softmax(ll,axis=1)
    if method=='Graph':
        # Architecture restrictions refer to direct residual effects given the proxy state.
        allowed=np.array([[1,1,0,0],[1,1,1,1],[1,0,1,0],[1,1,0,0]],bool)
        return softmax(np.where(allowed,ll,-np.inf),axis=1)
    if method=='State':return np.eye(4)[[0,0,2,0]]
    if method=='Fixed':return np.eye(4)[[1,0,2,0]]
    return np.eye(4)[[PARTS.index(method.lower())]*4]

def log_bf(ll):
    """Log p(paid data | independent partitions) / p(paid data | one partition)."""
    return float(np.sum(logsumexp(ll,axis=1))-logsumexp(ll.sum(0))-3*np.log(4))

def joint(pred,sd,pack,C,V,best,nodes):
    from scipy.special import roots_hermitenorm
    m,j,q,u=pred
    sm,sj,sq,su=sd
    other=(ndtr((5670-pack-m)/sm),ndtr((V-u)/su)-ndtr(-u/su))
    # Integrate over depletion Q. The same J enters the reward and the SOC test.
    z,w=roots_hermitenorm(nodes)
    w=w/np.sqrt(2*np.pi)
    cap=.35*C[:,None]-q[:,:,None]-sq[:,:,None]*z
    j=j[:,None,:,None]; sj=sj[:,None,:,None]
    T=(cap[None]-j)/sj
    feasible=ndtr(T)@w
    if best is None:return other,feasible,feasible
    t=np.minimum(T,(best-j)/sj)
    h=(best-j)*ndtr(t)+sj*np.exp(-.5*t**2)/np.sqrt(2*np.pi)
    return other,feasible,np.maximum(h@w,0.)

def predict(base,observed,test,nodes=32):
    # observed contains paid outcomes only. A failed evaluation is charged and then excluded.
    mu,K,pack,C,V,_=base
    valid=observed.loc[observed.status.eq('complete')]
    train=valid.index.to_numpy(dtype=int)
    if set(train)&set(test):raise ValueError('already seen candidate')
    feasible=valid[valid.feasible==1].J
    best=feasible.min() if len(feasible) else None
    y=np.stack([valid.kg.to_numpy()-pack[train],valid.J,C[train]*(1-valid.soc)-valid.J,V[train]*valid.throttle])
    ll,p,s=fit(mu,K,y,train,test)
    other,f,g=joint(p,s,pack[test],C[test],V[test],best,nodes)
    return ll,p,other,f,g

def forecast(state,method):
    ll,p,other,f,g=state
    w=routing(ll,method)
    if method=='Tied':
        pm,pu=other
        k=np.arange(4)
        pf,score=[np.sum(pm*pu*v[k,k]*w[0,:,None],axis=0) for v in (f,g)]
    else:
        pm,pu=other
        base=(w[0]@pm)*(w[3]@pu)
        pf,score=[base*np.einsum('ijk,i,j->k',v,w[1],w[2]) for v in (f,g)]
    return np.einsum('ij,ijk->ik',w,p),pf,score,w
