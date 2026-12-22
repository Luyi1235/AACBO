"""Mechanism-only PRESS and an exact baseline-relative affine choice test."""
from typing import NamedTuple
import numpy as np
from scipy.linalg import solve_triangular
from .bridge import project


class Band(NamedTuple):
    lo: float
    mid: float
    hi: float


def press(L,y):
    """LOO errors of a zero-prior GP with fixed kernel shape, including its nugget."""
    q=solve_triangular(L,np.eye(len(y)),lower=True)
    return project(L,y).alpha/(q*q).sum(axis=0)


def band(local,shared):
    """All mixtures with squared LOO error no larger than either pure endpoint."""
    d=np.asarray(local)-np.asarray(shared)
    v=float(d@d)
    if v==0.:
        return Band(0.,0.,1.)
    h=float(np.clip(d@local/v,0.,1.))
    return Band(max(0.,2*h-1.),h,min(1.,2*h))


def intervals(links,*,direct=False):
    if not links:
        raise ValueError('Missing mechanism')
    src=next(iter(links.values()))
    y=src.y if direct else src.W
    pooled=press(src.pooled.L,y)
    bands={}
    for key,link in links.items():
        sel=src.pooled.labels==key
        bands[key]=(band(press(link.target.L,y[sel]),pooled[sel]) if sel.sum()>=2
                    else Band(0.,0.,1.))
    return bands


def choose(a,c,groups,bands,dist,mode='Margin'):
    """An uncertain weight belongs to a branch, never independently to each action."""
    a,c=np.asarray(a,float),np.asarray(c,float)
    if not (len(a)==len(c)==len(groups)==len(dist)>0 and np.isfinite(a+c).all()):
        raise ValueError('Invalid scores')
    groups=np.asarray(groups)
    lo,mid,hi=np.array([bands[k] for k in groups]).T
    if not np.all((0<=lo)&(lo<=mid)&(mid<=hi)&(hi<=1)):
        raise ValueError('Invalid band')
    def pick(scores):
        return int(np.lexsort((dist,scores))[-1])
    i,j=pick(a),pick(c)
    delta=c-a
    def low(d):
        return np.minimum(lo*d,hi*d)
    common=low(delta-delta[i])
    separate=low(delta)-max(lo[i]*delta[i],hi[i]*delta[i])
    floor=(a-a[i])+np.where(groups==groups[i],common,separate)
    if mode in ('Press','PressJ'):
        selected=pick(a+mid*delta)
    elif mode=='Binary':
        selected=pick(np.where(mid>.5,c,a))
    elif mode in ('Margin','MarginJ'):
        k=pick(floor)
        selected=k if floor[k]>0. else i
    else:
        raise ValueError(mode)
    return dict(chosen=selected,private=i,transfer=j,w=mid,scores=a+mid*delta,
                base=a,shared=c,floor=floor,lo=lo,hi=hi)
