"""Continuous-load search for a finite set of weighted posterior scenarios."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import tempfile
import subprocess
import numpy as np


@lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)/'arcs.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',
                       str(Path(__file__).with_suffix('.cpp')),'-o',str(dest)],check=True)
        lib = ct.CDLL(str(dest))
    fp = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    ip = np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    lib.sweep.argtypes = [ct.c_int,ct.c_int,fp,fp,ip,ip,ct.c_int,fp]
    lib.sweep.restype = None
    return lib


def sweep(coef, w, depth, price, count=False):
    s,n,t,h = coef.shape
    if (t,h) != (2,3) or w.shape!=(s,) or depth.shape!=(n,) or price.shape!=(n,):
        raise ValueError('Shape mismatch')
    if np.any(price > np.arange(n)) or np.min(price)<0 or np.min(depth)<1:
        raise ValueError('Invalid price order or depth')
    c = np.ascontiguousarray
    out = np.zeros(3)
    library().sweep(s,n,c(coef,float),c(w,float),c(depth,np.int32),c(price,np.int32),int(count),out)
    return out


def at(coef, w, depth, price, theta, count=False):
    vec = np.array([1.,np.cos(2*theta),np.sin(2*theta)])
    reject, decrease = np.moveaxis(coef@vec > 0,-1,0)
    remain = np.where(reject,0,depth-decrease)
    cuts = np.min(np.where((~reject)&decrease&(depth==1),price,len(price)),axis=-1)
    keep = np.arange(len(price))<cuts[...,None]
    return np.sum(np.where(keep,(remain>0) if count else remain,0),axis=-1)@w
