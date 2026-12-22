"""Within-flight matched contrasts. Never use the target flight record to predict."""
import numpy as np
from .transport import components,project


def identify(d,eps=0.,seed=1):
    seg=d['result']['segments']
    legs=d['job']['legs']
    if len(legs)!=4 or len({v['tas_mps'] for v in legs})!=1:
        raise ValueError('One four-leg constant speed task required')
    up,down=[seg[legs[i]['tag']] for i in (0,3)]
    np.testing.assert_allclose(up['height'],down['height'][::-1],atol=1.e-7)
    rng=np.random.default_rng(seed)
    def samples(s,k):
        a=np.asarray(s[k])
        return a+eps*rng.normal(size=len(a))
    dx=samples(up,'cl')**2-samples(down,'cl')[::-1]**2
    dy=samples(up,'cd')-samples(down,'cd')[::-1]
    if dx@dx<=0:
        raise ValueError('State contrast unidentified')
    return dx@dy/(dx@dx),dx,dy


def transfer(d,x,eps=0.,seed=1):
    base=project(d,x)
    slope,dx,dy=identify(d,eps,seed)
    r=base['m']/d['result']['kg']
    q2=r*r-1.
    field=0.
    local=0.
    push=0.
    for l in d['job']['legs']:
        z=d['result']['segments'][l['tag']]
        v=l['tas_mps']
        area_pressure=np.asarray(z['drag_N'])/z['cd']
        load=area_pressure*np.square(z['cl'])
        integ=np.asarray(z['weights_s'])/3.6e6
        field+=v*(integ@load)
        # Local variant is a diagnostic, not the default. Avoid division at zero contrast.
        group=np.interp(z['height'],d['result']['segments'][d['job']['legs'][0]['tag']]['height'],
                        np.divide(dy,dx,out=np.full_like(dy,slope),where=dx!=0))
        local+=v*(integ@(load*group))
        thrust=np.array(z['thrust_N'])
        if np.any(thrust<=0.):
            raise ValueError('Positive thrust required')
        demand=v*load*q2*slope+(base['m']-d['result']['kg'])*9.81*l['vertical_mps']
        push+=integ@(np.array(z['power_W'])*demand/(thrust*v))
    delta=q2*field*slope
    return dict(base,slope=slope,contrast=np.linalg.norm(dx),fit=np.linalg.norm(dy-slope*dx),
                work=base['from_W']+delta,local=base['from_W']+q2*local,
                energy=base['from_J']+delta*base['from_J']/base['from_W'],
                power=base['from_J']+push)


def polar(d,design,eps=0.,seed=1):
    """Compare matched-pair quadratic and quartic fits with whole-trajectory regression."""
    base=transfer(d,design)
    r=base['m']/d['result']['kg']
    rng=np.random.default_rng(seed)
    blocks=[]
    for l in d['job']['legs']:
        s=d['result']['segments'][l['tag']]
        cl=np.array(s['cl'])
        cd=np.array(s['cd'])
        chi=(cl+eps*rng.normal(size=len(cl)))**2
        y=cd+eps*rng.normal(size=len(cd))
        # State used for transport is held fixed in the noise stress test.
        weight=l['tas_mps']*np.array(s['weights_s'])/3.6e6*np.array(s['drag_N'])/cd
        blocks.append((np.c_[chi,chi**2],y,weight@np.c_[cl**2,cl**4]))
    X=np.vstack([a for a,_,_ in blocks])
    y=np.concatenate([b for _,b,_ in blocks])
    pair=blocks[0][0]-blocks[-1][0][::-1]
    dy=blocks[0][1]-blocks[-1][1][::-1]
    features=sum(k for _,_,k in blocks)
    delta=features*np.array([r**2-1.,r**4-1.])
    res=dict(energy0=base['from_J'],work0=base['from_W'],M=base['m'],ind=base['quadratic'])
    for key,x,t in [('level',X-X.mean(0),y-y.mean()),('match',pair,dy)]:
        for k in (1,2):
            a=x[:,:k]
            coefs,_,rank,sv=np.linalg.lstsq(a,t,rcond=None)
            if rank!=k:
                raise ArithmeticError("Not identifiable")
            name=key+str(k)
            pred=delta[:k]@coefs
            res[name]=res['work0']+pred
            res[name+'_J']=res['energy0']*(1.+pred/res['work0'])
            res[name+'_amp']=np.linalg.norm(delta[:k]@np.linalg.pinv(a))
            res[name+'_cond']=sv[0]/sv[-1]
    return res
