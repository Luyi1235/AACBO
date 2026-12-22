"""Re-run logged primary actions deterministically and export only public data and readings."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .robust import make,physical
from .sizing import model
from .truss import truss


def write(folder):
    data = {}
    for group,policy in [('main','point'),('sizing','adverse')]:
        d = pd.read_csv(folder/(group+'.csv'),float_precision='round_trip')
        t = pd.read_csv(folder/(group+'_steps.csv'),float_precision='round_trip')
        t = t[t.policy==policy].set_index(['case','seed'])
        continuous = group=='sizing'
        for r in d[d.policy==policy].itertuples():
            prefix = group+'_'+r.case+'_'
            m,h,_ = (truss if r.case=='truss' else lambda s:(model if continuous else make)(r.case,s))(r.seed)
            for key,v in dict(P=m.P,H=m.joint.H,L=m.joint.lo,U=m.joint.hi,cap=m.cap,
                              price=m.weight if continuous else m.price).items():
                data[prefix+key] = v
            readings = []
            for u in t.loc[[(r.case,r.seed)]].itertuples():
                k = [u.k1,u.k2] if continuous else [1.,1.]
                a = m.loaded(u.x,k,u.theta) if continuous else m.loaded(u.x,u.theta)
                y = physical(h,a,0 if continuous else u.x)
                np.testing.assert_allclose(y@a.p,u.work,rtol=1.e-10)
                readings.append(np.r_[u.x,k,u.theta,y])
            code = prefix+str(r.seed)
            data[code] = np.array(readings)
            data[code+'_decision'] = (np.array([r.x,r.k1,r.k2,r.lower,r.upper,r.tol]) if continuous
                                      else np.array([r.choice]))
    np.savez_compressed(folder/'readings.npz',**data)


if __name__=='__main__':
    write(Path(sys.argv[1]))
