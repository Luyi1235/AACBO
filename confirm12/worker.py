"""Single-thread physics worker and recorded-label checks."""
import os,sys
for k in ['OMP','MKL','OPENBLAS','BLIS','NUMEXPR','VECLIB_MAXIMUM','NUMBA','VTK_SMP_MAX']:
    os.environ[k+'_NUM_THREADS' if k!='VTK_SMP_MAX' else 'VTK_SMP_MAX_THREADS']='1'
os.environ.update(MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',OMP_DYNAMIC='FALSE')
from pathlib import Path
from contextlib import redirect_stdout,redirect_stderr
import math,traceback
from research_v2.flight import read,save,evaluate,solver,digest,c
from .design import anchors

def startup(base):
    global guard
    solver(base)
    from threadpoolctl import threadpool_limits
    guard=threadpool_limits(limits=1)
def check(path,x,tag,ref=None):
    d=read(path)
    if d['job']!=c.job(x,path.stem) or d['detail']!={'run':tag} or d['row']['design']!=x:
        raise ValueError('incompatible output '+str(path))
    r=d['result']; y=d['row']
    if y['status']=='complete':
        assert y==c.record(x,r) and not r['flags']
        assert r['throttle_min']>=0 and len(r['segments'])==4
        assert abs(sum(z['terminal_kWh'] for z in r['segments'].values())-y['objective'])<1e-8
        assert all(math.isfinite(r[k]) for k in ('terminal_kWh','kg','min_soc','throttle_max'))
        assert y['feasible']==(r['kg']<=5670 and r['min_soc']>=.65 and r['throttle_max']<=1)
    else:
        assert y['status']=='failed' and not y['feasible'] and r['flags']
    if ref is not None:
        assert y['status']=='complete' and ref['feasible']==y['feasible']
        for name,tol in (('terminal_kWh',1e-4),('kg',1e-4),('min_soc',1e-6)):
            if abs(ref[name]-r[name])>tol:raise RuntimeError(f'anchor mismatch {path} {name}')
    return d
def run_one(item):
    path,x,tag,ref=item
    path.parent.mkdir(parents=True,exist_ok=True)
    out=path.with_suffix('.sha256')
    if out.exists():
        if not path.exists() or digest(path.read_bytes())!=out.read_text().strip():
            raise RuntimeError('checkpoint hash conflict '+str(path))
    else:
        with path.with_suffix('.log').open('a',encoding='utf-8') as f,redirect_stdout(f),redirect_stderr(f):
            evaluate(path,x,{'run':tag})
    d=check(path,x,tag,ref)
    if not out.exists():
        part=out.with_suffix('.tmp')
        part.write_text(digest(path.read_bytes())+'\n')
        part.replace(out)
    return d['row']['status'],d['seconds']
def anchor_jobs(root):
    return [(root/'anchors'/f'a{k}.json',r['design'],'anchor',r) for k,r in enumerate(anchors().values())]
