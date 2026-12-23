"""V13 fresh-design RCAIDE comparison. The online process never imports any replay data."""
import argparse, os, sys, platform, time, traceback, multiprocessing, zipfile, math
from contextlib import redirect_stdout, redirect_stderr
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
from confirm12.worker import anchor_jobs, run_one, startup
from confirm12.cores import physical, restrict
from confirm12.start import exclusive
from research_v2 import flight as f
from . import model,linked
from .online_stats import summarize

ROOT=Path(__file__).resolve().parents[1]
SEEDS=tuple(range(1351000,1363000,1000))
ARMS=('Linked','Equal','MixedBO','LinkedAll','LinkedTied','LinkedPair','Flat','V13','GA','Random')
STAGES={'pilot':(3,24),'full':(12,48)}
COST=lambda k,n:k*(12+len(ARMS)*(n-12))

def protocol():
    if not __debug__:raise RuntimeError('Use Python without -O')
    hashes={}
    for line in (ROOT/'V13.sha256').read_text().splitlines():
        h,p=line.split('  ',1)
        if f.digest((ROOT/p).read_bytes())!=h:raise ValueError('Source mismatch '+p)
        hashes[p]=h
    init=[x for seed in SEEDS for x in f.initial(seed)]
    if len({tuple(sorted(x.items())) for x in init})!=144:raise ValueError('Initial duplicates')
    for x in init:f.c.job(x,'init')
    return dict(sha256=hashes,python=platform.python_version(),system=platform.system(),
        versions={k:version(k) for k in ['numpy','scipy','pandas']},
        solver=f.read(f.C10/'analysis/protocol.json')['protocol']['rcaide'],
        seeds=list(SEEDS),arms=list(ARMS),primary='Linked',initial=12,budget=48,draws=128,
        candidates=512,refine=2,anchors=2,checkpoints=[12,24,36,48])

def signature(x):
    return f.digest(x.read_bytes())

def link(path,seed,arm,n,parent):
    sha=path.with_suffix('.sha256')
    if not path.exists() or not sha.exists() or signature(path)!=sha.read_text().strip():
        raise RuntimeError('Checksum mismatch '+str(path))
    d=f.read(path)
    t=d['detail']
    if [t[k] for k in ('seed','arm','n','parent')]!=[seed,arm,n,parent]:
        raise ValueError('Mixed trajectories '+str(path))
    row=d['row']
    x=row['design']
    if d['job']!=f.c.job(x,path.stem):raise ValueError('Invalid job '+str(path))
    if arm=='init' and x!=f.initial(seed)[n-1]:raise ValueError('Wrong initial design')
    r=d['result']
    if r['flags']==['arithmetic']:
        if row!=dict(design=x,status='failed',feasible=False,objective=None,constraints={}):
            raise ValueError('Arithmetic failure mislabeled')
    elif row!=f.c.record(x,r):raise ValueError('Reconstructed row differs '+str(path))
    if row['status']=='complete':
        if not all(math.isfinite(r[k]) for k in ('terminal_kWh','kg','min_soc','throttle_max','throttle_min')):
            raise ValueError('Nonfinite output')
        if len(r['segments'])!=4 or abs(sum(a['terminal_kWh'] for a in r['segments'].values())-row['objective'])>1e-8:
            raise ValueError('Mission energy sum differs')
    return d,sha.read_text().strip()

def suggest(seed,arm,n,rows):
    if arm=='init':return f.initial(seed)[n-1],dict(phase='initial')
    if arm in linked.MODES and sum(r['status']=='complete' for r in rows)>=4:
        return linked.propose(arm,rows,seed)
    if arm in linked.MODES:
        x,_=model.propose('Random',rows,seed)
        return x,dict(phase='recovery')
    return model.propose(arm,rows,seed)

def trajectory(root,seed,arm,end,verify_only=False):
    folder=root/'raw'/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    rows=[];trace=[];parent=signature(root/'manifest.json')
    for n in range(1,end+1):
        mode='init' if n<=12 else arm
        path=folder/f'{mode}_{n:02}.json'
        sha=path.with_suffix('.sha256')
        if not sha.exists():
            if verify_only or (n<=12 and arm!='init'):
                raise RuntimeError('Missing prerequisite '+str(path))
            tic=time.perf_counter()
            x,info=suggest(seed,mode,n,rows)
            dt=time.perf_counter()-tic
            if 'forecast' in info:info['forecast'].pop('amplitude',None)
            if path.exists():
                # Interrupted after the atomic result write, before checksum.
                dt=f.read(path)['detail']['selection_s']
            detail=dict(seed=seed,arm=mode,n=n,parent=parent,selection_s=dt,info=info)
            with path.with_suffix('.log').open('a',encoding='utf8') as log,redirect_stdout(log),redirect_stderr(log):
                f.evaluate(path,x,detail)
            tmp=sha.with_suffix('.part')
            tmp.write_text(signature(path)+'\n')
            tmp.replace(sha)
        d,parent=link(path,seed,mode,n,parent)
        if d['row']['design'] in [r['design'] for r in rows]:raise ValueError('Duplicate proposal')
        rows.append(d['row'])
        trace.append(d)
    return trace

def task(root,seed,arm,n):
    t=trajectory(root,seed,arm,n)
    return sum(d['row']['status']=='failed' for d in t)

def batch(pool,root,jobs):
    failures=set()
    pending={pool.submit(task,root,*x):x for x in jobs}
    for i,done in enumerate(as_completed(pending),1):
        key=pending[done]
        try:
            print(i,len(jobs),key,'charged failures',done.result(),flush=True)
        except Exception:
            failures.add(key[:2])
            with (root/'errors.log').open('a',encoding='utf8') as log:
                print(key,traceback.format_exc(),file=log)
            print('Isolated error',key,flush=True)
    return failures

def collect(root,seeds,n):
    traces={(s,a):trajectory(root,s,a,n,True) for s in seeds for a in ARMS}
    out=root/'analysis'/f's{len(seeds)}_N{n}'
    summarize(traces,out)
    f.save(out/'done.json',dict(budget=n,seeds=list(seeds),arms=list(ARMS),
                                 distinct_jobs=COST(len(seeds),n),anchors=2))

def archive(root,stage,seeds,end):
    dest=root/('return_'+stage+'.zip')
    temp=dest.with_suffix('.tmp')
    paths=[root/'manifest.json']
    for base in ['analysis','anchors']:
        paths.extend(p for p in (root/base).rglob('*') if p.is_file() and p.suffix in ('.json','.sha256','.csv'))
    for s in seeds:
        for n in range(1,end+1):
            for a in (('init',) if n<=12 else ARMS):
                base=root/'raw'/str(s)/f'{a}_{n:02}.json'
                paths.extend([base,base.with_suffix('.sha256')])
    if (root/'errors.log').is_file():paths.append(root/'errors.log')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,p.relative_to(root))
    with zipfile.ZipFile(temp) as z:
        if z.testzip() or len([k for k in z.namelist() if k.startswith('raw/') and k.endswith('.json')])!=COST(len(seeds),end):
            raise RuntimeError('Incomplete archive')
    temp.replace(dest)
    dest.with_suffix('.zip.sha256').write_text(signature(dest)+'  '+dest.name+'\n')
    print(dest,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['plan','check','run'])
    ap.add_argument('--solver',type=Path,default=Path('../aacbo-solver'))
    ap.add_argument('--out',type=Path,default=Path('../aacbo-v13-result'))
    ap.add_argument('--stage',choices=STAGES,default='pilot')
    ap.add_argument('--workers',type=int,choices=range(1,13),default=12)
    opt=ap.parse_args()
    meta=protocol()
    cores=physical()
    size,end=STAGES[opt.stage]
    seeds=SEEDS[:size]
    print(opt.stage,size,'seeds x',len(ARMS),'arms N',end,'=',COST(size,end),'+ 2 anchors. Physical cores:',len(cores),flush=True)
    if opt.mode=='plan':return
    root=opt.out.resolve()
    solver=opt.solver.resolve()
    if root.is_relative_to(solver) or root.is_relative_to(ROOT):
        raise ValueError('Use a separate output directory')
    if sys.version_info[:2]!=(3,12):raise RuntimeError('Use Python 3.12')
    for pkg,v in {'numpy':'2.4.6','scipy':'1.15.3','pandas':'2.2.3'}.items():
        if version(pkg)!=v:raise RuntimeError(f'Use the V12 machine environment, expected {pkg}=={v}')
    meta['versions'].update({k:version(k) for k in ['numba','scikit-learn','vtk','pyvista','threadpoolctl']})
    if len(cores)<opt.workers:raise RuntimeError('Too few eligible physical cores')
    restrict(cores[:opt.workers])
    root.mkdir(parents=True,exist_ok=True)
    with exclusive(root):
        stamp=root/'manifest.json'
        if stamp.exists():
            if f.read(stamp)!=meta:raise RuntimeError('Environment/protocol changed. Preserve the old directory.')
        else:
            if any(p.name!='running.lock' for p in root.iterdir()):raise RuntimeError('Unrecognized output directory')
            f.save(stamp,meta)
        with ProcessPoolExecutor(opt.workers,mp_context=multiprocessing.get_context('spawn'),
                                 initializer=startup,initargs=(solver,)) as pool:
            print('Anchors',list(pool.map(run_one,anchor_jobs(root))),flush=True)
            if opt.mode=='check':return
            fails=batch(pool,root,[(s,'init',12) for s in seeds])
            bad={s for s,a in fails}
            for n in range(24,end+1,12):
                todo=[(s,a,n) for a in ARMS for s in seeds if s not in bad and (s,a) not in fails]
                fails.update(batch(pool,root,todo))
                if not fails:collect(root,seeds,n)
            if fails:raise RuntimeError(f'No partial final statistics. Inspect errors.log and resume {sorted(fails)}')
        archive(root,opt.stage,seeds,end)
if __name__=='__main__':main()
