"""Fixed, checkpointed confirmation study, with a two-point preflight and a sandbox mode."""
import os
for key in ('OMP','OPENBLAS','MKL','BLIS','VECLIB_MAXIMUM','NUMEXPR'):
    os.environ[key+'_NUM_THREADS']='1'
os.environ['MPLBACKEND']='Agg'
os.environ['CUDA_VISIBLE_DEVICES']=''

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
from importlib.metadata import version
import json
from pathlib import Path
import platform
import socket
import time
import traceback
import zipfile
from research_v2.flight import ROOT, C10, c, solver, save, read, evaluate, digest, initial
from research_v2.physics import cases
from research_v2.run import manifest
from research_v2.altitude import job as high_job
from .audit import tables, verified, record_check, close
from .check_designs import choices, verify
from .compare import decision

SEEDS=tuple(range(1103000,1115000,1000))
METHODS=('S1','M0','M1','R1','P1','Flat','C1','Network','BoTorch')
STAGES=(12,16,24,36,48)


def spec(height,sandbox=False):
    seeds=[1189000] if sandbox else list(SEEDS)
    arms=list(METHODS)
    meta=manifest(seeds,arms)
    sources=sorted(p for d in ('aacbo','examples','experiment_c_20261218','research_v2','research_v3')
                   for p in (ROOT/d).rglob('*.py'))
    meta['source']={p.relative_to(ROOT).as_posix():digest(p.read_bytes()) for p in sources}
    meta['packages']={p:version(p) for p in ('botorch','gpytorch','linear_operator','torch',
                      'numpy','scipy','scikit-learn','threadpoolctl','numba','vtk','pyvista')}
    return dict(meta,height=height,mode='sandbox' if sandbox else 'confirmation',
                os=platform.system(),arch=platform.machine())


def sandbox_or_study(meta):
    return 'sandbox' if meta['mode']=='sandbox' else 'study'


def work(root,meta):
    return [(root/'flights'/str(s),meta['height'],s,m)
            for s in meta['seeds'] for m in meta['methods']]


def anchors(root):
    expected=['seed_715000/AACBO_38.json','seed_719000/MixedBO_46.json']
    output=[]
    with zipfile.ZipFile(C10/'AACBO_C10_raw.zip') as z:
        for job,x in cases():
            if not job['uid'].startswith('check_'):
                continue
            key=next(k for k in expected if 'check_'+k[:-5].replace('/','_')==job['uid'])
            truth=json.loads(z.read(key))
            dest=root/'anchors'/(job['uid']+'.json')
            evaluate(dest,x,{},job)
            d=read(dest)
            record_check(d,x,job['uid'],750)
            a,b=d['result'],truth['result']
            assert not a['flags'] and a['feasible']==b['feasible']
            for k,t in [('terminal_kWh',1.e-4),('min_soc',1.e-6),('kg',1.e-4)]:
                close(a[k],b[k],t)
            output.append(dict(name=key,J=a['terminal_kWh'],soc=a['min_soc'],kg=a['kg'],ok=a['feasible']))
    assert len(output)==2
    return output


def initialize(solver_path,root):
    global logs
    logs=root/'logs'
    logs.mkdir(exist_ok=True,parents=True)
    solver(solver_path)


def check_prefix(folder,s,h,m,stop,start):
    rows=[]
    for i in range(1,stop+1):
        label='init' if i<=12 else m
        key=f'{label}_{i:02d}'
        f=folder/(key+'.json')
        if not f.exists():
            raise FileNotFoundError(f)
        row=read(f)
        receipt=folder/(key+'.sha256')
        if not receipt.exists() or digest(f.read_bytes())!=receipt.read_text().strip():
            raise ValueError(f'Unverified prefix: {f}')
        if i<=12:
            assert row['row']['design']==start[i-1]
        rows.append(row['row'])
    return rows


def flight(task):
    folder,h,s,m,first,end=task
    fn=c.job if h==750 else high_job
    start=initial(s)
    rows=[] if m=='init' else check_prefix(folder,s,h,m,first-1,start)
    for i in range(first,end+1):
        key=f'{m}_{i:02d}'
        f=folder/(key+'.json')
        receipt=folder/(key+'.sha256')
        if f.exists() and receipt.exists():
            if digest(f.read_bytes())!=receipt.read_text().strip():
                raise ValueError(f'Changed receipt {f}')
            d=read(f)
            if m=='init':
                assert d['row']['design']==start[i-1]
            rows.append(d['row'])
            continue
        if receipt.exists():
            raise RuntimeError(f'Missing charged evaluation {f}')
        tic=time.monotonic()
        if m=='init':
            x,detail=start[i-1],{}
        else:
            x,detail=decision(m,rows,s)
            assert all(r['design']!=x for r in rows)
        overhead=time.monotonic()-tic
        row=evaluate(f,x,detail,fn(x,key))
        d=read(f)
        record_check(d,x,key,h)
        if 'policy_seconds' not in d:
            save(f,dict(d,policy_seconds=overhead))
        tmp=receipt.with_suffix('.pending')
        tmp.write_text(digest(f.read_bytes())+'\n',encoding='ascii')
        tmp.replace(receipt)
        rows.append(row)
    return f'{s} {m} {first}-{end}'


def execute(item):
    kind,task=item
    with (logs/f'worker_{os.getpid()}.log').open('a',encoding='utf8') as f:
        with redirect_stdout(f),redirect_stderr(f):
            return verify(task) if kind=='verify' else flight(task)


def batch(pool,jobs,root,title):
    pending={pool.submit(execute,j):j for j in jobs}
    errors=[]
    for k,f in enumerate(as_completed(pending),1):
        try:
            result=f.result()
        except Exception:
            errors.append(dict(job=str(pending[f]),trace=traceback.format_exc()))
            result='ERROR'
        print(title,k,'/',len(jobs),result,flush=True)
    if errors:
        save(root/f'errors_{title}_{time.time_ns()}.json',errors)
        raise RuntimeError('Some trajectories failed. Unaffected tasks retained. See errors_*.json')


def checkpoint(root,meta,n):
    cells=work(root,meta)
    out=root/f'N{n:02d}'
    for folder,h,s,m in cells:
        check_prefix(folder,s,h,m,n,initial(s))
    tables(out,cells,n)
    save(out/'checkpoint.json',dict(height=meta['height'],n=n,
         evaluations=len(meta['seeds'])*(12+(n-12)*len(meta['methods'])),arms=meta['methods']))
    print('CHECKED',out,flush=True)


def package(root):
    # Exclude process logs and absolute host paths from the handoff.
    dest=root/'results.zip'
    tmp=root/'results.zip.pending'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(root.rglob('*')):
            if (p.is_file() and not p.is_symlink() and p.suffix in ('.json','.csv','.sha256')
                and not p.name.startswith('errors_') and p.name!='results.zip.sha256'):
                z.write(p,p.relative_to(root).as_posix())
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(dest)
    (root/'results.zip.sha256').write_text(digest(dest.read_bytes())+'  results.zip\n',encoding='ascii')


def run(args):
    root=args.output.resolve()
    src=args.solver.resolve()
    if not __debug__ or root.is_relative_to(ROOT) or root.is_relative_to(src):
        raise ValueError('Use an independent output directory and keep assertions enabled')
    meta=spec(args.height,args.sandbox)
    ns=len(meta['seeds'])
    na=len(meta['methods'])
    stages=[n for n in STAGES if n<=args.until]
    if args.sandbox and args.until>16:
        stages=[12,16]
    counts={n:ns*(12+(n-12)*na) for n in stages}
    print('Plan',sandbox_or_study(meta),args.height,counts,'anchors 2, check limit',ns*na*2 if 48 in stages else 0,
          flush=True)
    if args.plan:
        return
    root.mkdir(exist_ok=True,parents=True)
    specfile=root/'manifest.json'
    if not specfile.exists() and any(root.iterdir()):
        raise ValueError('Nonempty directory without a manifest')
    lock=root/'RUNNING.lock'
    with lock.open('x',encoding='utf8') as f:
        f.write(f'{socket.gethostname()} {os.getpid()}')
    try:
        if specfile.exists() and read(specfile)!=meta:
            raise ValueError('Conflicting code, environment or study cohort')
        save(specfile,meta)
        solver(src)
        with (root/'preflight.log').open('a',encoding='utf8') as f:
            with redirect_stdout(f),redirect_stderr(f):
                checks=anchors(root)
        save(root/'preflight.json',checks)
        print('Two frozen solver anchors matched.',flush=True)
        if args.preflight:
            return
        with ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(src,root)) as pool:
            last=0
            for n in stages:
                if n==12:
                    jobs=[('flight',(root/'flights'/str(s),args.height,s,'init',i,i))
                          for s in meta['seeds'] for i in range(1,13)]
                else:
                    jobs=[('flight',cell+(last+1,n)) for cell in work(root,meta)]
                batch(pool,jobs,root,f'N{n:02d}')
                checkpoint(root,meta,n)
                last=n
            if last==48 and not args.skip_checks:
                tasks=[('verify',(root/'verification',h,s,m,k,rec))
                       for folder,h,s,m in work(root,meta)
                       for k,rec in enumerate(choices(folder,m))]
                batch(pool,tasks,root,'verification')
                verified(root/'verification',work(root,meta),root/'N48')
        package(root)
        print('COMPLETE',root/'results.zip',flush=True)
    finally:
        lock.unlink()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('solver',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--workers',type=int,default=6,choices=range(1,13))
    ap.add_argument('--height',type=int,choices=(750,1000),default=750)
    ap.add_argument('--until',type=int,choices=STAGES,default=48)
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--plan',action='store_true')
    ap.add_argument('--sandbox',action='store_true')
    ap.add_argument('--skip-checks',action='store_true')
    run(ap.parse_args())


if __name__=='__main__':
    main()
