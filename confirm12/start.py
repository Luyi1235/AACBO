"""Run as a module. This file never modifies the solver checkout."""
import argparse,os,sys,json,platform,multiprocessing,traceback,zipfile,contextlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from .worker import run_one,anchor_jobs,startup,digest,read,save
from .design import SEEDS,ARMS,matrix,produce,prefix,HERE
from .cores import physical,restrict

@contextlib.contextmanager
def exclusive(root):
    path=root/'running.lock'
    with path.open('a+b') as f:
        if path.stat().st_size==0:f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def manifest():
    files={}
    for line in (HERE/'FILES.sha256').read_text().splitlines():
        h,name=line.split('  ',1)
        if h!=digest((HERE.parent/name).read_bytes()):raise ValueError('source mismatch '+name)
        files[name]=h
    return files

def verify():
    if not __debug__:raise RuntimeError('Enable assertions')
    if sys.version_info[:2]!=(3,12):raise RuntimeError('Use CPython 3.12')
    from importlib.metadata import version
    versions={k:version(k) for k in ['numpy','scipy','pandas','numba','scikit-learn','vtk','pyvista']}
    for k,v in [('numpy','2.4.6'),('pandas','2.2.3'),('scipy','1.15.3')]:
        if versions[k]!=v:raise RuntimeError('expected '+k+'=='+v)
    assert produce()==matrix()
    assert len({tuple(sorted(x.items())) for xs in matrix().values() for x in xs})==576
    return dict(sources=manifest(),python=platform.python_version(),os=platform.system(),versions=versions,
        groups=list(SEEDS),methods=list(ARMS),jobs=576,anchors=2)

def dispatch(pool,tasks,root):
    jobs={pool.submit(run_one,t):t for t in tasks}
    problems=[]
    for k,job in enumerate(as_completed(jobs),1):
        name=jobs[job][0].stem
        try:
            state,elapsed=job.result()
            print(f'{k}/{len(tasks)} {name} {state} {elapsed:.1f}s',flush=True)
        except Exception:
            err=traceback.format_exc()
            problems.append(name)
            print(err,flush=True)
            with (root/'errors.log').open('a',encoding='utf-8') as f:f.write(name+'\n'+err+'\n')
    if problems:raise RuntimeError('Unresolved infrastructure or consistency error: '+str(problems))

def archive(root):
    dest=root/'return.zip'
    tmp=root/'return.tmp'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for s in ('analysis','raw','anchors'):
            for p in sorted((root/s).iterdir()):
                if p.is_file() and p.suffix in ('.csv','.json','.sha256','.log'):z.write(p,p.relative_to(root))
        for s in ['manifest.json','run.json','errors.log']:
            if (root/s).exists():z.write(root/s,s)
        z.write(HERE/'inputs.json','inputs.json')
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert len([s for s in z.namelist() if s.startswith('raw/') and s.endswith('.json')])==576
    tmp.replace(dest)
    (root/'return.zip.sha256').write_text(digest(dest.read_bytes())+'  return.zip\n')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['plan','check','run'])
    ap.add_argument('--solver',type=Path,default=Path('../aacbo-solver'))
    ap.add_argument('--out',type=Path,default=Path('../aacbo-v12-result'))
    ap.add_argument('--workers',type=int,choices=range(1,13),default=12)
    a=ap.parse_args()
    cores=physical()
    if a.mode=='run':
        if len(cores)<a.workers:
            raise RuntimeError(f'Found {len(cores)} eligible physical cores for {a.workers} workers')
        restrict(cores[:a.workers])
    meta=verify()
    print('12 panels x 48 aircraft + 2 anchors. Eligible core representatives:',cores,flush=True)
    if a.mode=='plan':return
    root=a.out.resolve()
    if root.is_relative_to(a.solver.resolve()) or root==HERE.parent or root.is_relative_to(HERE):
        raise ValueError('Choose a separate output directory')
    root.mkdir(parents=True,exist_ok=True)
    with exclusive(root):
        stamp=root/'manifest.json'
        if stamp.exists():
            if read(stamp)!=meta:raise ValueError('Conflicting archive or runtime. Use a new directory.')
        else:
            if any(p.name!='running.lock' for p in root.iterdir()):raise ValueError('Nonempty directory')
            save(stamp,meta)
        count=a.workers if a.mode=='run' else min(a.workers,2)
        with ProcessPoolExecutor(count,initializer=startup,initargs=(str(a.solver.resolve()),),
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            dispatch(pool,anchor_jobs(root),root)
            print('ANCHORS PASS',flush=True)
            if a.mode=='check':return
            save(root/'run.json',dict(workers=count,core_representatives=cores[:count],numerical_threads=1))
            prior=0
            # 12 aircraft per group at each checkpoint, precomputed before any policy replay.
            for stop in [12,24,36,48]:
                jobs=[(root/'raw'/(prefix(int(k),i)+'.json'),xs[i],'panel',None)
                      for i in range(prior,stop) for k,xs in matrix().items()]
                dispatch(pool,jobs,root)
                print('CHECKED',stop*12,'of 576',flush=True)
                prior=stop
        from .analyze import settle
        settle(root)
        archive(root)
        print('COMPLETE',root/'return.zip')
if __name__=='__main__':main()
