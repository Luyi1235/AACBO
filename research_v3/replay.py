"""Re-evaluate each policy against its own recorded history. No solver needed."""
import os
for key in ('OMP','OPENBLAS','MKL','BLIS','NUMEXPR'):
    os.environ[key+'_NUM_THREADS']='1'
import sys
import time
from pathlib import Path
from .compare import decision
from .check_designs import source_dir, DEV
from .audit import record_check, close
from research_v2.flight import read, initial


def replay(folder,h,s,m,n,wait):
    rows=[]
    for i in range(1,n+1):
        name=f"{'init' if i<=12 else m}_{i:02d}"
        f=folder/(name+'.json')
        stop=time.monotonic()+wait
        while not f.exists() and time.monotonic()<stop:
            time.sleep(3)
        d=read(f)
        if i<=12:
            x=initial(s)[i-1]
        else:
            x,info=decision(m,rows,s)
            assert x==d['row']['design'],(s,m,i)
            if 'score' in info:
                close(info['score'],d['detail']['score'],1.e-6)
            for key,v in info.get('forecast',{}).items():
                old=d['detail']['forecast'][key]
                if isinstance(v,float):
                    close(v,old,1.e-6)
                elif isinstance(v,list):
                    for a,b in zip(v,old,strict=True):
                        close(a,b)
                else:
                    assert v==old
        record_check(d,x,name,h)
        rows.append(d['row'])
        if i%12==0 and i>12:
            print('checked',s,m,i,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable checks')
    root=Path(sys.argv[1])
    wait=float(sys.argv[2])
    methods=sys.argv[3:] or DEV
    for m in methods:
        for s in (831000,832000):
            replay(source_dir(root,s,m),750,s,m,48,wait)
