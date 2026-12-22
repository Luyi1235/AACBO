"""Post hoc 2 x 2 grid and static-trim diagnosis, N48 primary recommendations only."""
from collections import defaultdict
from pathlib import Path
import sys
from time import monotonic
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from research_v2.flight import c, solver, save, read, evaluate, digest, C10
from research_v2.report import check, export
from research_v2.trim import trimmed
from research_v3.check_designs import DEV, source_dir, choices, validation_job
from research_v3.continue48 import SEEDS

ARCHIVE=Path(__file__).resolve().parent/'results'/'sensitivity'


def designs(root,partial=False):
    seen={}
    for s in SEEDS:
        for m in DEV:
            folder=source_dir(root,s,m)
            if partial and not (folder/f'{m}_48.json').is_file():
                continue
            j,i,x,soc=choices(folder,m)[0]
            key=digest(repr(sorted(x.items())).encode())[:16]
            if key in seen:
                assert seen[key]==x
            seen[key]=x
            yield key,s,m,i,x,folder


def run(root,base,partial):
    solver(base)
    for key,s,m,i,x,folder in designs(root,partial):
        for mode in ('fine','trim'):
            uid=mode+'_'+key
            path=root/'factors'/(uid+'.json')
            if path.exists():
                continue
            if mode=='fine':
                evaluate(path,x,{},validation_job(x,uid,750))
            else:
                start=monotonic()
                d=trimmed(x,uid)
                save(path,dict(d,seconds=monotonic()-start))
            print('DONE',s,m,uid,flush=True)


def pack(root):
    ARCHIVE.mkdir(exist_ok=True,parents=True)
    names=sorted({key for key,*_ in designs(root)})
    index={}
    for i in range(0,len(names),3):
        dest=ARCHIVE/f'group_{i//3:02d}.zip'
        with ZipFile(dest,'w') as z:
            for key in names[i:i+3]:
                for mode in ('fine','trim'):
                    p=root/'factors'/f'{mode}_{key}.json'
                    z.writestr(ZipInfo(p.name),p.read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=6)
        index[dest.name]=digest(dest.read_bytes())
    save(ARCHIVE/'index.json',index)


def unpack(root):
    out=root/'factors'
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise ValueError(out)
    for name,sha in read(ARCHIVE/'index.json').items():
        src=ARCHIVE/name
        if src.resolve().parent!=ARCHIVE.resolve() or digest(src.read_bytes())!=sha:
            raise ValueError(name)
        with ZipFile(src) as z:
            for member in z.namelist():
                p=out/member
                if p.exists() or p.resolve().parent!=out.resolve() or p.suffix!='.json':
                    raise ValueError(p)
                p.write_bytes(z.read(member))


def audit(root,out):
    results={}
    labels=defaultdict(list)
    for key,s,m,i,x,folder in designs(root):
        a=read(folder/f"{'init' if i<=12 else m}_{i:02d}.json")
        d=read(root/'postcheck'/f'750_{s}_{m}_0.json')
        b,t=[read(root/'factors'/f'{k}_{key}.json') for k in ('fine','trim')]
        rec=dict(design=key,branch=x['branch'],parallel=x['parallel'])
        for label,data,fine,trim,uid in [
                ('base',a,False,False,a['job']['uid']),('fine',b,True,False,'fine_'+key),
                ('trim',t,False,True,'trim_'+key),('both',d,True,True,f'750_{s}_{m}_0')]:
            check(data)
            r=data['result']
            assert not r['flags'] and r['grid']==([28,14] if fine else [20,10])
            assert data['job']==(validation_job(x,uid,750) if fine else c.job(x,uid))
            if trim:
                assert data['trim_valid'] and set(data['trim'])==set(r['segments'])
                for v in data['trim'].values():
                    assert min(v['q_Pa'])>0 and max(map(abs,v['residual']))<=1.e-5
                    assert max(map(abs,v['elevator_deg']))<=25 and max(map(abs,v['moment_Nm']))<1.
            rec.update({label+'_J':r['objective_kWh'],label+'_soc':r['min_soc'],label+'_ok':int(r['feasible'])})
        for k in ('J','soc'):
            rec['grid_effect_'+k]=rec['fine_'+k]-rec['base_'+k]
            rec['trim_effect_'+k]=rec['trim_'+k]-rec['base_'+k]
            rec['interaction_'+k]=rec['both_'+k]-rec['fine_'+k]-rec['trim_'+k]+rec['base_'+k]
        if key in results:
            assert results[key]==rec
        labels[key].append(f'{s}_{m}')
        results[key]=rec
    rows=[dict(methods=','.join(labels[k]),**v) for k,v in results.items()]
    export(out,'factorial',rows)
    print(len(rows),'distinct primary designs, feasible totals',
          [sum(r[k+'_ok'] for r in rows) for k in ('base','fine','trim','both')])


if __name__=='__main__':
    mode,source,*args=sys.argv[1:]
    root=Path(source)
    if not __debug__ or root.resolve().is_relative_to(C10):
        raise ValueError('Use an independent directory, enable assertions')
    if mode=='run':
        run(root,args[0],'--partial' in args)
    elif mode=='pack':
        pack(root)
    elif mode=='unpack':
        unpack(root)
    elif mode=='audit':
        audit(root,Path(args[0]))
    else:
        raise ValueError(mode)
