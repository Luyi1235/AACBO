"""Package and verify the N48 extension. Reuse existing v2 records byte for byte."""
from pathlib import Path
import sys
import shutil
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from collections import defaultdict

from research_v2.flight import C10, digest, read, save
from research_v2.bundle import unpack as restore_v2
from .audit import tables, verified
from .check_designs import BASE, EXT, DEV, dev_tasks, source_dir
from .continue48 import SEEDS

RAW=Path(__file__).resolve().parent/'results'/'raw'


def cells(root):
    return [(source_dir(root,s,m),750,s,m) for s in SEEDS for m in DEV]


def old(root,s,m):
    if m in ('R1','P1'):
        return root/'unpacked'/'extension'/str(s)
    if m in ('ARD','Features','Network'):
        return root/'unpacked'/'controls'/str(s)
    return root/'unpacked'/'C2'/str(s)


def files(root):
    for key in ('N48','extra','bo'):
        if (root/key/'RUNNING.lock').exists():
            raise ValueError('Still running')
        yield 'protocols',root/key/'manifest.json'
    for folder,_,s,m in cells(root):
        for i in range(1,49):
            p=folder/f"{'init' if i<=12 else m}_{i:02d}.json"
            if i<=12 or m in BASE or (i<=24 and m in EXT):
                assert p.read_bytes()==(old(root,s,m)/p.name).read_bytes()
            else:
                yield f'{s}_{m}',p
    for folder,h,s,m,k,_ in dev_tasks(root,root/'postcheck'):
        yield f'verification_{s}_{k}',folder/f'{h}_{s}_{m}_{k}.json'


def pack(root):
    groups=defaultdict(list)
    for key,path in files(root):
        groups[key].append(path)
    RAW.mkdir(parents=True,exist_ok=True)
    index={}
    for key,paths in groups.items():
        dest=RAW/(key+'.zip')
        with ZipFile(dest,'w') as z:
            for p in sorted(paths):
                info=ZipInfo(p.relative_to(root).as_posix())
                z.writestr(info,p.read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=6)
        index[dest.name]=dict(sha256=digest(dest.read_bytes()),count=len(paths))
    save(RAW/'index.json',index)


def unpack(root):
    if root.exists() and any(root.iterdir()):
        raise ValueError('Choose empty directory')
    restore_v2(root/'unpacked')
    for filename,meta in read(RAW/'index.json').items():
        path=RAW/filename
        if path.resolve().parent!=RAW.resolve() or digest(path.read_bytes())!=meta['sha256']:
            raise ValueError(filename)
        with ZipFile(path) as z:
            assert len(z.namelist())==meta['count']
            for key in z.namelist():
                dest=(root/key).resolve()
                if not dest.is_relative_to(root.resolve()) or dest.exists() or dest.suffix!='.json':
                    raise ValueError(key)
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(z.read(key))
    for folder,_,s,m in cells(root):
        if m not in BASE:
            for i in range(1,25 if m in EXT else 13):
                name=f"{'init' if i<=12 else m}_{i:02d}.json"
                source=old(root,s,m)/name
                if not (folder/name).exists():
                    shutil.copyfile(source,folder/name)
    for key,p in files(root):
        if not p.is_file():
            raise FileNotFoundError(p)


def audit(root,out):
    for name in ('N48','extra','bo'):
        meta=read(root/name/'manifest.json')
        for filename,sha in meta['source'].items():
            src=Path(__file__).parent/filename
            if not src.exists():
                src=src.parents[1]/'research_v2'/filename
            if digest(src.read_bytes())!=sha:
                raise ValueError(src)
    a=tables(out,cells(root),48)
    b=verified(root/'postcheck',cells(root),out)
    print(len(a),'N48 runs,',sum(v['charges'] for v in b),'independent design checks')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Do not disable checks')
    mode,base,*etc=sys.argv[1:]
    folder=Path(base)
    if folder.resolve().is_relative_to(C10):
        raise ValueError('Protect C10')
    if mode=='pack':
        pack(folder)
    elif mode=='unpack':
        unpack(folder)
    elif mode=='audit':
        audit(folder,Path(etc[0]))
    else:
        raise ValueError(mode)
