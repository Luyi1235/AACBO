"""Deterministic, path-checked, lossless archive of flight and decision records."""
import argparse
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from .flight import digest, read, save, C10

BASE=Path(__file__).resolve().parent
RAW=BASE/'results'/'raw'


def pack(root):
    entries=defaultdict(dict)
    names=('C2','controls','extension','physics','static_trim','wing','pools','buffer','altitude')
    counts=(313,97,73,28,6,12,6,6,49)
    for name,n in zip(names,counts,strict=True):
        files=sorted((root/name).rglob('*.json'))
        if len(files)!=n or (root/name/'RUNNING.lock').exists():
            raise ValueError((name,len(files),n))
        for p in files:
            group=name
            if name in names[:3] and p.name!='manifest.json':
                if name!='C2' and p.name.startswith('init_'):
                    assert p.read_bytes()==(root/'C2'/p.parent.name/p.name).read_bytes()
                    continue
                group+='_'+p.parent.name+'_'+p.name.split('_')[0]
            if name=='pools':
                group+='_'+p.stem
            entries[group][p.relative_to(root).as_posix()]=p
    RAW.mkdir(parents=True,exist_ok=True)
    meta={}
    for group,files in sorted(entries.items()):
        name=group+'.zip'
        with ZipFile(RAW/name,'w') as z:
            for key,p in sorted(files.items()):
                z.writestr(ZipInfo(key),p.read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=6)
        meta[name]=dict(sha256=digest((RAW/name).read_bytes()),files=len(files))
    save(RAW/'index.json',meta)


def unpack(root):
    if root.exists() and any(root.iterdir()):
        raise ValueError('Use an empty output directory')
    meta=read(RAW/'index.json')
    for name,rec in meta.items():
        if Path(name).name!=name or not name.endswith('.zip'):
            raise ValueError(name)
        path=RAW/name
        if digest(path.read_bytes())!=rec['sha256']:
            raise ValueError('Digest mismatch '+name)
        with ZipFile(path) as z:
            if len(z.namelist())!=rec['files']:
                raise ValueError(name)
            for key in z.namelist():
                dest=(root/PurePosixPath(key)).resolve()
                if not dest.is_relative_to(root.resolve()) or dest.suffix!='.json' or dest.exists():
                    raise ValueError(key)
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(z.read(key))
    for p in (root/'C2').glob('*/init_*.json'):
        for group in ('controls','extension'):
            (root/group/p.parent.name/p.name).write_bytes(p.read_bytes())


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['pack','unpack'])
    ap.add_argument('folder',type=Path)
    args=ap.parse_args()
    if not __debug__ or args.folder.resolve().is_relative_to(C10):
        raise ValueError('Protect C10 and enable checks')
    (pack if args.mode=='pack' else unpack)(args.folder)
