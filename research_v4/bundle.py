"""Lossless split and reconstruction of the logged decisions (CSV with LF)."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import gzip

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
RAW=OUT/'raw'
SUITES=('dev','archive','holdout','truss','next','structure','history','third','bars','reuse')
NAMES=(*SUITES,'shadow','minimal')


def pack(root):
    if RAW.exists() and any(RAW.iterdir()):
        raise ValueError("Only pack into an empty archive")
    RAW.mkdir(parents=True,exist_ok=True)
    manifest={}
    for k in NAMES:
        data=(root/(k+'.csv')).read_bytes()
        parts=[]
        for i in range(0,len(data),1050000):
            p=gzip.compress(data[i:i+1050000],compresslevel=7,mtime=0)
            name=f'{k}.{len(parts):02}.gz'
            (RAW/name).write_bytes(p)
            parts.append(sha256(p).hexdigest())
        manifest[k]=dict(sha256=sha256(data).hexdigest(),rows=data.count(b'\n')-1,parts=parts)
    (RAW/'index.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')


def unpack(root):
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose an empty directory")
    root.mkdir(parents=True,exist_ok=True)
    meta=json.loads((RAW/'index.json').read_text(encoding='utf8'))
    if set(meta)!=set(NAMES):
        raise ValueError('Incomplete list')
    for name in NAMES:
        parts=[]
        for k,signature in enumerate(meta[name]['parts']):
            p=(RAW/f'{name}.{k:02}.gz').read_bytes()
            if sha256(p).hexdigest()!=signature:
                raise ValueError(name)
            parts.append(gzip.decompress(p))
        content=b''.join(parts)
        if (sha256(content).hexdigest()!=meta[name]['sha256'] or
            content.count(b'\n')!=meta[name]['rows']+1):
            raise ValueError(name)
        (root/(name+'.csv')).write_bytes(content)


if __name__=='__main__':
    {'pack':pack,'unpack':unpack}[sys.argv[1]](Path(sys.argv[2]))
