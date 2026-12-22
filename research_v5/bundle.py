"""Content-addressed offline logs. Restore only known names to a new empty directory."""
from pathlib import Path
import sys,json,zipfile
from hashlib import sha256

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
RAW=RESULTS/'raw'
GROUPS={name:[name,name+'_actions'] for name in ('air','bars','dev','archive')}
GROUPS.update(controlled=['controlled'],check=['sensitivity','disjoint'],
   flights=[k+tag for tag in ('','_32_11','_48_15') for k in ('flight','flight_actions')])


def pack(root):
    if RAW.exists() and any(RAW.iterdir()):
        raise ValueError('Refusing to replace existing results')
    RAW.mkdir(parents=True,exist_ok=True)
    index={}
    for key,names in GROUPS.items():
        p=RAW/(key+'.zip')
        contents={}
        with zipfile.ZipFile(p,'w') as z:
            for name in names:
                data=(root/(name+'.csv')).read_bytes()
                contents[name]=dict(rows=data.count(b'\n')-1,sha256=sha256(data).hexdigest())
                z.writestr(zipfile.ZipInfo(name+'.csv'),data,compress_type=zipfile.ZIP_DEFLATED)
        index[key]=dict(files=contents,sha256=sha256(p.read_bytes()).hexdigest())
    (RAW/'index.json').write_text(json.dumps(index,indent=2)+'\n',encoding='utf8')


def unpack(root):
    if root.exists() and any(root.iterdir()):
        raise ValueError('Use a fresh directory')
    root.mkdir(parents=True,exist_ok=True)
    index=json.loads((RAW/'index.json').read_text())
    for key,names in GROUPS.items():
        p=RAW/(key+'.zip')
        if sha256(p.read_bytes()).hexdigest()!=index[key]['sha256']:
            raise ValueError('Archive hash mismatch')
        with zipfile.ZipFile(p) as z:
            for name in names:
                data=z.read(name+'.csv')
                rec=index[key]['files'][name]
                if sha256(data).hexdigest()!=rec['sha256'] or data.count(b'\n')-1!=rec['rows']:
                    raise ValueError(name)
                (root/(name+'.csv')).write_bytes(data)


if __name__=='__main__':
    {'unpack':unpack,'pack':pack}[sys.argv[1]](Path(sys.argv[2]))
