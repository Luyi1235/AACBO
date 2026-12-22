"""Deterministic, individually inspectable archives of large raw tables."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

LARGE = ('actions', 'support', 'calibration', 'ceiling', 'prediction', 'refit_actions')


def pack(root, names=LARGE):
    raw = root/'raw'
    raw.mkdir(exist_ok=True)
    for name in names:
        path = root/(name+'.csv')
        if not path.exists():
            continue
        data = path.read_bytes()
        with zipfile.ZipFile(raw/(name+'.zip'), 'w') as z:
            member = zipfile.ZipInfo(path.name)
            member.create_system = 3
            z.writestr(member, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        if content(root, name, archive=True) != data:
            raise ValueError(name)
        path.unlink()


def content(root, name, archive=False):
    path = root/(name+'.csv')
    if path.exists() and not archive:
        return path.read_bytes()
    with zipfile.ZipFile(root/'raw'/(name+'.zip')) as z:
        if z.namelist() != [path.name]:
            raise ValueError('Archive member mismatch')
        return z.read(path.name)


def index(root):
    files = sorted(set(p.stem for p in root.glob('*.csv')) | set(LARGE))
    table = {}
    for name in files:
        data = content(root, name)
        table[name] = dict(sha256=sha256(data).hexdigest(), rows=len(data.splitlines())-1)
    return table


if __name__ == '__main__':
    d = Path(sys.argv[1])
    pack(d)
    (d/'index.json').write_text(json.dumps(index(d), indent=2)+'\n')
