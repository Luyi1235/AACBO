"""Isolated, atomic evaluations against the original C10 solver. No monkey-patched physics."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

from experiment_c_20261218 import c4_problem as c

ROOT = Path(__file__).resolve().parents[1]
C10 = ROOT / 'results/experiment_c_complex10'
WING = ('RCAIDE/Library/Methods/Mass_Properties/Weight_Buildups/'
        'Conventional/General_Aviation/FLOPS/compute_wing_weight.py')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def solver(root):
    if not __debug__:
        raise RuntimeError('Run without -O')
    base = Path(root).resolve()
    meta = json.loads((C10 / 'analysis/protocol.json').read_bytes())['protocol']
    def git(*args):
        return subprocess.check_output(['git', '-C', str(base), *args], text=True).strip()
    if git('rev-parse', 'HEAD') != meta['rcaide'] or git('status', '--porcelain', '--untracked-files=no'):
        raise RuntimeError('Expected clean RCAIDE snapshot ' + meta['rcaide'])
    if digest((base / WING).read_bytes()) != meta['wing_sha']:
        raise RuntimeError('Wing model mismatch')
    sys.path.insert(0, str(base))
    import RCAIDE
    from VnV.Verification.network_electric import battery_electric_aircraft_test as ref
    for module in (RCAIDE, ref):
        if not Path(module.__file__).resolve().is_relative_to(base):
            raise RuntimeError('Shadowed solver module')
    return meta['rcaide']


def initial(seed):
    with patch.object(c, 'SEED', seed):
        return c.initial()


def read(path):
    return json.loads(path.read_bytes())


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(payload, allow_nan=False, separators=(',', ':')), encoding='utf8')
    tmp.replace(path)


def evaluate(path, x, detail, job=None):
    """Failures stay charged. Only explicit solver failures are recoverable."""
    if job is None:
        job = c.job(x, path.stem)
    if path.exists():
        d = read(path)
        if d['job'] != job or d['row']['design'] != x or d['detail'] != detail:
            raise ValueError(f'Incompatible checkpoint {path}')
        return d['row']
    tic = time.monotonic()
    try:
        result = c.evaluate(job)
    except (FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        result = dict(flags=['arithmetic'], error=type(exc).__name__, message=str(exc))
        row = dict(design=x, status='failed', feasible=False, objective=None, constraints={})
    else:
        if set(result['flags']) - {'balance', 'solver', 'energy'} or (
                'energy' in result['flags'] and 'solver' not in result['flags']):
            raise RuntimeError(f"Invalid physical interface at {path}: {result['flags']}")
        row = c.record(x, result)
    save(path, dict(job=job, detail=detail, result=result, row=row, seconds=time.monotonic()-tic))
    return row


def start_point(args):
    folder, seed, i = args
    return evaluate(folder / str(seed) / f'init_{i+1:02d}.json', initial(seed)[i], {})


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    root, out, *seeds = sys.argv[1:]
    with ProcessPoolExecutor(8, initializer=solver, initargs=(root,)) as pool:
        list(pool.map(start_point, [(Path(out), int(s), i) for s in seeds for i in range(12)]))
