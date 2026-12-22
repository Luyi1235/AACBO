"""Portable C10 follow-up with independent worker processes and immutable prefix checks."""
import os
for key in ('OMP', 'OPENBLAS', 'MKL', 'BLIS', 'NUMEXPR'):
    os.environ[key+'_NUM_THREADS'] = '1'
os.environ['MPLBACKEND'] = 'Agg'

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import platform
import numpy as np
import scipy

from .flight import ROOT, C10, solver, initial, read, save, digest, evaluate, start_point
from .policy import PRIMARY, propose


def worker(task):
    folder, seed, method, budget = task
    base = folder / str(seed)
    rows = [read(base / f'init_{i:02d}.json')['row'] for i in range(1, 13)]
    for i in range(13, budget+1):
        x, detail = propose(method, rows, seed)
        row = evaluate(base / f'{method}_{i:02d}.json', x, detail)
        rows.append(row)
    return seed, method, min((r['objective'] for r in rows if r['feasible']), default=None)


def manifest(seeds, methods):
    meta = read(C10 / 'analysis/protocol.json')['protocol']
    for name, sha in meta['hashes'].items():
        f = ROOT / name.replace(chr(92), '/')
        if name == 'c10_run.py':
            f = ROOT / 'experiment_c_20261218' / name
        if digest(f.read_bytes()) != sha:
            raise RuntimeError(f'Frozen dependency changed: {name}')
    files = ['policy.py', 'flight.py', 'run.py']
    if set(methods) & {'Features', 'Network', 'ARD'}:
        files.append('controls.py')
    return dict(seeds=seeds, methods=methods, max_steps=48, init=12,
                solver=meta['rcaide'], protocol=digest((C10/'analysis/protocol.json').read_bytes()),
                source={f:digest((Path(__file__).parent / f).read_bytes()) for f in files},
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('solver', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seeds', nargs='+', type=int, default=[831000, 832000])
    ap.add_argument('--methods', nargs='+', default=list(PRIMARY),
                    choices=[n+k for n in 'SMRIK' for k in '01'] + ['MixedBO','Features','Network','ARD'])
    ap.add_argument('--until', type=int, default=48, choices=range(12,49))
    args = ap.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        ap.error('Duplicate task')
    if not __debug__ or min(args.seeds) < 0:
        ap.error('Use nonnegative seeds and enable assertions')
    root = args.output.resolve()
    if root.is_relative_to(C10):
        ap.error('Protect the C10 archive')
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'RUNNING.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        meta = manifest(args.seeds, args.methods)
        path = root / 'manifest.json'
        if path.exists() and read(path) != meta:
            raise ValueError('Incompatible source, protocol or runtime')
        save(path, meta)
        with ProcessPoolExecutor(args.workers, initializer=solver, initargs=(args.solver,)) as pool:
            jobs = [(root, seed, i) for seed in args.seeds for i in range(12)]
            for _, seed, i in jobs:
                path = root / str(seed) / f'init_{i+1:02d}.json'
                if path.exists() and read(path)['row']['design'] != initial(seed)[i]:
                    raise ValueError(f'Wrong initial design in {path}')
            list(pool.map(start_point, jobs))
            tasks = [(root,s,m,args.until) for s in args.seeds for m in args.methods]
            for result in pool.map(worker, tasks):
                print('FINISHED', result, flush=True)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
