"""Write the input-only, response-free protocol and paired initialization ledger."""
import csv
import hashlib
import json
from pathlib import Path
from dataclasses import asdict
from examples.aacbo_v1 import VERSION, ROUTES, FRACTION, designs, optimizer
from examples.otter import parameters

ROOT = Path(__file__).parent
METHODS = ('AACBO', 'random', 'GA', 'blackbox_CEI', 'FN_CEI', 'private', 'shared',
           'private_residual', 'half_kernel', 'adaptive', 'w075', 'no_drag')


def main():
    points = designs()
    rows = [parameters(p, km) for km in ROUTES for p in points]
    assert len(rows) == len({tuple(r.values()) for r in rows}) == 320
    seeds = list(range(6100, 6132))
    ledger = []
    for km in ROUTES:
        for seed in seeds:
            opt = optimizer(km, seed)
            ids = []
            for i in range(opt.cfg.initial):
                x = opt.ask()['design']
                ids.append(points.index(x))
                # Initial selection depends only on locations. Never call a solver.
                opt.tell(i, status='stopped', reason='input-only plan')
            assert len(set(ids)) == 4 and sum(points[j]['branch']=='nmc' for j in ids)==2
            ledger.append([km, seed, *ids])
    with (ROOT/'initial.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['km', 'seed', 'id0', 'id1', 'id2', 'id3'])
        writer.writerows(ledger)
    cfg = asdict(opt.cfg)
    del cfg['seed']
    protocol = dict(version=VERSION, km=ROUTES, seeds=seeds, config=cfg, methods=METHODS,
                    terminal_shared_weight=.5, fraction=FRACTION, near_ratio=1.005, miss=17,
                    primary_upper_bounds={'private':0, 'shared':.25, 'FN_CEI':0},
                    bootstrap=dict(seed=20261214, n=50000, upper_quantile=1-.05/3),
                    grid_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
                    designs_per_route=points, trajectories=len(ledger)*len(METHODS),
                    replay_calls=len(ledger)*len(METHODS)*cfg['budget'])
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n', encoding='utf8')
    print(len(ledger), len({tuple(r[2:]) for r in ledger}), protocol['trajectories'], protocol['replay_calls'])


if __name__ == '__main__':
    main()
