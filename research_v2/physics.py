"""Independent physical checks, never used for fitting the search policies."""
from pathlib import Path
import csv
import json
import sys
import zipfile
from .flight import c, C10, solver, evaluate


def cases():
    # Full factorial with mass-matched packs and three wing/flight conditions.
    # Change only chemistry and parallel count WITHIN each pair.
    states = [(39.,10.0625,1.,0.,-3.,64.5,3.),
              (41.8,10.7,.56,.08,-3.,62.,2.2),
              (37.,9.5,.72,.35,-4.,70.,3.6)]
    for k, state in enumerate(states):
        for n, l in [(125,200),(150,240),(175,280)]:
            for b, count in [('nmc',n),('lfp',l)]:
                x = dict(zip(c.BOUNDS, state), branch=b, parallel=count)
                yield c.job(x, f'pair_{k}_{n}_{b}'), x
    # C10 winners: small win, largest win, loss. Change one discretization at a time.
    winners = list(csv.DictReader((C10/'analysis/by_seed.csv').read_text(encoding='utf-8-sig').splitlines()))
    with zipfile.ZipFile(C10 / 'AACBO_C10_raw.zip') as archive:
        for seed in (714000,716000,722000):
            for method in ('AACBO','MixedBO'):
                winner = next(r for r in winners if int(r['seed']) == seed and r['method'] == method)
                name = f"seed_{seed}/{method}_{int(winner['winner_step']):02d}.json"
                x = json.loads(archive.read(name))['row']['design']
                job = c.job(x, f'grid_{seed}_{method}')
                job['grid'] = [28,14]
                yield job, x
                if seed == 722000:
                    job = c.job(x, f'time_{seed}_{method}')
                    job['points'] = 17
                    for leg in job['legs']:
                        leg['control_points'] = job['points']
                    yield job, x
        for name in ('seed_715000/AACBO_38.json','seed_719000/MixedBO_46.json'):
            x = json.loads(archive.read(name))['row']['design']
            yield c.job(x, 'check_' + name.replace('/','_')[:-5]), x


if __name__ == '__main__':
    solver(sys.argv[1])
    for job, design in cases():
        path = Path(sys.argv[2]) / (job['uid']+'.json')
        evaluate(path, design, {}, job)
