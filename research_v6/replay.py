from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from research_v5.field import families
from research_v5.disjoint import records, C_SEEDS
from research_v5.flight_operator import choose_second
from research_v5.value import gain
from research_v2.report import export
from .flight import law, score, observe


def repeated():
    return [(p+'/'+s, d) for _, _, group in families() for p, s, d in group]


def load(s, group):
    hist, pool = records(s)
    seen = [d['row']['design'] for d in hist]
    if group is None:
        group = [(f'seed_{s}/Random_{k:02d}.json', d) for k, d in enumerate(pool, 13)]
    return hist, [(key, d) for key, d in group if d['row']['design'] not in seen]


def select(e, k, l, order):
    tab = [score(e, i, k, l, order) for i in range(e.n)]
    picks = {name:int(np.argmax([row[name] for row in tab]))
             for name in ('base', 'A', 'P', 'AP', 'proposal')}
    ei = gain(e.mean[:e.n], np.sqrt(e.cov.diagonal()[:e.n]), e.cap, e.best)
    picks.update(Greedy=int(ei.argmax()), Info=int(np.argmax([r['AP']-r['base'] for r in tab])),
                 Hidden=picks['base'])
    return picks, ei, tab


def run(job):
    s, group, k, l, order, mode = job
    if mode not in ('excitation', 'constant', 'fit'):
        raise ValueError(mode)
    hist, pool = load(s, group)
    e, meta = law(hist, [r['row']['design'] for _, r in pool], uniform=mode == 'constant', refit=mode == 'fit')
    picks, ei, tab = select(e, k, l, order)
    tag = dict(seed=s, pool='random' if group is None else 'repeat', k=k, l=l,
               order=order, noise=mode)
    rows = []
    for name, i in picks.items():
        src, first = pool[i]
        a = first['row']
        if a['status'] == 'complete':
            z = observe(first, i, meta)
            j = choose_second(e, i, z[:2] if name == 'Hidden' else z, a['feasible'])
        else:
            local = ei.copy()
            local[i] = -np.inf
            j = int(local.argmax())
        dst, second = pool[j]
        b = second['row']
        best = min([e.best]+[r['objective'] for r in (a, b) if r['feasible']])
        rows.append(dict(**tag, policy=name, x=i, y=j, source=src, target=dst,
                         initial=e.best, last=best, failures=sum(r['status'] != 'complete' for r in (a, b))))
    # Only after every decision is committed do we score the unattainable oracle.
    optimum = min([e.best]+[d['row']['objective'] for _, d in pool if d['row']['feasible']])
    for r in rows:
        r.update(optimum=optimum, gap=r['last']-optimum)
    audit = [dict(**tag, **row, source=pool[i][0], beta0=meta['beta0'],
                  sd_A=np.sqrt(meta['va'][i]), sd_P=np.sqrt(meta['vp'][i])) for i, row in enumerate(tab)]
    print(tag, picks, flush=True)
    return rows, audit


if __name__ == '__main__':
    out = Path(sys.argv[1])
    groups = (None, repeated())
    jobs = [(s, g, k, l, order, const) for k, l, order, const in
            [(24, 9, 9, 'excitation'), (40, 13, 15, 'excitation'), (40, 13, 15, 'constant')]
            for s in C_SEEDS for g in groups]
    refit = sys.argv[3:] == ['fit']
    if refit:
        jobs = [(s, g, 40, 13, 15, 'fit') for s in C_SEEDS for g in groups]
    with ProcessPoolExecutor(int(sys.argv[2])) as workers:
        rows, audit = zip(*workers.map(run, jobs))
    export(out, 'refitted' if refit else 'replay', sum(rows, []))
    export(out, 'refit_actions' if refit else 'actions', sum(audit, []))
