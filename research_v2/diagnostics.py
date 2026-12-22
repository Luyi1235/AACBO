"""Cold-start comparisons on common C10 random targets, without adaptive selection."""
from pathlib import Path
import sys
from statistics import mean
import numpy as np

from .pools import METHODS, C_SEEDS, archive
from .policy import prepare
from .profile import build
from .report import export, grouped


def predictions(method, rows, points, seed):
    graph,hist,best = prepare('S1' if method=='P1' else method,rows)
    diag = {}
    if method=='P1':
        graph,diag = build(graph,hist)
    post = graph.fit(hist,128,seed+13)
    for b in graph.space.branches:
        group = [(i,r) for i,r in enumerate(points,13) if r['design']['branch']==b]
        if not group:
            continue
        d = post.sample([r['design'] for _,r in group])
        prob = np.logical_and.reduce([d[k]<=0 for k in graph.constraints]).mean(axis=1)
        for z,(i,r) in enumerate(group):
            j = d['terminal'][z]
            p = float(prob[z])
            complete = r['status']=='complete'
            row = dict(seed=seed,step=i,method=method,branch=b,status=r['status'],
                       pred=float(j.mean()),sd=float(j.std()),p=p,rho=diag.get('residual_rho'))
            if complete:
                y = r['objective']
                ql,qu = np.quantile(j,[.025,.975])
                row.update(J=y,feasible=int(r['feasible']),error=y-float(j.mean()),
                           covered=int(ql<=y<=qu),width=float(qu-ql),brier=(p-int(r['feasible']))**2,
                           crps=float(np.abs(j-y).mean()-.5*np.abs(j[:,None]-j[None,:]).mean()))
            yield row


def main(root):
    forecasts = []
    for i,s in enumerate(C_SEEDS):
        rows,pool=archive(s)
        points=pool[i*36:(i+1)*36]
        for m in METHODS+('P1',):
            forecasts.extend(predictions(m,rows,points,s))
    export(root,'common_predictions',forecasts)
    results = []
    for key,allrows in grouped(forecasts,['method']):
        rows = [r for r in allrows if r['status']=='complete']
        results.append(dict(**key,n=len(rows),failed=len(allrows)-len(rows),
                       rmse=mean(r['error']**2 for r in rows)**.5,
                       **{k:mean(r[k] for r in rows) for k in
                          ('error','sd','covered','width','crps','p','feasible','brier')}))
    export(root,'common_scores',results)


if __name__=='__main__':
    main(Path(sys.argv[1]))
