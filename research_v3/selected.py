"""Re-score the frozen AACBO choices on their exact prefixes. Do not change any choice."""
from pathlib import Path
from statistics import mean
import json
import sys
from unittest.mock import patch
import zipfile
from aacbo import Config, search
from research_v2.flight import C10
from research_v2.policy import prepare, forecast
from research_v2.pools import C_SEEDS
from research_v2.report import close, export


def posterior_seed(g,h,best,seed):
    # The candidate pool consumes RNG draws before select requests its GP.
    class StopBeforeFit(Exception):
        pass
    cfg=Config(seed=seed,initial=12,budget=48,draws=128,candidates=512,refine=2)
    with patch.object(g,'fit',side_effect=StopBeforeFit) as fit:
        try:
            search.select(g,h,best,cfg)
        except StopBeforeFit:
            return fit.call_args.args[2]
    raise RuntimeError('No GP fit')


def history(z,s):
    def get(i):
        name='init' if i<=12 else 'AACBO'
        return json.loads(z.read(f'seed_{s}/{name}_{i:02d}.json'))
    prev=[get(i)['row'] for i in range(1,13)]
    for i in range(13,49):
        d=get(i)
        r=d['row']
        x=r['design']
        assert r['status']=='complete'
        old=d['detail']['forecast']
        g,h,best=prepare('M0',prev)
        u=posterior_seed(g,h,best,s)
        for m in ('M0','M1','S1'):
            graph,hist,b=prepare(m,prev)
            assert b==best
            f=forecast(graph.fit(hist,128,u),x,prev,b)
            if m=='M0':
                for k in ('pred_J','sd_J','p_feasible','p_joint','pred_soc','sd_soc'):
                    if f[k] is not None:
                        close(f[k],old[k])
                close(f['utility']*f['usability'],d['detail']['score'])
            ok=int(r['feasible'])
            p=f['p_feasible']
            gain=(max(0.,best-r['objective'])*ok if best is not None else None)
            yield dict(seed=s,step=i,model=m,branch=x['branch'],ok=ok,
                 soc=d['result']['min_soc'],violations=','.join(d['result']['violations']),
                 J=r['objective'],incumbent=best,p=p,brier=(p-ok)**2,sd=f['sd_J'],
                 error=f['pred_J']-r['objective'],pred_soc=f['pred_soc'],
                 predicted_joint=f['p_joint'],improved=int(gain>0) if gain is not None else None,
                 predicted_gain=f['utility'] if gain is not None else None,gain=gain)
        prev.append(r)


def main(out):
    with zipfile.ZipFile(C10/'AACBO_C10_raw.zip') as z:
        data=[r for s in C_SEEDS for r in history(z,s)]
    export(out,'selected',data)
    results=[]
    for m in ('M0','M1','S1'):
        for group,include in [('all',lambda r:True),('valid',lambda r:r['ok']),
                              ('invalid',lambda r:not r['ok'])]:
            a=[r for r in data if r['model']==m and include(r)]
            b=[r for r in a if r['gain'] is not None]
            results.append(dict(model=m,group=group,n=len(a),feasible=sum(r['ok'] for r in a),
                        soc_only=sum(r['violations']=='soc' for r in a),
                        soc_below64=sum(r['soc']<.64 for r in a),
                        rmse=mean(r['error']**2 for r in a)**.5,
                        **{k:mean(r[k] for r in a) for k in ('sd','p','brier')},
                        n_with_incumbent=len(b),
                        **{k:sum(r[k] for r in b) for k in ('predicted_joint','improved','predicted_gain','gain')}))
    export(out,'selected_summary',results)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable checks')
    main(Path(sys.argv[1]))
