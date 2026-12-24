"""Local refinement controls for new-seed confirmation only.

All policies keep the first 120 points, 1 perturbed incumbent, 95 probes
and 190 legal alternatives. V14 equivalence of the common path is tested.
"""
from .search import (architecture, transfer, around, levels, score, ranking, fit,
                     details, unit, c, np)

def controlled_pool(p,h,best,seed,control):
    if control not in ('Within','Local','V14'):raise ValueError(control)
    rng=np.random.default_rng([seed,len(h),14])
    pts=[];src=[];scores=[]
    def add(batch,kind):
        v=score(p,batch,h,best)
        pts.extend(batch);src.extend([kind]*len(batch));scores.extend(v)
        return v
    def leaders():
        order=ranking(np.asarray(scores))
        leaders={}
        for j in order:leaders.setdefault(architecture(pts[j]),pts[j])
        return pts[order[0]],leaders
    anchors=[]
    for k in range(6):
        branch=('nmc','lfp')[k%2]
        for count in c.LEVELS[branch]:
            x=c.decode(branch,rng.random(8));x['parallel']=count
            anchors.append(transfer(x,k))
    add(anchors,'coverage')
    lead,local=leaders()
    incumbent=next((r['design'] for r in h if r['feasible'] and r['objective']==best),lead)
    add([around(incumbent,architecture(incumbent),rng,.1)],'local')
    for radius,n in ((.21,48),(.055,47)):
        lead,local=leaders()
        centers=[]
        for k in range(6):
            if control=='Within':
                centers.extend([(local[k],k)]*4)
            elif control=='Local':
                centers.extend([(x,architecture(x)) for x in (incumbent,lead,incumbent,lead)])
            else:
                centers.extend([(x,k) for x in (local[k],incumbent,lead,local[k])])
        for i in range(n-24):
            x=lead if i%2 else incumbent
            centers.append((x,architecture(x)))
        probes=[around(x,k,rng,radius) for x,k in centers]
        v=add(probes,'probe')
        add([x for y,t in zip(probes,v) for x in levels(y,t[2],True)],'boundary')
    key=p.graph.space.key
    assert len(pts)==len({key(x) for x in pts})==406
    assert not {key(x) for x in pts}.intersection(key(r['design']) for r in h)
    return pts,np.asarray(scores),src

def propose_control(mode,rows,seed):
    seq=int(np.random.default_rng([seed,len(rows),1400]).integers(2**31))
    _,h,best,p=fit(rows,seq)
    pts,t,src=controlled_pool(p,h,best,seed,mode)
    i=int(ranking(t)[0]);x=pts[i]
    c.job(x,'validation')
    diagnostic=details(p,t,i,best)
    diagnostic.update(arm=mode,source=src[i],architecture=architecture(x),positive_MC=int((t[:,3]>0).sum()),
                      target_count=float(t[i,2]/(.35*unit(x['branch']))))
    return x,diagnostic
