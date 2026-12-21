"""Separate conditional prediction on the changed path from irrelevant easy points."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.structure import OUT, MODES, SHIFTS, split, fit, score


def run():
    rows = []
    for label in ("strong","left","narrow","wide"):
        b,center,width,_ = SHIFTS[label]
        for graph,records,idx,group,seed in split(label):
            def inside(d):
                return d["branch"]==b and abs(d["x"]-center)<=width+1e-12
            train = [records[i][1] for i in idx]
            seen = any(inside(d) for d in train)
            selected = [o for i,(d,o) in enumerate(records) if i not in idx and inside(d)]
            if not selected:
                continue
            x = np.array([[o["x"]] for o in selected])
            y = np.array([o["y"] for o in selected])
            scores = {}
            for mode in MODES:
                model = fit(graph,train,mode,seed).models["y"]
                mu,sd = model.predict(x,b)
                s = score(y,mu,np.sqrt(sd**2+graph.specs["y"].nugget))
                scores[mode] = [*s.mean(axis=0).tolist(),float((mu-y).mean())]
            rows.append(dict(label=label,group=group,seed=seed,seen=seen,count=len(y),scores=scores))
    result = {}
    for group in ("all","unseen","seen"):
        part = [r for r in rows if group=="all" or r["seen"]==(group=="seen")]
        scores = {m:np.mean([r["scores"][m] for r in part],axis=0).tolist() for m in MODES}
        result[group] = dict(n=len(part),scores=scores)
        print(group,len(part),{m:np.round(scores[m],4).tolist() for m in ("private","reserve","same","multi")})
    (OUT/"regions.json").write_text(json.dumps(dict(columns=["mae","coverage90","width90","moment_nlpd","bias"],
                                                   summary=result,folds=rows),allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
