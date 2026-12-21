"""Aggregate equal-sized, paired groups of splits, not independent MDA replicates."""
import json
import numpy as np
from experiments.structure import OUT


def summarize(rows):
    scores = [r["scores"] for r in rows]
    result = {}
    for mode in scores[0]:
        result[mode] = {}
        for node in scores[0][mode]:
            values = np.asarray([s[mode][node] for s in scores])
            if node=="brier":
                result[mode][node] = float(values.mean())
                continue
            ref = np.asarray([s["private"][node][0] for s in scores])
            d = values[:,0]-ref
            result[mode][node] = dict(zip(("mae","coverage90","width90","moment_nlpd"),
                                           values.mean(axis=0).tolist()))
            result[mode][node]["win_tie_loss_vs_private"] = [
                int((d < -1e-10).sum()), int((abs(d)<=1e-10).sum()), int((d>1e-10).sum())]
    return result


def run():
    folds = json.loads((OUT/"folds.json").read_text(encoding="utf-8"))
    groups = {}
    for r in folds:
        label = r["label"]
        if label.isdigit():
            family = "pack" if r["group"]=="pack" else "air"
            names = {family, family+"_"+label, "air_"+r["group"]}
        else:
            names = {label, label+"_"+r["group"]}
            if label in ("strong","left","narrow","wide"):
                names.update(("shift","shift_"+r["group"]))
        for name in names:
            groups.setdefault(name,[]).append(r)
    summary = {name:summarize(rows) for name,rows in groups.items()}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    for name in ("common","offset","shift","adverse","air","pack"):
        print(name)
        for mode,s in summary[name].items():
            if "y" in s:
                print(mode,*[round(s["y"][k],4) for k in ("mae","coverage90","moment_nlpd")])
            else:
                print(mode,*[round(s[k]["mae"],6) for k in ("terminal","gap","soc_delta","energy","reserve")],
                      round(s["energy"]["coverage90"],3),round(s["brier"],5))


if __name__=="__main__":
    run()
