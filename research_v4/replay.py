"""Independent replay of the streamlined, no-slope method against all aircraft logs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from . import analysis
from .bundle import unpack
from .shadow import problem
from .simple import propose


def replay(rows):
    a=rows[0]
    s=int(a['seed'])
    init,pool,mission=problem('third',a['case'],a['km'],a['height'],s)
    history=list(init)
    left=list(range(len(pool)))
    n=0
    for r in rows:
        k,info=propose(history,[pool[i]['design'] for i in left],mission,s+int(r['step']))
        idx=left.pop(k)
        truth=pool[idx]
        share=info[truth['design']['branch']]['share']
        if idx!=int(r['index']) or int(share)!=int(r['weight']):
            raise ValueError((s,r['step'],idx,r['index']))
        history.append(truth)
        n+=1
    return n


if __name__=='__main__':
    with TemporaryDirectory() as tmp,ProcessPoolExecutor(int(sys.argv[1])) as executor:
        root=Path(tmp)
        unpack(root)
        rows=[r for r in analysis.read(root/'minimal.csv')
              if r['model']=='BinarySplit' and r['km']!='truss']
        g=analysis.groups(rows,'seed','case','km')
        n=sum(executor.map(replay,g.values()))
        if n!=1020:
            raise ValueError(n)
        print(n,'aircraft actions and selected-branch sharing flags matched')
