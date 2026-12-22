"""Post hoc profile experiments on the original finite pools."""
from pathlib import Path
import sys
from .pools import tasks, experiment
from .flight import save


if __name__=='__main__':
    for suite in ('archive','synthetic'):
        runs = [experiment(t[:-1]+('P1',)) for t in tasks(suite) if t[-1]=='S1']
        save(Path(sys.argv[1])/(suite+'_profile.json'),runs)
        print(suite,len(runs))
