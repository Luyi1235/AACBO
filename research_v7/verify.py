"""Dataset-level checks including an independent reconstruction of recorded decisions."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import pandas as pd
import numpy as np
from .check import verify,check

HERE = Path(__file__).resolve().parent
RESULTS = HERE/'results'


def files():
    for name in ('plan','pre-rename','sizing'):
        for line in (RESULTS/(name+'.sha256')).read_text().splitlines():
            digest,path = line.split()
            raw = (HERE.parent/path).read_bytes()
            if name=='pre-rename' and path.endswith('problems.py'):
                raw = raw.replace(b'from .menu import Menu',b'from .operator import Menu')
            check(sha256(raw).hexdigest()==digest)
    for f in (RESULTS/'raw').glob('*.zip'):
        with ZipFile(f) as z:
            check(z.testzip() is None)


def records():
    with ZipFile(RESULTS/'raw/validation.zip') as z:
        def read(name):
            with z.open(name+'.csv') as f:
                return pd.read_csv(f)
        for group,n,k in [('main',128,13),('stress',96,6),('bayes',32,7),
                          ('ritz',128,3),('sizing',120,6)]:
            df = read(group)
            steps = read(group+'_steps')
            idx = ['case','seed','policy']
            if group in ('main','stress','bayes'):
                idx += ['contrast','scale']
            check(len(df)==n*k and df.policy.nunique()==k and not df.duplicated(idx).any())
            count = steps.groupby(idx).step.max()
            table = df.set_index(idx)
            check(np.all(count.reindex(table.index)==table.tests))
            good = df.choice>=0 if 'choice' in df else df.x>=0
            check(np.all(df.charged==df.tests+2*good))
            if 'check' in df:
                check((df.loc[good,'check']<=df.loc[good,'cap']+1.e-8).all())
            if 'max_residual' in df:
                check((df.tests>=df.lower).all() and (df.tests<=df['rank']).all())
                check(df.max_residual.max()<1.e-8)
                check((steps.after<=steps.phi).all())
            if group=='sizing':
                check(np.all((df.x>=0)==np.isfinite(df.opt)))
                a = df[good]
                check((a.upper+1.e-6>=a.opt).all() and (a.lower-1.e-6<=a.opt).all())
                check((a.upper-a.lower<=a.tol*np.maximum(1.,a.upper)+1.e-10).all())
            if group=='ritz':
                check((steps.exact_width<=steps.ritz_width+1.e-8).all())
                check((df.exact_on_path<=df.tests).all())
            print(group,len(df),'policies x hosts')
        err = read('uncertainty')
        check(len(err)==1152 and err.groupby(['rho','eta']).size().min()==128)
        check(err[err.rho==0].certified.sum()==128)
    t = pd.read_csv(RESULTS/'oracle.csv')
    check(len(t)==100 and t.scaled_error.max()<1.e-6)
    check((t.orthogonal_lower<t.price-1.e-6).all())
    counts = verify(RESULTS/'raw/readings.npz')
    check(counts=={'main':128,'sizing':120})
    print('Independently checked decisions',counts)


if __name__=='__main__':
    files()
    records()
