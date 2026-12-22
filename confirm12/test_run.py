import unittest,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from .analyze import replay,report
from .design import init,matrix,produce,ARMS,SEEDS,LABELS
from .worker import c
class Test(unittest.TestCase):
    def test_inputs(self):
        self.assertEqual(produce(),matrix())
        for xs in matrix().values():
            for k in [0,2,3]:
                for i in range(6*k,6*k+6,2):
                    a,b=xs[i:i+2]
                    self.assertAlmostEqual(a['parallel']*.048,b['parallel']*.030)
            self.assertTrue(all(c.job(x,'test')['grid']==[20,10] for x in xs))
        self.assertEqual(sorted(sum([init(m) for m in range(1,7)],[])),sorted(list(range(12))*3))
    def test_blind(self):
        seed=SEEDS[0]; x=pd.DataFrame(matrix()[str(seed)])
        y=pd.DataFrame(dict(status=['complete']*48,J=np.linspace(73,85,48),
                     feasible=[1]*48,kg=[5200.]*48,soc=[.7]*48,throttle=[.68]*48))
        s,p,b=replay(seed,x,y)
        self.assertEqual(len(s),6*4*len(ARMS))
        self.assertEqual(len(b),6*4)
        for item in s:
            assert item['index']-1 not in init(item['mask'])
        altered=y.copy()
        altered.loc[12:,'J']+=5.
        changed=replay(seed,x,altered)[1]
        self.assertEqual([v for v in p if v['N']==7],[v for v in changed if v['N']==7])
        y['status']='failed';y['feasible']=0
        y[['kg','soc','throttle','J']]=np.nan
        s,p,b=replay(seed,x,y)
        self.assertTrue(all(np.isnan(a['best']) for a in s))
        y['seed']=seed;y['index']=np.arange(1,49)
        with tempfile.TemporaryDirectory() as tmp:
            report(pd.DataFrame(s),pd.DataFrame(p),y,Path(tmp))
            self.assertTrue((pd.read_csv(Path(tmp)/'paired.csv').both_missing==6).all())
if __name__=='__main__':unittest.main()
