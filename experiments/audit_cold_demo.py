from experiments.launch_v010 import bind
bind('cold audit')
from experiments.cold_demo import ROOT,OUT,AIR,setup,METHODS
import json,hashlib,pandas as pd,numpy as np
m=json.loads((OUT/'manifest.json').read_text())
for f,h in m['sha'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
assert len(list(OUT.glob('block*.json')))==384
rows=[]
for t in m['tasks']:
 _,pts,bank,lookup,obs,v,_=setup(t);opt=min(v.values())
 for s in m['seeds']:
  file=f'block_{t}_{s}.json';b=json.loads((OUT/file).read_text());old=json.loads((OUT.parent/'v1_five'/file).read_text())['runs']
  assert (t,s,opt)==(b['task'],b['seed'],b['best']) and set(b['runs'])==set(METHODS)
  for name,r in b['runs'].items():
   ids=r['ids'];assert len(set(ids))==len(ids)==16 and ids[:4]==old['AACBO']['ids'][:4]
   assert r['values']==[v.get(i) for i in ids] and r['energy']==[obs[i]['energy'] for i in ids]
   hit=next((j for j,i in enumerate(ids,1) if v.get(i,np.inf)<=1.005*opt),17);best=np.inf
   for j,i in enumerate(ids,1):
    best=min(best,v.get(i,np.inf));rows.append(['air' if t in AIR else 'stress',str(t),s,name,j,i,obs[i]['energy'],int(i in v),best if best<np.inf else None,opt,(best-opt)*100/opt if best<np.inf else None,int(j>=hit),int(best<=opt+1e-8),hit])
d=pd.read_csv(OUT/'trajectories.csv');assert len(d)==49152
idx=['task','seed','method','step']
pd.testing.assert_frame_equal(d.set_index(idx).sort_index(),pd.DataFrame(rows,columns=d.columns).set_index(idx).sort_index(),check_dtype=False,rtol=1e-10,atol=1e-10)
f=d[d.step==16].copy();f['hit8']=f.first_hit<=8;f['hit4']=f.first_hit<=4;f['hit5']=f.first_hit==5
metrics=dict(n=('seed','size'),mean_T=('first_hit','mean'),init=('hit4','sum'),first_decision=('hit5','sum'),hits8=('hit8','sum'),hits16=('reached_target','sum'),exact16=('exact','sum'),gap16_pct=('gap_pct','mean'))
for keys,file in [(['suite','method'],'summary'),(['suite','task','method'],'tasks')]:
 a=f.groupby(keys).agg(**metrics);a.to_csv(OUT/(file+'.csv'));print(a.round(3).to_string() if file=='summary' else a.mean_T.unstack()[['AACBO','PhysicsShared','PhysicsResidual']].round(2).to_string())
d.groupby(['suite','method','step']).agg(attainment=('reached_target','mean'),exact_rate=('exact','mean'),feasible_n=('best_feasible_kWh','count'),conditional_mean_gap_pct=('gap_pct','mean')).to_csv(OUT/'curves.csv')
print(f[(f.method=='AACBO')&(f.first_hit>8)].task.value_counts());print(f[f.method=='AACBO'].groupby('suite').first_hit.max())

