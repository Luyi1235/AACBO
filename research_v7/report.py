"""Aggregate paired validation, archive traces and draw two data figures."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import sys
import numpy as np
import pandas as pd

def pack(path,files):
    with ZipFile(path,'w') as z:
        for f in files:
            info = ZipInfo(f.name)
            info.compress_type = ZIP_DEFLATED
            z.writestr(info,f.read_bytes())


def aggregate(root):
    raw = root/'raw'
    def read(name):
        with ZipFile(raw/'validation.zip') as z, z.open(name+'.csv') as file:
            return pd.read_csv(file)
    paired,cases,blocks = [],[],{}
    for name,method in [('main','point'),('bayes','joint'),('stress','point'),('ritz','point'),('sizing','adverse')]:
        d = read(name)
        blocks[name] = d
        index = ['seed','case']+(['scale','contrast'] if name=='stress' else [])
        a = d.pivot(index=index,columns='policy',values='tests')
        assert not a.isna().any().any()
        for var in a:
            f = d[d.policy==var]
            gap = a[var]-a[method]
            g = gap.groupby('seed').mean().values
            v = np.random.default_rng(771).choice(g,(10000,len(g)),replace=True).mean(axis=1)
            l,u = np.quantile(v,[.025,.975])
            paired.append(dict(study=name,reference=method,other=var,n=len(f),tests=f.tests.mean(),
                              charged=f.charged.mean(),saved=gap.mean(),lo=l,hi=u,
                              wins=(gap>0).sum(),ties=(gap==0).sum(),losses=(gap<0).sum()))
            for case,group in f.groupby('case'):
                cases.append(dict(study=name,policy=var,case=case,tests=group.tests.mean(),
                                  charged=group.charged.mean(),n=len(group)))
    def write(d,tag):
        d.to_csv(root/(tag+'.csv'),index=False,float_format='%.9g')
    pairs = pd.DataFrame(paired)
    write(pairs,'paired')
    write(pd.DataFrame(cases),'by_case')
    noise = read('uncertainty').groupby(['rho','eta']).certified.agg(['size','sum']).reset_index()
    write(noise,'uncertainty')
    x = blocks['main']
    write(x.groupby(['policy',x.feasible>0]).agg(n=('tests','size'),tests=('tests','mean'),
          charged=('charged','mean'),planner_s=('plan_s','mean'),FE_s=('solve_s','mean'),
          independent_s=('check_s','mean')).reset_index(),'cost')
    pilot = []
    with ZipFile(raw/'development.zip') as z:
        for name in ('pilot','pilot2','coupled','trial'):
            with z.open(name+'.csv') as f:
                a = pd.read_csv(f)
            col = 'tests' if name=='trial' else 'step'
            stats = a.groupby(['case','seed','policy'])[col].max().groupby('policy').mean()
            for key,val in stats.items():
                pilot.append(dict(study=name,policy=key,tests=val))
    write(pd.DataFrame(pilot),'development')
    return pairs,blocks,read('sizing_steps'),noise


def figures(root):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from .truss import geometry,public
    pairs,blocks,traces,noise = aggregate(root)
    ink,blue,teal,muted,rust = '#132c45','#3165ad','#008779','#597085','#ba542c'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
        'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':'#bccdd7',
        'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
        'axes.titlelocation':'left','axes.titlepad':12,'axes.titlesize':12,'axes.axisbelow':True})
    fig,ax = plt.subplots(1,3,figsize=(13,3.95),layout='constrained')
    for a,name,labels,title in [(ax[0],'main',['fixed','width','upper','point_grid','point'],'A   Discrete supports  ·  128 hosts'),
           (ax[1],'ritz',['ritz','upper','point'],'B   Independent check  ·  128 hosts')]:
        desc = dict(fixed='First axis',width='Widest range',upper='Worst load',point_grid='8 angles',
                    point='Joint sweep',ritz='Galerkin bounds')
        t = pairs[pairs.study==name].set_index('other').loc[labels]
        y = np.arange(len(labels))
        a.barh(y,t.charged,color='#e0e9ee',height=.53)
        a.barh(y,t.tests,color=[teal if i=='point' else blue for i in labels],height=.53)
        for k,r in enumerate(t.itertuples()):
            a.text(r.charged+.08,k,f'{r.tests:.2f}',va='center',fontsize=10)
        a.set(yticks=y,yticklabels=[desc[i] for i in labels],xlim=(0,t.charged.max()+1.1),
              xlabel='Mean single-load tests')
        a.invert_yaxis()
        a.set_title(title)
        a.grid(axis='x',color='#e4ebef')
    a = ax[2]
    a.set_title('C   Decisions retained  ·  128 hosts')
    for p,color,label in [(noise.eta==0,teal,'Reading error'),(noise.eta==noise.rho,rust,'Error + drift')]:
        b = noise[p & (noise.rho>0)]
        a.semilogx(b.rho,b['sum'],marker='o',color=color,lw=2,label=label)
        for x,y in zip(b.rho,b['sum']):
            if x>1.e-5 or color==teal:
                a.annotate(str(y),(x,y),xytext=(0,6 if color==teal else -15),
                           textcoords='offset points',ha='center',color=color,fontsize=9)
    a.set(ylim=(0,144),xlim=(6.e-6,.018),ylabel='Certified decisions',xlabel='Relative error bound')
    a.grid(axis='y',color='#e4ebef')
    a.legend(frameon=False,loc='lower left',fontsize=9)
    fig.savefig(root/'evidence.png',dpi=175)
    plt.close(fig)
    z = blocks['sizing']
    g = z.query("case=='truss' and policy=='adverse' and seed==610000").iloc[0]
    t = traces.query("case=='truss' and policy=='adverse' and seed==610000")
    fig,ax = plt.subplots(2,2,figsize=(11.7,6.2),layout='constrained',
                         gridspec_kw={'height_ratios':[.85,1.4]})
    grid = ax[0,0].get_gridspec()
    for a in ax[0]:
        a.remove()
    a = fig.add_subplot(grid[0,:])
    pts,edges = geometry(30)
    seg = [[pts[i],pts[j]] for i,j,_ in edges]
    a.add_collection(LineCollection(seg,linewidths=[1.6*w for i,j,w in edges],colors=ink))
    a.plot([0,0],[-.12,1.13],lw=5,color=ink)
    a.scatter(pts[2:31:2,0],np.zeros(15),c=blue,s=22,zorder=4)
    for i,k in zip(public(30)[1][int(g.x)],(g.k1,g.k2)):
        x = pts[2*i+2,0]
        y = -.48
        a.plot([x,x],[0,y],lw=4,color=teal)
        a.plot([x-.12,x+.12],[y,y],lw=2,color=teal)
        a.scatter([x],[0],s=48,c=teal,zorder=6)
        a.text(x,y-.1,f'Pad {i+1}     k = {k:.4f}',ha='center',va='top',color=teal,fontweight='bold')
    a.set(xlim=(-.12,6.3),ylim=(-.93,1.25))
    a.set_title('A   Cantilever retrofit     /     30 bays, 15 mounting pads, 105 pairs, two continuous stiffnesses')
    a.axis('off')
    a = ax[1,0]
    l,u = np.r_[t.lower,g.lower],np.r_[t.upper,g.upper]
    k = np.arange(5)
    a.fill_between(k,l,u,color='#dcebef')
    a.plot(k,l,'o-',lw=1.7,color=blue,label='Lower bound')
    a.plot(k,u,'o-',lw=1.7,color=teal,label='Feasible upper bound')
    a.axhline(g.opt,color=rust,lw=1.2,ls='--',label='Full-model audit')
    a.set(xticks=k,xlabel='Paid tests',ylabel='Normalized material cost',ylim=(0,168))
    a.set_title('B   Certified interval     /     truss 610000')
    a.text(3.95,118,f'[{g.lower:.4f}, {g.upper:.4f}]',ha='right',color=ink,fontsize=10)
    a.legend(loc='lower right',frameon=False,fontsize=9)
    a = ax[1,1]
    s = z[z.policy=='adverse'].groupby('case')[['rank','tests','charged']].mean()
    y = np.arange(5)
    a.barh(y,s['rank'],height=.6,color='#e0e9ee',label='Full response basis')
    a.barh(y,s.charged,height=.6,color=blue,label='With final checks')
    a.barh(y,s.tests,height=.6,color=teal,label='Decision')
    for i,r in enumerate(s.itertuples()):
        a.text(r.tests-.17,i,f'{r.tests:.2f}',ha='right',va='center',color='white',fontsize=9)
    a.set(yticks=y,yticklabels=['Plate A','Plate B','Shear A','Shear B','Truss'],xlim=(0,16),
          xlabel='Mean single-load tests')
    a.invert_yaxis()
    a.set_title('C   Continuous sizing     /     120 hosts')
    a.legend(loc='upper right',frameon=False,fontsize=8)
    fig.savefig(root/'truss.png',dpi=175)
    plt.close(fig)


if __name__=='__main__':
    root = Path(__file__).parent/'results'
    if len(sys.argv)>1:
        folder = Path(sys.argv[1])
        pack(root/'raw/validation.zip',sorted(folder.glob('*.csv')))
        pack(root/'raw/development.zip',[folder.parent/(tag+'.csv') for tag in
             ('pilot','pilot2','coupled','trial','trial_steps')])
    figures(root)
