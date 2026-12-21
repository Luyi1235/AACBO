"""Portable C10 redraw. Keep original figure files untouched."""
from pathlib import Path
import csv

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    root=Path(__file__).resolve().parent
    def load(name):
        with (root/(name+".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    plt.rcParams.update({"font.family":"DejaVu Sans", "lines.linewidth":1.8,"legend.frameon":False,"font.size":10})
    curves,blocks,forecast=map(load,["curves","by_seed","forecast_audit"])
    ink,green,_,orange,red=("#264653","#2A9D8F","#E9C46A","#F4A261","#E76F51")
    fig,axs=plt.subplots(2,2,figsize=(11.7,7.8))
    fig.subplots_adjust(left=.082,right=.967,top=.83,bottom=.136,wspace=.25,hspace=.54)
    fig.text(.075,.944,"Electric Twin Otter   /   Mission energy and feasibility",fontsize=16,weight="bold")
    fig.text(.075,.897,"Experiment C     |     FLOPS Complex     |     10 paired seeds     |     12 shared initial designs + 36 selections per method",color="#465055")
    a,b,c,d=axs.flat
    for ax,title in zip(axs.flat,["(a)  Mean best feasible energy","(b)  Final energy by paired seed",
                                   "(c)  Feasible selections after initialization","(d)  Feasibility of AACBO selections"]):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#E7ECEB")
        ax.set_title(title,loc="left",pad=9,fontsize=11.6)
    names=["AACBO","Mixed BO","GA","Random"]
    for i,(m,col) in enumerate(zip(["AACBO","MixedBO","GA","Random"],[ink,green,orange,red])):
        series=[r for r in curves if r["method"]==m]
        y=[float(r["mean"]) for r in series]
        a.step(range(12,49),y,where="post",color=col,ls=["-","--","-.",":"][i],label=names[i])
        a.text(48.5,y[-1],f"{y[-1]:.2f}",color=col,va="center",fontsize=9.2,weight="bold")
        group=[r for r in blocks if r["method"]==m]
        v=np.array([int(r["active_ok"]) for r in group])/36*100
        c.bar(i,v.mean(),.57,color=col,alpha=.5)
        c.scatter(i+np.linspace(-.15,.15,len(v)),v,s=19,color=col,ec="white",lw=.45,zorder=3)
        c.text(i, min(105,v.max()+4),f"{v.mean():.1f}%",ha="center",fontsize=9.2,weight="bold")
        if i<2:
            b.plot(np.arange(10),[float(r["J_48"]) for r in group],ls="none",marker="os"[i],color=col,ms=6,label=names[i])
    a.set(xlabel="Cumulative MDA evaluations",ylabel="Energy (kWh)",xlim=(12,53),ylim=(70,76.8),xticks=range(12,49,6))
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.225),fontsize=8.9,ncol=4,handlelength=1.75,columnspacing=1)
    for i in range(10):
        b.plot([i,i],[line.get_ydata()[i] for line in b.lines[:2]],color="#AEB8BC",lw=1.3,zorder=1)
    b.set(xlabel="Seed ID (thousands)",ylabel="Energy (kWh)",ylim=(69.85,74.55))
    b.set_xticks(range(10),range(713,723))
    b.legend(loc="upper right",ncol=2,fontsize=9)
    c.set(ylim=(0,114),ylabel="Feasible selections (%)")
    c.set_xticks(range(4),names)
    fc=[r for r in forecast if r["method"]=="AACBO"]
    def total(k):
        return sum(float(r[k]) for r in fc)
    low=total("low_n")
    for i,(col,title,vals) in enumerate([(ink,"Predicted",[total("low_expected"),36*total("p_feasible")-total("low_expected")]),
                                          (green,"Observed",[total("low_feasible"),total("low_feasible")*-1+36*total("feasible")])]):
        y=np.array(vals)/[low,360-low]*100
        xs=np.array([0,1])+.31*(i-.5)
        d.bar(xs,y,width=.285,label=title,color=col)
        for x,v in zip(xs,y):
            d.text(x,v+2.5,f"{v:.1f}%",ha="center",fontsize=9.2)
    d.set(ylim=(0,105),ylabel="Feasibility (%)",xlabel="Predicted mean minimum SOC")
    d.set_xticks([0,1],[f"Below 65% (n = {int(low)})",f"At least 65% (n = {int(360-low)})"])
    d.legend(loc="upper left")
    fig.text(.075,.024,"(b) Each line connects two results for one seed.    (c) Dots show individual seeds.    (d) Groups are based on predictions made before the MDA.",color="#465055",fontsize=9.3)
    for ext in ("png", "pdf"):
        fig.savefig(Path.cwd() / ("C10-redrawn." + ext), dpi=220, bbox_inches="tight")
    plt.close(fig)
