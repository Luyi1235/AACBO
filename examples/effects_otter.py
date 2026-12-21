"""Physical features for an electric commuter. All coefficients are in response units."""
from aacbo import Effects, Graph, Known, Learned


def effects_graph(base, km, mode="terms", *, stress=True):
    if mode not in ("terms","within","all","grouped","no_shape","only_offset","only_loss"):
        raise ValueError(mode)

    def model(name, parents, scales, mean, sd, shared, residual, fraction, noise):
        upper = name in ("terminal","throttle_excess")
        if mode in ("within","all","grouped"):
            fraction = float(mode=="all" or mode=="grouped" and upper)
            shared = (fraction,)*len(sd)
        if (mode=="only_offset" and not upper) or (mode=="only_loss" and upper):
            fraction = float(upper)
            shared = (fraction,)*len(sd)
        if mode == "no_shape":
            mean = (mean[0],)+(0.,)*len(parents)
        effects = Effects(mean,sd,shared,fraction)
        return Learned(name,parents,scales,0.,residual,"effects",(noise/residual)**2,effects=effects)

    air = ("load","dv","curvature","interaction","dh")
    time = km/102.
    nodes = [
        Known("dv",("speed",),lambda v:(v-62)/5),
        Known("dh",("climb",),lambda h:(h-2.5)/.5),
        Known("curvature",("dv",),lambda v:v*v),
        Known("load",("mass",),lambda m:(((4127.804798157522+m)/5300)**2-1)/.1),
        Known("interaction",("load","dv"),lambda m,v:m*v),
        model("terminal",air,(2.,2.,4.,3.,5.),(79*time,5*time,-5*time,3*time,-1.5*time,.06),
              (5.,2.,3.,2.,1.,.12),(.9999,1.,1.,1.,1.,1.),.7,1.,.04),
        model("throttle_excess",air,(2.,2.,4.,3.,3.),(-.31,.005,.04,0.,0.,.005),
              (.1,.01,.03,.01,.005,.01),(1.,)*6,.01,1.,.001),
        Known("demand",("terminal",),lambda t:(t-80)/10),
        Known("storage",("capacity",),lambda c:(c-245)/40),
        Known("stress",("terminal","speed","parallel"),lambda t,v,p:t*t*v/(20*km*p)),
        model("gap",("stress","demand","storage","dv","dh"),(1.,2.,2.,2.,4.),
              (0.,.8,0.,.05,0.,.018),(.08,.7,.06,.08,.04,.02),(0.,0.,.25,0.,0.,.5),.035,0.,.006),
        Known("usage",("energy","capacity"),lambda e,c:(e/c-.35)/.05),
        model("soc_delta",("usage","dv","dh"),(2.,2.,3.),(.0005,0.,0.,0.),
              (.001,.00005,.00005,.00004),(0.,0.,0.,0.),.00004,0.,.000005),
    ]
    if not stress:
        nodes = [n for n in nodes if n.name not in ("stress","gap")]
        nodes.append(model("gap",("demand","storage","dv","dh"),(2.,2.,2.,4.),
                           (.8,.12,-.06,.04,.018),(.7,.12,.12,.1,.025),(0.,.5,0.,.25,.5),.07,0.,.008))
    paths = {b:[n for n in path if isinstance(n,Known)]+nodes for b,path in base.paths.items()}
    return Graph(base.space,paths,base.objective,base.constraints)
