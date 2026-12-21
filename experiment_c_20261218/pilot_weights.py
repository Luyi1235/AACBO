"""Weight-only checks. Executed by a pinned native interpreter, never calls mission.evaluate."""
import csv
import math
from .space_plan import design
from .wing_run import ROOT

DEST = ROOT/"results/experiment_c_pilot9"


def check():
    from .space_mda import ref, configure_wing, deepcopy
    from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import wing_planform
    from RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Conventional.General_Aviation.FLOPS.compute_wing_weight import compute_wing_weight
    from RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Conventional.General_Aviation.Raymer.compute_main_wing_weight import compute_main_wing_weight
    from RCAIDE.Framework.Core import Units
    v = ref.vehicle_setup("lithium_ion_nmc",None)
    settings = ref.analyses_setup(ref.configs_setup(v)).base.weights.settings
    original = v.wings.main_wing
    rows = []
    for j in design():
        if j["stage"]!="shape" or j["chem"]!="nmc":
            continue
        v.wings.main_wing = deepcopy(original)
        configure_wing(v,j)
        w = v.wings.main_wing
        wing_planform(w)
        def flops(model,n=50):
            return float(compute_wing_weight(v,w,0.,model,settings,1,n))
        assert compute_main_wing_weight(w,v,0.)==0
        # Set the dimensionless fuel multiplier to unity (AeroSandbox no-fuel convention).
        raymer = compute_main_wing_weight(w,v,Units.lbs)
        # Relative Torenbeek Eq. 8-12 only: suspended mass, load, gear and design gross fixed.
        b = math.hypot(w.spans.projected,.5*(w.chords.root-w.chords.tip))
        ratio = b**.75*(1+math.sqrt(1.905/b))*(b*w.areas.reference/(w.thickness_to_chord*w.chords.root))**.30
        if not rows:
            base = ratio
        rows.append(dict(case=j["case"],simple_kg=flops("Simple"),complex_kg=flops("Complex"),
                         complex_500_kg=flops("Complex",500),raymer_dry_kg=float(raymer),
                         torenbeek_relative=ratio/base))
    for r in rows:
        print(r["case"],*[round(x,4) for x in list(r.values())[1:]])
        assert all(math.isfinite(x) and x>0 for x in list(r.values())[1:])
    DEST.mkdir(exist_ok=True)
    with (DEST/"weights.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    import os
    assert os.environ.get("AACBO_CPU_MASK")
    check()
