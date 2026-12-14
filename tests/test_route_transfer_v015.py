import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments import mechanism_v013 as synth
from experiments import model_ablation_v014 as previous
from experiments import route_transfer_v015 as v


class TestRouteTransferV015(unittest.TestCase):
    def test_design_only_scale_reproduces_v014(self):
        graph=synth.graphs()["trend_pair"]
        a=v.scale_rule(graph,synth.grid())
        b=previous.prior_spec()
        self.assertEqual(a["parents"],b["parents"])
        for k in ("raw","scaled","spans","residual_sd"):
            np.testing.assert_allclose(a[k],b[k],rtol=1e-12,atol=1e-12)
        self.assertEqual(a["scaled"][0],a["raw"][0])

    def test_matched_controls_change_only_terminal(self):
        base=synth.graphs()
        points=synth.grid()
        pair=base["trend_pair"]
        graphs=v.build_graphs(pair,base["shared_cv"],base["private_cv"],points)
        for name,labels in (("scaled_pair",("shared","residual")),
                            ("scaled_terminal_shared",("shared",)),
                            ("scaled_terminal_private",("private",))):
            g=graphs[name]
            f=g.specs["terminal"].effects
            self.assertEqual(f.names,labels)
            self.assertEqual(f.options[0].sd,tuple(v.scale_rule(pair,points)["scaled"]))
            self.assertEqual(g.specs["terminal"].nugget,pair.specs["terminal"].nugget)
            for k in pair.specs.keys()-{"terminal"}:
                self.assertEqual(g.specs[k],pair.specs[k])

    def test_paired_checkpoint_and_summary(self):
        base,pts,bank,lookup,obs,valid=synth.data("climb_power")
        gs=synth.graphs()
        pair=gs["trend_pair"]
        graphs=v.build_graphs(pair,gs["shared_cv"],gs["private_cv"],pts)
        seed=3100
        reference={m:v.replay(gs["four_hypothesis" if m=="guard_cv" else m],
                              pts,bank,lookup,obs,valid,seed) for m in v.old.MODES}
        info=(base,pts,bank,lookup,obs,valid,pair,graphs,.013)
        with TemporaryDirectory() as tmp, patch.object(v,"route_data",return_value=info), \
                patch.object(v,"baseline",return_value=reference):
            root=Path(tmp)
            self.assertEqual(v.block((root,97,seed)),(97,seed))
            path=root/"97"/f"{seed}.json"
            stamp=path.stat().st_mtime_ns
            self.assertEqual(v.block((root,97,seed)),(97,seed))
            self.assertEqual(path.stat().st_mtime_ns,stamp)
            out=v.summarize(root,(97,),(seed,))
            self.assertEqual(out["new_trajectories"],5)
            self.assertEqual(out["replications"],1)
            self.assertEqual(set(out["methods"]),set(v.MODES))
            row=v.read(path)
            row["runs"]["scaled_pair"]["ids"][-1]=len(pts)
            with self.assertRaises(ValueError):
                v.validate(row,97,seed,pts,valid,graphs,.013,reference)


if __name__=="__main__":
    unittest.main()
