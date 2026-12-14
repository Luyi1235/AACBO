import unittest

import numpy as np

from experiments import mechanism_v013 as synth
from experiments import scale_sweep_v016 as v


class TestScaleSweepV016(unittest.TestCase):
    def test_factor_changes_only_dh_sd(self):
        base=synth.graphs()["trend_pair"]
        raw=base.specs["terminal"].effects.options[0].sd
        pair=v.factor_graph(base,4.,"pair")
        shared=v.factor_graph(base,4.,"shared")
        self.assertEqual(pair.specs["terminal"].effects.names,("shared","residual"))
        self.assertEqual(shared.specs["terminal"].effects.names,("shared",))
        expected=list(raw)
        expected[3]=raw[3]*4
        self.assertEqual(pair.specs["terminal"].effects.options[0].sd,tuple(expected))
        self.assertEqual(shared.specs["terminal"].effects.options[0].sd,tuple(expected))
        for i in (0,1,2,4):
            self.assertEqual(expected[i],raw[i])
        for name in base.specs.keys()-{"terminal"}:
            self.assertEqual(pair.specs[name],base.specs[name])
            self.assertEqual(shared.specs[name],base.specs[name])

    def test_replay_and_pair_validation(self):
        base,points,bank,lookup,obs,valid=synth.data("climb_power")
        graph=v.factor_graph(synth.graphs()["trend_pair"],8.,"pair")
        run=v.replay(graph,points,bank,lookup,obs,valid,3100)
        self.assertEqual(len(run["ids"]),12)
        self.assertEqual(len(set(run["ids"])),12)
        self.assertEqual(len(run["terminal_weights"]),8)
        self.assertEqual(set(run["terminal_weights"][0]),{"shared","residual"})
        v.validate_run(run,graph,points,valid,run["ids"][:4])

    def test_invalid_factors_rejected(self):
        base=synth.graphs()["trend_pair"]
        for factor in (0.,-1.,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                v.factor_graph(base,factor,"pair")
        with self.assertRaises(ValueError):
            v.factor_graph(base,2.,"private")


if __name__=="__main__":
    unittest.main()
