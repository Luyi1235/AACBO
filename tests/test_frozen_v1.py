import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.aacbo_v1 import ROUTES, FRACTION, aircraft_graph, designs, optimizer
from examples.otter import parameters, problem
from examples.trend_otter import trend_graph
from examples.residual_otter import residual_graph
from examples.layer2_otter import fixed_terminal_pair
from experiments.compact_preflight import proposed
from experiments.route_transfer_v015 import scaled_graph
from aacbo.optimizer import signature


class Frozen(unittest.TestCase):
    def test_inputs_only(self):
        rows = [parameters(x, km) for km in ROUTES for x in designs()]
        self.assertEqual(rows, list(proposed()))
        self.assertEqual(len({tuple(x.values()) for x in rows}), 320)
        self.assertTrue(all(x['distance'] > 0 for x in rows))

    def test_development_reference(self):
        domain = ((("nmc", (125, 140, 160, 180)), ("lfp", (180, 200, 225, 245))),
                  (57., 62., 67.), (2., 3.))
        graph = aircraft_graph(102, domain)
        ref = trend_graph(problem('private', grid=True), 102, basis='free')
        ref = residual_graph(ref, structure='fallback', scale=FRACTION)
        ref = fixed_terminal_pair(scaled_graph(ref, designs(domain)))
        cfg = optimizer(96, 6100).cfg
        self.assertEqual(signature(graph, cfg, 'test'), signature(ref, cfg, 'test'))
        pair = graph.specs['terminal'].effects
        self.assertEqual(pair.prior, (.5, .5))
        self.assertFalse(pair.update)
        self.assertEqual([o.residual_share for o in pair.options], [1., 0.])
        self.assertTrue(graph.specs['gap'].effects.update)

    def test_synthetic_resume(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'checkpoint.json'
            opt = optimizer(96, 6100, path)
            for i in range(5):
                req = opt.ask()
                self.assertEqual(req['detail']['candidates'], 80-i)
                if i == 0:
                    opt.tell(i, status='failed', reason='synthetic')
                else:
                    opt.tell(i, values=dict(terminal=60.+i, gap=.5, soc_delta=0., throttle_excess=-.1))
            self.assertEqual(opt.ask(), optimizer(96, 6100, path).ask())
            with self.assertRaises(ValueError):
                optimizer(103, 6100, path)
