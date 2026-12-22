"""Check evidence, charged actions and summaries against the original archives."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .bundle import index
from .report import load, tables
from .replay import C_SEEDS, repeated, load as pool
from .support import SEEDS
from .physics import audit, summary, closure
from research_v2.report import export


def check(root):
    if not __debug__:
        raise RuntimeError('Run without -O')
    assert json.loads((root/'index.json').read_bytes()) == index(root)
    for p in root.glob('*.sha256'):
        digest, path = p.read_text().strip().split()
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
    c = load(root, 'support')
    assert len(c) == 3*len(SEEDS)*11 and not c.screened_winner.any()
    assert set(c['mode']) == {'normal', 'weak', 'null'}
    assert set(c.seed) == set(SEEDS)
    assert not c.duplicated(['mode', 'seed', 'policy']).any()
    assert c.groupby(['mode', 'seed']).size().eq(11).all()
    assert np.allclose(c.value, (c.repeat1+c.repeat2)/2)
    assert c[c['mode']=='null'].query("policy in ['Joint','Ordinary','Gauge','Hidden']").groupby(
        'seed').value.std().max() < 1e-12
    stress = load(root, 'calibration')
    assert len(stress) == 25*len(SEEDS)
    guard = stress[(stress.policy=='interval') & (abs(stress.angle) <= 15)]
    assert len(guard) == 4*len(SEEDS) and not guard.harm.any()
    anchors = c[(c['mode']=='normal') & (c.policy=='Joint')]
    assert len(stress.merge(anchors, on=['x','h','seed'])) == len(stress)
    repeated_set = repeated()
    pools = {(s,k):pool(s,g) for s in C_SEEDS for k,g in [('random',None), ('repeat',repeated_set)]}
    staged = load(root, 'staged')
    timings = load(root, 'timings')
    verification = load(root, 'screen')
    assert len(staged) == 20 and len(timings) == 40
    assert len(verification) == verification.drop_duplicates(['seed','pool']).retained.sum()
    assert set(staged.seed) == set(C_SEEDS)
    assert set(timings.method) == {'full', 'filtered'}
    for name, raw, cases in [('replay','actions',60), ('refitted','refit_actions',20)]:
        tab, moves = load(root, raw), load(root, name)
        assert len(moves) == cases*8
        by = ['seed','pool','k','noise']
        grouped = moves.groupby(by)
        assert grouped.ngroups == cases
        assert not moves.duplicated(by+['policy']).any()
        assert not tab.duplicated(by+['x']).any()
        for key, group in tab.groupby(by):
            seed, kind, k, noise = key
            hist, candidates = pools[seed,kind]
            assert list(group.x) == list(range(len(candidates)))
            assert list(group.source) == [src for src, _ in candidates]
            m = grouped.get_group(key).set_index('policy')
            assert len(m) == 8
            for col in ('base','AP','A','P','proposal'):
                assert m.loc[col,'x'] == int(group.loc[group[col].idxmax(),'x'])
            assert m.loc['base','x'] == m.loc['Hidden','x']
            assert m.loc['Info','x'] == group.loc[(group.AP-group.base).idxmax(),'x']
            best = min(d['row']['objective'] for d in hist if d['row']['feasible'])
            def settle(ids):
                obs = [candidates[i][1]['row'] for i in ids]
                return min([best]+[v['objective'] for v in obs if v['feasible']])
            optimum = settle(range(len(candidates)))
            for r in m.itertuples():
                assert r.x != r.y and candidates[r.x][0] == r.source and candidates[r.y][0] == r.target
                assert r.failures == sum(candidates[i][1]['row']['status']!='complete' for i in [r.x,r.y])
                np.testing.assert_allclose([best, settle([r.x,r.y]), optimum, r.last-optimum],
                                           [r.initial, r.last, r.optimum, r.gap], atol=1e-10, rtol=0.)
            if k == 40 and noise == 'excitation':
                x = m.loc['AP','x']
                for df in (staged, timings, verification):
                    match = df[(df.seed==seed) & (df.pool==kind)]
                    assert len(match)
                    if df is verification:
                        assert (match.selected == x).all() and (match.numerical == x).all()
                        assert set(match.x) == set(group.x[group.upper+1e-10 >= group.lower.max()])
                    else:
                        assert (match.x == x).all()
    with TemporaryDirectory() as temp:
        d = Path(temp)
        tables(root, d)
        items = audit()
        export(d, 'transfer', items)
        export(d, 'physics', list(summary(items)))
        export(d, 'closure', list(closure()))
        for p in d.glob('*.csv'):
            assert p.read_bytes() == (root/p.name).read_bytes(), p.name
    print('Verified all CSV digests, 640 two-action replays, 8448 controlled policy rows,',
          '6400 calibration rows, summaries and matched flight transfers.')


if __name__ == '__main__':
    check(Path(__file__).resolve().parent/'results')
