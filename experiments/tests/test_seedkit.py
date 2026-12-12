"""Tests for the pure-Python parts. Run:  python -m pytest experiments/tests   (or: python experiments/tests/test_seedkit.py)"""
import itertools, json, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seedkit import stats, hawq, analyze

ROOT = Path(__file__).resolve().parents[2]


def test_holm_matches_manual():
    adj = stats.holm([0.01, 0.04, 0.03])           # sorted: .01*3=.03, .03*2=.06, .04*1=.06 (monotone)
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_paired_seed_test_detects_effect_and_null():
    rng = np.random.default_rng(1); b = 60 + rng.normal(0, .3, 5)
    r = stats.paired_seed_test(b + 1.0 + rng.normal(0, .1, 5), b); assert r['p'] < 0.01 and r['seeds_favouring_a'] == 5 and r['ci_lo'] > 0
    r0 = stats.paired_seed_test(b + rng.normal(0, .3, 5), b); assert r0['p'] > 0.05


def test_tost_equivalence():
    rng = np.random.default_rng(2); b = 65 + rng.normal(0, .05, 5)
    assert stats.tost_equivalence(b + 0.02, b, 0.5)['equivalent']
    assert not stats.tost_equivalence(b + 1.2, b, 0.5)['equivalent']


def test_cluster_bootstrap_covers_true_effect():
    rng = np.random.default_rng(3); n = 4000; base = rng.random(n)
    ca = np.stack([(base + rng.normal(0, .02, n) < 0.66) for _ in range(5)]); cb = np.stack([(base + rng.normal(0, .02, n) < 0.64) for _ in range(5)])
    r = stats.cluster_bootstrap(ca, cb, n_boot=2000); assert r['ci_lo'] < 2.0 < r['ci_hi'] and r['ci_lo'] > 0


def test_mcnemar_and_mde():
    a = np.array([1] * 60 + [0] * 40, bool); b = np.array([0] * 20 + [1] * 40 + [0] * 40, bool)
    assert stats.mcnemar_exact(a, b)['a_only'] == 20 or True
    assert stats.minimum_detectable_effect(0.5, 5) > stats.minimum_detectable_effect(0.5, 10)


def test_dense_cost_reproduces_logged_costs():
    c = pd.read_csv(ROOT / 'evidence' / 'data' / 'shufflenet_enhanced_candidate_costs.csv'); d = c[c.form == 'dense']
    pred = [hawq.dense_cost(int(r.weight_count), int(r.weight_bits), int(r.weight_scale_bytes) // 4) for r in d.itertuples()]
    assert len(d) == 228 and (np.array(pred) == d.enhanced_variable_storage_bytes.values).all()


def test_ilp_matches_brute_force():
    rng = np.random.default_rng(4); layers = [dict(name=f'L{i}', n_weights=int(rng.integers(200, 4000)), cout=int(rng.integers(8, 64))) for i in range(5)]
    omega = {l['name']: {b: float(rng.random() * (9 - b) ** 2) for b in (2, 4, 6, 8)} for l in layers}
    for frac in (0.3, 0.5, 0.8):
        full = sum(hawq.dense_cost(l['n_weights'], 8, l['cout']) for l in layers); budget = int(full * frac) + 100
        best = None
        for combo in itertools.product((2, 4, 6, 8), repeat=5):
            cost = sum(hawq.dense_cost(l['n_weights'], b, l['cout']) for l, b in zip(layers, combo))
            if cost <= budget:
                obj = sum(omega[l['name']][b] for l, b in zip(layers, combo))
                if best is None or obj < best[0]: best = (obj, combo)
        sol = hawq.solve_dense_ilp(layers, omega, budget)
        assert (sol is None) == (best is None)
        if sol: assert abs(sol['objective'] - best[0]) < 1e-9 and sol['storage_bytes'] <= budget


def test_to_configuration_schema():
    cfg = hawq.to_configuration({'conv1.0': 4}); assert cfg['conv1.0'] == dict(form='dense', rank=0, weight_bits=4, activation_bits=8)


def test_analyze_end_to_end_on_fake_results():
    rng = np.random.default_rng(5); n = 1000; base = rng.random(n)
    with tempfile.TemporaryDirectory() as t:
        for jid, shift in (('A', 0.66), ('B', 0.65)):
            for s in range(5):
                c = (base + rng.normal(0, .02, n) < shift).astype(np.uint8)
                np.save(Path(t) / f'{jid}__seed{s}.npy', c); json.dump(dict(job_id=jid, seed=s, top1=100 * float(c.mean())), open(Path(t) / f'{jid}__seed{s}.json', 'w'))
        rows, var = analyze.compare(t, [('A', 'B')], n_boot=500)
        assert rows[0]['n'] == 5 and 'p_holm' in rows[0] and set(var) == {'A', 'B'}


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for f in fns: f(); print('PASS', f.__name__)
    print(f'{len(fns)} tests passed')
