"""Analyse a seed-study output directory (pure numpy/scipy): paired seed tests, equivalence tests, cluster bootstrap, variance report."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from .stats import holm, paired_seed_test, tost_equivalence, cluster_bootstrap, variance_report, minimum_detectable_effect


def load(out_dir):
    out = Path(out_dir); acc, cor = {}, {}
    for f in sorted(out.glob('*__seed*.json')):
        r = json.load(open(f)); jid, seed = r['job_id'], int(r['seed'])
        acc.setdefault(jid, {})[seed] = r['top1']; cor.setdefault(jid, {})[seed] = np.load(f.with_suffix('.npy')).astype(float)
    return acc, cor


def compare(out_dir, pairs, equivalence_margin=0.5, n_boot=10000):
    acc, cor = load(out_dir); rows = []
    for a, b in pairs:
        seeds = sorted(set(acc[a]) & set(acc[b]))
        A, B = [acc[a][s] for s in seeds], [acc[b][s] for s in seeds]
        r = paired_seed_test(A, B); r.update(pair=f'{a} - {b}', seeds=seeds)
        r['tost_equivalent_at_margin'] = tost_equivalence(A, B, equivalence_margin)['equivalent']; r['margin'] = equivalence_margin
        r['mde_80pct_power'] = minimum_detectable_effect(r['sd'], len(seeds))
        boot = cluster_bootstrap(np.stack([cor[a][s] for s in seeds]), np.stack([cor[b][s] for s in seeds]), n_boot=n_boot)
        r.update(boot_ci_lo=boot['ci_lo'], boot_ci_hi=boot['ci_hi'], boot_p=boot['p']); rows.append(r)
    adj = holm([r['p'] for r in rows])
    for r, p in zip(rows, adj): r['p_holm'] = float(p)
    return rows, variance_report({k: [v[s] for s in sorted(v)] for k, v in acc.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('out_dir'); ap.add_argument('--pair', action='append', default=[], help='A:B (job ids)')
    ap.add_argument('--margin', type=float, default=0.5); ap.add_argument('--boot', type=int, default=10000); a = ap.parse_args(argv)
    rows, var = compare(a.out_dir, [tuple(p.split(':')) for p in a.pair], a.margin, a.boot)
    json.dump(dict(comparisons=rows, per_config_variance=var), open(Path(a.out_dir) / 'seed_study_summary.json', 'w'), indent=1)
    for r in rows: print(f"{r['pair']:55s} mean={r['mean']:+.2f} CI[{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}] p={r['p']:.3f} holm={r['p_holm']:.3f} equiv={r['tost_equivalent_at_margin']} bootCI[{r['boot_ci_lo']:+.2f},{r['boot_ci_hi']:+.2f}]")


if __name__ == '__main__':
    main()
