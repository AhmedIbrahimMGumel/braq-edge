"""Seed-level and image-level statistics (pure numpy/scipy; no torch needed)."""
from __future__ import annotations
import math
import numpy as np
from scipy import stats


def holm(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float); n = len(p); order = np.argsort(p); out = np.empty(n); run = 0.0
    for rank, k in enumerate(order):
        run = max(run, (n - rank) * p[k]); out[k] = min(1.0, run)
    return out


def paired_seed_test(a, b, alpha=0.05):
    """Paired t-test over training/fine-tuning seeds. a, b: per-seed accuracies (percent), same seed order."""
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d)
    if n < 2:
        raise ValueError('need at least 2 seeds')
    mean, sd = d.mean(), d.std(ddof=1); se = sd / math.sqrt(n)
    if se == 0:
        t, p = (math.inf if mean != 0 else 0.0), (0.0 if mean != 0 else 1.0)
    else:
        t = mean / se; p = 2 * stats.t.sf(abs(t), n - 1)
    crit = stats.t.ppf(1 - alpha / 2, n - 1)
    return dict(n=n, mean=mean, sd=sd, ci_lo=mean - crit * se, ci_hi=mean + crit * se, p=p, seeds_favouring_a=int((d > 0).sum()))


def tost_equivalence(a, b, margin, alpha=0.05):
    """Two one-sided tests: is |mean(a-b)| < margin?  Returns the larger one-sided p (equivalence if p < alpha)."""
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d)
    mean, se = d.mean(), d.std(ddof=1) / math.sqrt(n)
    if se == 0:
        return dict(p=0.0 if abs(mean) < margin else 1.0, equivalent=abs(mean) < margin, margin=margin)
    p_lo = stats.t.sf((mean + margin) / se, n - 1)       # H0: mean <= -margin
    p_hi = stats.t.cdf((mean - margin) / se, n - 1)      # H0: mean >= +margin
    p = max(p_lo, p_hi)
    return dict(p=p, equivalent=p < alpha, margin=margin)


def cluster_bootstrap(correct_a, correct_b, n_boot=10000, seed=0, alpha=0.05):
    """Two-level bootstrap. correct_*: arrays [seeds, images] of 0/1 correctness on the SAME images.
    Resamples seeds and then images, so the interval reflects both training variability and test sampling."""
    ca, cb = np.asarray(correct_a, float), np.asarray(correct_b, float)
    assert ca.shape == cb.shape and ca.ndim == 2
    s, n = ca.shape; diff = (ca - cb) * 100.0; rng = np.random.default_rng(seed); vals = np.empty(n_boot)
    for i in range(n_boot):
        si = rng.integers(0, s, s); ii = rng.integers(0, n, n)
        vals[i] = diff[si].mean(0)[ii].mean()
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = float(min(1.0, 2 * min((vals <= 0).mean(), (vals >= 0).mean())))
    return dict(mean=float(diff.mean()), ci_lo=float(lo), ci_hi=float(hi), p=p)


def mcnemar_exact(correct_a, correct_b):
    """Exact McNemar test on one pair of per-image correctness vectors."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    if n10 + n01 == 0:
        return dict(a_only=0, b_only=0, p=1.0)
    return dict(a_only=n10, b_only=n01, p=float(stats.binomtest(n10, n10 + n01, 0.5).pvalue))


def minimum_detectable_effect(sd_diff, n_seeds, alpha=0.05, power=0.8):
    """Smallest true paired mean difference detectable with the given power (paired t, approximate)."""
    df = n_seeds - 1
    return float((stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)) * sd_diff / math.sqrt(n_seeds))


def variance_report(acc_by_config):
    """acc_by_config: {name: per-seed accuracies}. Returns {name: dict(mean, sd, min, max, n)}."""
    return {k: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else float('nan'),
                    min=float(np.min(v)), max=float(np.max(v)), n=len(v)) for k, v in acc_by_config.items()}
