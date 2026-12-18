"""Statistics, MASTER_PLAN §5.8–§5.9. Accuracies are in percent."""
import math

import numpy as np
from scipy import stats


def b_star(curve, fp32, thr=1.0):
    """Interpolated b*: smallest b with ā(b′) ≥ T for every b′ ≥ b (T = fp32 − thr), linearly
    interpolated from the bit below. Censored: "> b_max" never reached, "<= b_min" always met."""
    T, bs = fp32 - thr, sorted(curve)
    ok = [curve[b] >= T for b in bs]
    if not ok[-1]:
        return f"> {bs[-1]}"
    i = len(bs) - 1
    while i > 0 and ok[i - 1]:
        i -= 1
    if i == 0:
        return f"<= {bs[0]}"
    b0, b1 = bs[i - 1], bs[i]
    return b0 + (b1 - b0) * (T - curve[b0]) / (curve[b1] - curve[b0])


def bootstrap_ci(fn, seeds_data, n=10000, seed=0):
    """95 % percentile CI of fn over resampled seeds (rows). Censored values ("> 8") pass
    through as bounds."""
    x, rng = np.asarray(seeds_data), np.random.default_rng(seed)
    label, vals = {}, []
    for _ in range(n):
        v = fn(x[rng.integers(0, len(x), len(x))])
        if isinstance(v, str):
            v_num = math.inf if v.startswith(">") else -math.inf
            label[v_num] = v
            v = v_num
        vals.append(float(v))
    lo, hi = np.percentile(vals, [2.5, 97.5], method="inverted_cdf")
    back = lambda q: label[q] if math.isinf(q) else float(q)
    return back(lo), back(hi)


def wilcoxon_exact(d):
    """Exact two-sided Wilcoxon signed-rank p by enumerating all sign flips, with midranks for
    ties and zero differences dropped (scipy's method="exact" ignores ties). n ≤ 20."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    if len(d) > 20:
        raise ValueError("exact enumeration is for n ≤ 20")
    r = stats.rankdata(np.abs(d))
    signs = (np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1  # every sign pattern
    t = signs @ r
    e, t_obs = r.sum() / 2, r[d > 0].sum()
    return float(np.mean(np.abs(t - e) >= abs(t_obs - e) - 1e-12))


def paired(a, b):
    """Paired difference a − b: mean, 95 % t-CI and exact two-sided Wilcoxon signed-rank p."""
    d = np.asarray(a, float) - np.asarray(b, float)
    m, se = d.mean(), d.std(ddof=1) / math.sqrt(len(d))
    h = stats.t.ppf(0.975, len(d) - 1) * se
    p = wilcoxon_exact(d)
    return {"mean": float(m), "ci": (float(m - h), float(m + h)), "p_wilcoxon": float(p)}


def holm(p):
    p = np.asarray(p, float)
    o, m = np.argsort(p), len(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def tost(a, b, margin=1.0):
    """Paired TOST p-value for |mean(a − b)| < margin (equivalence if < 0.05)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    lo = stats.ttest_1samp(d, -margin, alternative="greater").pvalue
    hi = stats.ttest_1samp(d, margin, alternative="less").pvalue
    return float(max(lo, hi))
