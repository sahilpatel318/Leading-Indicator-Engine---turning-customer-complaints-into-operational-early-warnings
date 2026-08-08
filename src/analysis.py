"""
analysis.py
===========
The core of the project: for every (complaint theme x operational metric) pair,
find whether the theme LEADS, is COINCIDENT with, or LAGS the metric, and whether
that relationship is statistically real.

This module NEVER reads data/ground_truth.json. It works from the time series
alone. validate.py compares its output to the planted truth afterward.

Method, and why each step exists
--------------------------------
1. First-difference + standardize both series.
   Cross-correlation on raw levels is dominated by shared trend/autocorrelation and
   produces huge, meaningless correlations. Differencing removes the trap's easy part.

2. Cross-correlation function (CCF) over lags -MAXLAG..+MAXLAG.
   Convention: ccf[k] = corr( theme[t], metric[t+k] ).
     k > 0  -> theme today lines up with the metric k days LATER  => theme LEADS by k
     k ~ 0  -> COINCIDENT
     k < 0  -> theme lines up with a PAST metric value            => theme LAGS

3. Significance by circular-shift permutation (NOT a plain correlation p-value).
   A naive p-value assumes independent samples; our series are autocorrelated, so it
   would call noise "significant" constantly. Instead we rotate one series by random
   offsets many times - this preserves each series' own autocorrelation while
   destroying any cross-relationship - and ask how often random rotations beat the
   observed peak |ccf|. That fraction is an honest p-value.

4. Benjamini-Hochberg FDR across ALL pairs.
   We test many theme x metric pairs; without correction, some will look significant
   by chance. BH controls the false-discovery rate. (Avoids the p-hacking failure.)

5. Granger causality as a secondary check on leading candidates.
   Confirms the theme adds predictive information about the metric's future beyond
   the metric's own past. Reported, not used to overrule the CCF classification.
"""

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

MAXLAG = 14                 # days to search on each side
COINCIDENT_BAND = 1         # |peak lag| <= this -> called coincident
N_PERM = 2000               # permutations for the null distribution
ALPHA = 0.05                # FDR level
MIN_ABS_CORR = 0.15         # effect-size floor: ignore trivially small peaks
RNG = np.random.default_rng(7)


@dataclass
class PairResult:
    theme: str
    metric: str
    peak_lag: int
    peak_corr: float
    p_value: float
    q_value: float = np.nan          # BH-adjusted
    classification: str = ""         # leading / coincident / lagging / none
    granger_p: float = np.nan
    ccf: list = field(default_factory=list)   # full curve for plotting
    lags: list = field(default_factory=list)


def _prep(x):
    x = np.asarray(x, dtype=float)
    x = np.diff(x)                       # first difference
    sd = x.std()
    if sd == 0:
        return x
    return (x - x.mean()) / sd


def _ccf(theme, metric, maxlag=MAXLAG):
    """ccf[k] = corr(theme[t], metric[t+k]) for k in [-maxlag, maxlag]."""
    a = _prep(theme)
    b = _prep(metric)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    lags = list(range(-maxlag, maxlag + 1))
    out = []
    for k in lags:
        if k >= 0:
            x = a[:n - k]
            y = b[k:]
        else:
            x = a[-k:]
            y = b[:n + k]
        if len(x) < 30 or x.std() == 0 or y.std() == 0:
            out.append(0.0)
        else:
            out.append(float(np.corrcoef(x, y)[0, 1]))
    return np.array(lags), np.array(out)


def _peak(lags, ccf):
    idx = int(np.argmax(np.abs(ccf)))
    return int(lags[idx]), float(ccf[idx])


def _perm_pvalue(theme, metric, observed_abs, maxlag=MAXLAG, n_perm=N_PERM):
    """Circular-shift null: preserves autocorrelation, destroys cross-correlation."""
    a = _prep(theme)
    b = _prep(metric)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    count = 0
    for _ in range(n_perm):
        shift = int(RNG.integers(maxlag + 1, n - maxlag - 1))
        b_rot = np.roll(b, shift)
        # peak |corr| over the lag window for the rotated series
        best = 0.0
        for k in range(-maxlag, maxlag + 1):
            if k >= 0:
                x = a[:n - k]; y = b_rot[k:]
            else:
                x = a[-k:]; y = b_rot[:n + k]
            if len(x) >= 30 and x.std() > 0 and y.std() > 0:
                c = abs(np.corrcoef(x, y)[0, 1])
                if c > best:
                    best = c
        if best >= observed_abs:
            count += 1
    return (count + 1) / (n_perm + 1)


def _granger_p(theme, metric, peak_lag):
    """Does the theme help predict the metric's future? Only meaningful when theme
    plausibly leads (peak_lag > 0). Returns min p across lags 1..maxlag_used."""
    if peak_lag <= 0:
        return np.nan
    a = _prep(theme)
    b = _prep(metric)
    n = min(len(a), len(b))
    # grangercausalitytests(data[[y, x]]) tests whether x Granger-causes y
    data = np.column_stack([b[:n], a[:n]])
    maxlag_used = min(max(peak_lag, 2), 10)
    import warnings, contextlib, os as _os
    try:
        with warnings.catch_warnings(), open(_os.devnull, "w") as _dn, contextlib.redirect_stdout(_dn):
            warnings.simplefilter("ignore")
            res = grangercausalitytests(data, maxlag=maxlag_used)
        ps = [res[l][0]["ssr_ftest"][1] for l in res]
        return float(min(ps))
    except Exception:
        return np.nan


def _bh_fdr(pvals):
    """Benjamini-Hochberg adjusted q-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / (np.arange(m) + 1)
    # enforce monotonicity
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(q, 0, 1)
    return out


def analyze(theme_df: pd.DataFrame, metric_df: pd.DataFrame, train_days: int):
    """Run the full pairwise analysis on the TRAINING window only (discovery)."""
    # align on shared dates, restrict to train window
    idx = theme_df.index.intersection(metric_df.index)[:train_days]
    tdf = theme_df.loc[idx]
    mdf = metric_df.loc[idx]

    results = []
    for theme in tdf.columns:
        for metric in mdf.columns:
            lags, ccf = _ccf(tdf[theme].values, mdf[metric].values)
            peak_lag, peak_corr = _peak(lags, ccf)
            p = _perm_pvalue(tdf[theme].values, mdf[metric].values, abs(peak_corr))
            gp = _granger_p(tdf[theme].values, mdf[metric].values, peak_lag)
            results.append(PairResult(
                theme=theme, metric=metric,
                peak_lag=peak_lag, peak_corr=round(peak_corr, 3),
                p_value=round(p, 4), granger_p=(round(gp, 4) if gp == gp else np.nan),
                ccf=[round(c, 3) for c in ccf.tolist()], lags=lags.tolist(),
            ))

    # BH-FDR across all pairs
    qs = _bh_fdr([r.p_value for r in results])
    for r, q in zip(results, qs):
        r.q_value = round(float(q), 4)

    # classify
    for r in results:
        significant = (r.q_value <= ALPHA) and (abs(r.peak_corr) >= MIN_ABS_CORR)
        if not significant:
            r.classification = "none"
        elif abs(r.peak_lag) <= COINCIDENT_BAND:
            r.classification = "coincident"
        elif r.peak_lag > COINCIDENT_BAND:
            r.classification = "leading"
        else:
            r.classification = "lagging"

    return results


def leading_indicators(results):
    """The actionable shortlist: significant, positive-lag, decent effect size,
    sorted by lead time then strength."""
    lead = [r for r in results if r.classification == "leading"]
    lead.sort(key=lambda r: (-r.peak_lag, -abs(r.peak_corr)))
    return lead


if __name__ == "__main__":
    from generate_data import build
    from themes import build_theme_series
    import json
    build()
    theme_df, _, _ = build_theme_series("data/complaints.csv")
    metric_df = pd.read_csv("data/ops_metrics.csv", parse_dates=["date"]).set_index("date").drop(columns=["carrier"])
    gt = json.load(open("data/ground_truth.json"))
    res = analyze(theme_df, metric_df, gt["train_days"])
    for r in sorted(res, key=lambda r: r.q_value):
        if r.classification != "none":
            print(f"{r.theme:12s} {r.metric:24s} lag={r.peak_lag:+3d} r={r.peak_corr:+.2f} q={r.q_value:.3f} -> {r.classification}")
