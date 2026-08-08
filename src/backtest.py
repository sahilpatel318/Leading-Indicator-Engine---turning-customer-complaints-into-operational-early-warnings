"""
backtest.py
===========
A correlation is not an early-warning system. This module tests, on the HELD-OUT
window the discovery step never saw, whether acting on a leading indicator would
actually have warned you before the metric deteriorated.

For each discovered leading indicator (theme -> metric, lead = peak_lag):
  - Raise an ALERT on any day the theme's volume spikes (rolling z-score > Z_ALERT).
  - Predict the metric will DETERIORATE ~lead days later.
  - Score a HIT if the metric actually crosses its deterioration threshold inside a
    tolerance window around (alert_day + lead).

We then compare the alert's precision to the metric's BASE RATE of deterioration.
If precision <= base rate, the signal is not actionable and we say so plainly.
Everything - hits, false alarms, misses, realized lead time - is reported.
"""

import numpy as np
import pandas as pd

Z_ALERT = 1.5          # theme-volume z-score that triggers an alert
Z_DETERIORATE = 1.0    # metric z-score that counts as "deteriorated"
ROLL = 28              # rolling window (days) for z-scores
TOL = 3                # +/- days tolerance around the predicted deterioration day

# higher value = worse, except ontime_pct where higher = better
HIGHER_IS_WORSE = {
    "mishandled_baggage_rate": True,
    "booking_error_rate": True,
    "avg_delay_minutes": True,
    "cancellation_rate": True,
    "callcenter_wait_min": True,
    "ontime_pct": False,
}


def _rolling_z(s: pd.Series, win=ROLL):
    m = s.rolling(win, min_periods=win // 2).mean()
    sd = s.rolling(win, min_periods=win // 2).std().replace(0, np.nan)
    return (s - m) / sd


def _deterioration_flags(metric_s: pd.Series, metric_name: str):
    z = _rolling_z(metric_s)
    worse = HIGHER_IS_WORSE.get(metric_name, True)
    return (z >= Z_DETERIORATE) if worse else (z <= -Z_DETERIORATE)


def backtest_indicator(theme_s: pd.Series, metric_s: pd.Series, metric_name: str, lead: int):
    theme_z = _rolling_z(theme_s)
    alerts = theme_z[theme_z >= Z_ALERT].index
    det = _deterioration_flags(metric_s, metric_name)
    det_days = set(np.where(det.values)[0])

    idx = list(metric_s.index)
    pos = {d: i for i, d in enumerate(idx)}

    hits, false_alarms, lead_times = 0, 0, []
    for a in alerts:
        i = pos[a]
        target = i + lead
        window = range(target - TOL, target + TOL + 1)
        matched = [w for w in window if w in det_days]
        if matched:
            hits += 1
            lead_times.append(min(matched) - i)
        else:
            false_alarms += 1

    n_alerts = len(alerts)
    precision = hits / n_alerts if n_alerts else float("nan")
    base_rate = len(det_days) / len(idx) if len(idx) else float("nan")
    # crude recall: of deterioration days, how many were preceded by an alert at -lead
    recalled = 0
    for d in det_days:
        src = d - lead
        if any((pos.get(a) is not None and abs(pos[a] - src) <= TOL) for a in alerts):
            recalled += 1
    recall = recalled / len(det_days) if det_days else float("nan")

    return {
        "metric": metric_name,
        "lead": lead,
        "n_alerts": int(n_alerts),
        "hits": int(hits),
        "false_alarms": int(false_alarms),
        "precision": None if precision != precision else round(precision, 3),
        "base_rate": None if base_rate != base_rate else round(base_rate, 3),
        "lift": None if (precision != precision or base_rate in (0, None) or base_rate != base_rate)
                else round(precision / base_rate, 2),
        "recall": None if recall != recall else round(recall, 3),
        "median_realized_lead": None if not lead_times else int(np.median(lead_times)),
        "actionable": bool(precision == precision and base_rate == base_rate and precision > base_rate),
    }


def run_backtest(theme_df, metric_df, leading, train_days):
    """leading: list of PairResult with classification == 'leading'."""
    idx = theme_df.index.intersection(metric_df.index)
    holdout = idx[train_days:]
    out = []
    for r in leading:
        res = backtest_indicator(
            theme_df.loc[holdout, r.theme],
            metric_df.loc[holdout, r.metric],
            r.metric, r.peak_lag,
        )
        res["theme"] = r.theme
        out.append(res)
    return out
