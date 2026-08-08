"""
run.py  -  one command runs the whole pipeline.

    python run.py

Steps:
  1. generate synthetic data (planted lead/lag structure + hidden ground truth)
  2. recover complaint themes from raw text
  3. discover lead/lag relationships on the training window (never sees ground truth)
  4. backtest the leading indicators on the held-out window
  5. validate discovered vs planted (the only step allowed to read ground truth)
  6. write output/report.html

Windows note: file I/O is pinned to UTF-8 throughout. If you still hit a console
encoding error on Windows, run:  set PYTHONUTF8=1  (cmd)  or  $env:PYTHONUTF8=1  (PowerShell)
"""

import sys
import json
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import pandas as pd

from generate_data import build
from themes import build_theme_series
from analysis import analyze, leading_indicators
from backtest import run_backtest
from validate import validate
from report import build_report


def main():
    print("[1/6] generating synthetic data ...")
    build()

    print("[2/6] recovering complaint themes from text ...")
    theme_df, tfidf_terms, other_share = build_theme_series("data/complaints.csv")

    metric_df = (pd.read_csv("data/ops_metrics.csv", parse_dates=["date"])
                   .set_index("date").drop(columns=["carrier"]))
    gt = json.load(open("data/ground_truth.json", encoding="utf-8"))

    print("[3/6] discovering lead/lag relationships (training window) ...")
    results = analyze(theme_df, metric_df, gt["train_days"])
    leading = leading_indicators(results)

    print("[4/6] backtesting leading indicators (holdout window) ...")
    bt = run_backtest(theme_df, metric_df, leading, gt["train_days"])

    print("[5/6] validating against planted ground truth ...")
    v = validate(results)

    print("[6/6] writing report ...")
    out = build_report(theme_df, metric_df, results, leading, bt, v,
                        tfidf_terms, other_share, gt)

    # console summary
    print("\n" + "=" * 64)
    print(f"  Recall (detectable): {v['detectable_hits']}/{v['detectable_total']}"
          f"  |  Precision: {v['precision']:.2f}  |  False positives: {v['n_false_positives']}")
    print("  Leading indicators found:")
    for r in leading:
        print(f"    {r.theme:11s} -> {r.metric:24s}  lead {r.peak_lag:+d}d  r={r.peak_corr:+.2f}  q={r.q_value:.3f}")
    print(f"\n  Report: {out}")
    print("=" * 64)


if __name__ == "__main__":
    main()
