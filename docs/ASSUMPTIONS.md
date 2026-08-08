# Assumptions register

Every non-trivial choice made to build this PoC, stated plainly so a reviewer can
challenge it. Nothing here is hidden inside the code.

## Data

1. **Synthetic data stands in for real data.** Real DOT/BTS on-time performance and
   real airline complaint text are public but (a) can't be pulled reliably in a
   sandbox and (b) have *unknown* true lead/lag structure, so you could never prove
   the engine was right. We plant known structure instead and test recovery. The
   generative model (`src/generate_data.py`) is fully disclosed.

2. **One fictional carrier, daily granularity, ~18 months.** Enough history for a
   stable cross-correlation estimate and a genuine train/holdout split
   (360 days discovery, 180 days holdout). A single carrier keeps the PoC focused.

3. **Six complaint themes and six operational metrics.** A realistic small panel:
   baggage, delay, callcenter, website, loyalty, cleanliness against mishandled-
   baggage rate, avg delay minutes, cancellation rate, booking-error rate, on-time %,
   and call-center wait.

4. **Planted structure is driven by hidden autocorrelated latent factors**, so themes
   and metrics reflect a common cause at different delays. This is deliberately harder
   (and more realistic) than independent noise, because autocorrelation is what
   produces spurious correlations that the statistics must survive.

## Theme extraction

5. **Themes are assigned by a transparent keyword taxonomy**, not an LLM or embeddings.
   Chosen for reproducibility and auditability; the novel part of this project is the
   lead/lag analysis, not the NLP. `classify()` is a drop-in seam for a better model.

6. **Complaints outside all buckets are dropped** and the excluded share is reported in
   the output rather than swept away.

## Analysis

7. **Series are first-differenced and standardized** before cross-correlation, to remove
   shared trend and the easy part of autocorrelation.

8. **Lead time = lag of peak cross-correlation.** Positive lag ⇒ theme leads metric.
   `|lag| ≤ 1 day` is treated as coincident.

9. **Significance is by circular-shift permutation (2,000 rotations)**, not a textbook
   correlation p-value, because the series are autocorrelated. Benjamini–Hochberg FDR
   is applied across all theme×metric pairs to control multiple comparisons.

10. **Effect-size floor of |r| ≥ 0.15** and **FDR q ≤ 0.05** are required to call a
    relationship real. These thresholds are conventional but arbitrary; they're exposed
    as constants in `analysis.py`.

11. **Granger causality is confirmatory only**, reported alongside leading candidates,
    never used to overrule the cross-correlation classification.

## Backtest

12. **Alerts fire on a theme-volume rolling z-score > 1.5**; a metric "deteriorates" at a
    rolling z-score beyond 1.0 (sign depends on whether higher is better). A hit requires
    the deterioration to land within ±3 days of the predicted day. All three thresholds
    are tunable constants in `backtest.py` and would need calibration on real data.

13. **Precision is judged against the metric's own base rate of deterioration.** A signal
    that doesn't beat the base rate is labeled *not actionable*.
