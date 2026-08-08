# Limitations

What this PoC does *not* prove, and where it would break in the real world. Written
so an interviewer can't surface a weakness you haven't already named.

## The big ones

- **Synthetic data means the accuracy numbers are about the *method*, not the world.**
  100% rediscovery shows the pipeline can recover structure that exists; it says nothing
  about whether real airline complaints actually lead real DOT metrics. That is an
  empirical question this PoC is built to *ask*, not answer.

- **Correlation is not causation.** A leading relationship is a *watch signal*. Complaints
  and metrics can both be driven by a common cause (weather, an IT outage), which is
  exactly what the planted "disruption events" simulate. The engine finds *predictive*
  structure, not causal proof.

- **Spurious correlation risk is reduced, not eliminated.** Differencing + circular-shift
  permutation + FDR handle autocorrelation and multiple comparisons far better than a
  naive correlation, but with enough theme×metric×lag combinations, some false signals
  will eventually slip through. The holdout backtest is the second line of defense.

## Method-specific

- **Cross-correlation assumes a roughly stationary, linear, fixed-lag relationship.** Real
  lead times drift with seasons and operational regimes; a fixed peak lag is a
  simplification. (The backtest already shows realized lead time differing from the
  discovered lag.)

- **Keyword theme classification is brittle.** It will miss sarcasm, novel slang, and
  multi-topic complaints, and it can't discover *new* themes. Production would use
  embeddings or an LLM classifier — the code has a clean seam for that.

- **Daily granularity hides intraday dynamics.** Some early-warning value in real complaint
  streams lives at the hour level.

- **Single carrier, no cross-carrier or network effects.** Real operations have hub
  cascades and shared-cause weather events across carriers.

## Path to production (in order)

1. Replace synthetic data: pull DOT/BTS on-time & mishandled-baggage data and a real
   complaint/social stream; keep the same downstream code.
2. Replace `classify()` with an embedding or LLM theme model; keep TF-IDF coherence checks.
3. Calibrate alert/deterioration thresholds on a real holdout per metric.
4. Add rolling re-estimation so lead times can drift over time.
5. Add confidence intervals on the estimated lead time (block bootstrap of the peak lag).
