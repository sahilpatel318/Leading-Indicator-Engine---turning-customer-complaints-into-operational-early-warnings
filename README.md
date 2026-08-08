# Leading-Indicator Engine

**Which customer-complaint themes move *before* operations break — and by how many days.**

Most voice-of-customer analytics stops at sentiment ("complaints are up, and negative").
That's a *coincident* or *lagging* view: by the time complaints spike, the operational
failure has usually already happened. This project asks the harder, more useful question:

> Are there complaint themes whose rise reliably *precedes* a measurable operational
> deterioration — early-warning signals you could act on days ahead?

It joins an **unstructured** complaint stream to **structured** operational metrics on a
timeline, and separates themes into **leading**, **coincident**, and **lagging** indicators
using cross-correlation with autocorrelation-robust significance — then *backtests* the
leading ones out of sample to check the early-warning claim actually holds.

Domain: US airlines (both complaint text and on-time/baggage metrics are publicly available
in the real world). Data here is **synthetic with planted structure** so the engine's
accuracy can actually be measured — see below.

---

## Quick start

```bash
pip install -r requirements.txt
python run.py
```

Then open **`output/report.html`** in a browser.

> **Windows:** all file I/O is pinned to UTF-8. If your console still throws a
> `UnicodeEncodeError`, run `set PYTHONUTF8=1` (cmd) or `$env:PYTHONUTF8="1"` (PowerShell)
> before `python run.py`.

Runtime is ~1–2 minutes (the permutation significance test is the slow part).

---

## What you get

- **`output/report.html`** — a single self-contained report (Bloomberg/Linear-style):
  rediscovery scorecard, the leading-indicator shortlist, an out-of-sample backtest, an
  interactive cross-correlation explorer, and a "discovered vs planted" honesty check.
- A console summary of recall, precision, and the leading indicators found.

---

## The honest test (why this isn't a demo)

The generator plants known lead/lag relationships into the data and writes them to
`data/ground_truth.json`. **The analysis never reads that file** — it recovers the
structure from the time series alone. Only `validate.py` opens the ground truth, afterward,
to score the result: recall, precision, false positives, and lag accuracy, misses included.

Planted structure (recovered without being told):

| Complaint theme | Operational metric        | True lag | Relation   |
|-----------------|---------------------------|:--------:|------------|
| baggage         | mishandled_baggage_rate   | **+5 d** | leading    |
| website         | booking_error_rate        | **+2 d** | leading    |
| delay           | avg_delay_minutes         |   0 d    | coincident |
| callcenter      | cancellation_rate         |  −3 d    | lagging    |
| loyalty         | —                         |   —      | none (decoy) |
| cleanliness     | —                         |   —      | none (decoy) |

---

## Method

1. **Theme extraction** — raw complaint text → daily per-theme volumes (transparent keyword
   taxonomy; TF-IDF terms shown as a coherence check). *(`src/themes.py`)*
2. **Lead/lag discovery** — for every theme×metric pair: first-difference & standardize,
   cross-correlate over ±14 days, take the peak lag, test significance by **circular-shift
   permutation** (preserves autocorrelation), apply **Benjamini–Hochberg FDR** across all
   pairs, and confirm leading candidates with **Granger causality**. *(`src/analysis.py`)*
3. **Backtest** — on a held-out window, fire alerts when a leading theme spikes and check
   whether the predicted metric actually deteriorated ~lead days later; report precision vs
   base rate, lift, and realized lead time. *(`src/backtest.py`)*
4. **Validate & report** — score against ground truth and build the HTML.
   *(`src/validate.py`, `src/report.py`)*

Why the fussy statistics? Because the easy version of this project — correlate two raw
series and call the peak a "leading indicator" — is **wrong**: two trending, autocorrelated
series correlate strongly by construction. Differencing, permutation significance, and FDR
are what separate a real signal from a plausible-looking artifact.

---

## Project layout

```
leading-indicator-engine/
├── run.py                 one-command pipeline
├── requirements.txt
├── src/
│   ├── generate_data.py   synthetic data + planted ground truth
│   ├── themes.py          text -> daily theme volumes
│   ├── analysis.py        cross-correlation, permutation sig, FDR, Granger
│   ├── backtest.py        out-of-sample early-warning test
│   ├── validate.py        discovered vs planted (only reader of ground truth)
│   └── report.py          self-contained HTML report
├── data/                  generated at runtime
├── output/                report.html lands here
└── docs/
    ├── ASSUMPTIONS.md     every choice, stated
    └── LIMITATIONS.md     what it does not prove, and the path to production
```

---

## Reading the results honestly

- On this synthetic data the engine recovers **5/5 detectable relationships with no false
  positives**, and the backtest shows the leading alerts beating their base rate by ~5×.
  That validates the *method*, not any real-world claim — the whole point of a measurable
  PoC is that you can say exactly what it does and doesn't show. See `docs/LIMITATIONS.md`.
- A leading correlation is a **watch signal, not proof of causation**.
- Swapping in real DOT data and a real complaint stream is the productionization step; the
  downstream code doesn't change.
