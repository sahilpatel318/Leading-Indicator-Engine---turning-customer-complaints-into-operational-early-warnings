"""
generate_data.py
================
Produces a SYNTHETIC but structurally realistic airline dataset:

  1. ops_metrics.csv   - daily operational metrics (structured)
  2. complaints.csv    - individual complaint records with free text (unstructured)
  3. ground_truth.json - the planted lead/lag relationships (kept OUT of the
                         analysis path; only the validator is allowed to read it)

WHY SYNTHETIC:
  Real DOT/BTS on-time data and airline complaint text exist and are public, but
  they cannot be pulled reliably in a sandboxed run and, more importantly, the
  *true* lead/lag structure of real data is unknown - so you can never prove the
  engine actually found the right answer. Here we PLANT known relationships and
  then test (in validate.py) whether the engine rediscovers them without ever
  reading this ground truth. That is a real test, not a demo.

  Swapping in real data is the productionization step and is documented in
  docs/LIMITATIONS.md.

DESIGN OF THE PLANTED SIGNAL (this is the whole point of the project):
  Every relationship is driven by a hidden, autocorrelated (AR-1) latent driver.
  A complaint theme reflects a driver *immediately*; an operational metric
  reflects the same driver after a fixed delay. That delay is the lead time.

    baggage  theme  ->  mishandled_baggage_rate   +5 days   LEADING   (the star)
    website  theme  ->  booking_error_rate        +2 days   LEADING
    delay    theme  <-> avg_delay_minutes           0 days   COINCIDENT
    callcenter theme (lags) cancellation_rate      -3 days   LAGGING
    loyalty  theme  ->  (nothing)                    -        DECOY / NONE

  The autocorrelation is deliberate: it is exactly what creates spurious
  cross-correlation between unrelated series, so the analysis MUST control for it
  (see analysis.py block-permutation significance). If we generated white noise,
  the statistics would be trivially easy and dishonest about real difficulty.
"""

import json
import os
import numpy as np

# ---- reproducibility -------------------------------------------------------
SEED = 20260808
rng = np.random.default_rng(SEED)

# ---- calendar --------------------------------------------------------------
N_DAYS = 540                       # ~18 months of daily data
TRAIN_DAYS = 360                   # discovery window; last 180 days held out
START_DATE = np.datetime64("2024-08-01")

# ---- carrier ---------------------------------------------------------------
CARRIER = "MockAir"                # a single fictional US carrier, kept simple on purpose

THEMES = ["baggage", "delay", "callcenter", "website", "loyalty", "cleanliness"]
METRICS = [
    "mishandled_baggage_rate",     # per 1,000 passengers
    "avg_delay_minutes",
    "cancellation_rate",           # fraction of flights cancelled
    "booking_error_rate",          # website booking errors per 1,000 sessions
    "ontime_pct",                  # % flights on time (included as a plausible-but-null metric)
    "callcenter_wait_min",         # avg hold time (plausible-but-null metric)
]

# ---- the planted ground truth ---------------------------------------------
# relation is defined from the THEME's point of view:
#   leading   -> theme rises BEFORE the metric moves (peak at positive lag)
#   coincident-> same day (peak at lag ~0)
#   lagging   -> theme rises AFTER the metric (peak at negative lag)
#   none      -> no real relationship
# strength tells the validator what to expect:
#   strong/moderate -> engine SHOULD detect it (counts toward recall)
#   weak            -> deliberately near-null; not counted as a miss if undetected
#   none            -> decoy; engine should find NOTHING (any hit = false positive)
GROUND_TRUTH = [
    {"theme": "baggage",    "metric": "mishandled_baggage_rate", "true_lag": 5,  "relation": "leading",    "strength": "strong"},
    {"theme": "website",    "metric": "booking_error_rate",      "true_lag": 2,  "relation": "leading",    "strength": "strong"},
    {"theme": "delay",      "metric": "avg_delay_minutes",       "true_lag": 0,  "relation": "coincident", "strength": "strong"},
    {"theme": "delay",      "metric": "ontime_pct",              "true_lag": 0,  "relation": "coincident", "strength": "moderate"},
    {"theme": "callcenter", "metric": "cancellation_rate",       "true_lag": -3, "relation": "lagging",    "strength": "strong"},
    {"theme": "callcenter", "metric": "callcenter_wait_min",     "true_lag": 1,  "relation": "leading",    "strength": "weak"},
    {"theme": "loyalty",    "metric": None,                      "true_lag": None, "relation": "none",     "strength": "none"},
    {"theme": "cleanliness","metric": None,                      "true_lag": None, "relation": "none",     "strength": "none"},
]


def ar1(n, phi=0.75, scale=1.0):
    """Autocorrelated driver. phi controls persistence -> creates the spurious-
    correlation trap the analysis has to survive."""
    x = np.zeros(n)
    eps = rng.normal(0, scale, n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def weekly(n, amp):
    """Day-of-week seasonality (Mon..Sun)."""
    dow = (np.arange(n) + 3) % 7  # arbitrary phase
    pattern = np.array([0.2, 0.0, -0.1, 0.1, 0.6, 1.0, 0.7])  # heavier travel Fri-Sun
    return amp * pattern[dow]


def inject_events(n, k=6):
    """A handful of disruption spikes (weather / IT outages) that hit several
    series at once -> realistic confounding, so 'correlated' != 'related'."""
    spikes = np.zeros(n)
    days = rng.choice(np.arange(20, n - 20), size=k, replace=False)
    for d in days:
        mag = rng.uniform(2.5, 4.5)
        # short decaying pulse
        for j in range(0, 6):
            if d + j < n:
                spikes[d + j] += mag * (0.6 ** j)
    return spikes, sorted(days.tolist())


def shift_forward(x, lag):
    """Return a series where x is delayed by `lag` days (metric responds later)."""
    out = np.zeros_like(x)
    if lag <= 0:
        return x.copy()
    out[lag:] = x[:-lag]
    return out


def build():
    n = N_DAYS

    # hidden latent drivers (autocorrelated)
    d_bag     = ar1(n, phi=0.80, scale=1.0)
    d_web     = ar1(n, phi=0.70, scale=1.0)
    d_delay   = ar1(n, phi=0.78, scale=1.0)
    d_disrupt = ar1(n, phi=0.65, scale=1.0)
    events, event_days = inject_events(n, k=6)
    d_disrupt = d_disrupt + events                    # cancellations are event-driven
    d_loyalty = ar1(n, phi=0.72, scale=1.0)           # decoy driver, wired to nothing
    d_clean   = ar1(n, phi=0.72, scale=1.0)           # decoy driver, wired to nothing

    def pos(x):
        return np.clip(x, 0, None)

    # ---- theme daily volumes (immediate reflection of drivers) -------------
    base = 30
    theme_vol = {}
    theme_vol["baggage"]     = pos(base + 8*d_bag     + weekly(n, 4) + rng.normal(0, 3, n))
    theme_vol["website"]     = pos(base + 8*d_web     + weekly(n, 3) + rng.normal(0, 3, n))
    theme_vol["delay"]       = pos(base + 9*d_delay   + weekly(n, 5) + rng.normal(0, 3, n))
    # callcenter theme LAGS the disruption driver by 3 days (complaints arrive after)
    theme_vol["callcenter"]  = pos(base + 9*shift_forward(d_disrupt, 3) + weekly(n, 3) + rng.normal(0, 3, n))
    theme_vol["loyalty"]     = pos(base + 7*d_loyalty + weekly(n, 2) + rng.normal(0, 3, n))
    theme_vol["cleanliness"] = pos(base + 7*d_clean   + weekly(n, 2) + rng.normal(0, 3, n))
    theme_vol = {k: np.round(v).astype(int) for k, v in theme_vol.items()}

    # ---- operational metrics (delayed reflection of the same drivers) ------
    metrics = {}
    # baggage metric responds to baggage driver 5 days later -> baggage theme LEADS
    metrics["mishandled_baggage_rate"] = pos(4.0 + 1.1*shift_forward(d_bag, 5)
                                             + 0.3*weekly(n, 1) + rng.normal(0, 0.35, n))
    # booking errors respond to web driver 2 days later -> website theme LEADS
    metrics["booking_error_rate"]      = pos(6.0 + 1.3*shift_forward(d_web, 2)
                                             + rng.normal(0, 0.5, n))
    # delay minutes respond same-day -> delay theme COINCIDENT
    metrics["avg_delay_minutes"]       = pos(14.0 + 2.0*d_delay + 1.0*weekly(n, 1)
                                             + rng.normal(0, 1.2, n))
    # cancellations are event/disruption driven, same-day; callcenter theme lags it
    metrics["cancellation_rate"]       = pos(0.02 + 0.012*d_disrupt + rng.normal(0, 0.004, n))
    # on-time % : plausible metric with only weak/noisy structure (near-null)
    metrics["ontime_pct"]              = np.clip(80 - 1.2*d_delay + rng.normal(0, 2.5, n), 40, 99)
    # callcenter wait: mild echo of disruption but noisy (near-null on purpose)
    metrics["callcenter_wait_min"]     = pos(8.0 + 0.6*shift_forward(d_disrupt, 4)
                                             + rng.normal(0, 2.0, n))

    # ---- write ops_metrics.csv --------------------------------------------
    dates = [START_DATE + np.timedelta64(i, "D") for i in range(n)]
    date_str = [np.datetime_as_string(d, unit="D") for d in dates]

    os.makedirs("data", exist_ok=True)
    with open("data/ops_metrics.csv", "w", encoding="utf-8", newline="") as f:
        f.write("date,carrier," + ",".join(METRICS) + "\n")
        for i in range(n):
            row = [date_str[i], CARRIER] + [f"{metrics[m][i]:.4f}" for m in METRICS]
            f.write(",".join(row) + "\n")

    # ---- write complaints.csv (real free text, theme NOT stored) ----------
    # The classifier must recover the theme from the text alone. We emit
    # theme-appropriate templated complaints so daily VOLUME carries the signal.
    templates = {
        "baggage": [
            "My checked bag never arrived at {c} and no one could locate it.",
            "Suitcase came out damaged on the {c} carousel, handle torn off.",
            "Lost luggage again with {carrier}, still waiting for my bag.",
            "Baggage claim was chaos, my bag was sent to the wrong city.",
        ],
        "delay": [
            "Flight delayed over two hours on the tarmac, no updates given.",
            "Late departure from {c} made me miss my connection.",
            "Another delayed {carrier} flight, boarding pushed back three times.",
            "Sat on a delayed plane for ages, arrived hours behind schedule.",
        ],
        "callcenter": [
            "On hold with the call center for 45 minutes, no one picked up.",
            "Phone agent could not help rebook after my cancellation.",
            "Customer service hotline kept disconnecting me, terrible support.",
            "Waited forever on the phone to reach {carrier} support.",
        ],
        "website": [
            "The website crashed while I was paying for my ticket.",
            "Booking error on the app, it charged me twice for one seat.",
            "Could not check in online, the site kept throwing an error.",
            "Payment page failed three times on the {carrier} website.",
        ],
        "loyalty": [
            "My rewards points disappeared from my loyalty account.",
            "Elite status was not applied, missing my miles again.",
            "Frequent flyer program downgraded me with no explanation.",
            "Points redemption on the loyalty portal would not go through.",
        ],
        "cleanliness": [
            "Cabin was filthy, tray tables sticky and seats stained.",
            "Bathroom on board was dirty for the whole flight.",
            "Seat area had trash left from the previous passenger.",
            "Plane felt unclean, crumbs everywhere in my row.",
        ],
    }
    cities = ["ORD", "JFK", "LAX", "DFW", "ATL", "SEA", "DEN", "BOS"]

    cid = 0
    with open("data/complaints.csv", "w", encoding="utf-8", newline="") as f:
        f.write("complaint_id,date,carrier,text\n")
        for i in range(n):
            for theme in THEMES:
                count = int(theme_vol[theme][i])
                for _ in range(count):
                    tmpl = templates[theme][rng.integers(0, len(templates[theme]))]
                    txt = tmpl.format(c=cities[rng.integers(0, len(cities))], carrier=CARRIER)
                    txt = txt.replace('"', "'")
                    f.write(f"{cid},{date_str[i]},{CARRIER},\"{txt}\"\n")
                    cid += 1

    # ---- write ground_truth.json (validator-only) -------------------------
    gt = {
        "seed": SEED,
        "n_days": N_DAYS,
        "train_days": TRAIN_DAYS,
        "start_date": np.datetime_as_string(START_DATE, unit="D"),
        "carrier": CARRIER,
        "themes": THEMES,
        "metrics": METRICS,
        "event_days": event_days,
        "relationships": GROUND_TRUTH,
        "note": "analysis.py MUST NOT import or read this file. Only validate.py may.",
    }
    with open("data/ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(gt, f, indent=2)

    print(f"[generate] wrote data/ops_metrics.csv ({n} days, {len(METRICS)} metrics)")
    print(f"[generate] wrote data/complaints.csv ({cid} complaint records)")
    print(f"[generate] wrote data/ground_truth.json ({len(GROUND_TRUTH)} planted relationships, hidden from analysis)")
    return cid


if __name__ == "__main__":
    build()
