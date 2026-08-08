"""
themes.py
=========
Turns raw complaint TEXT into daily per-theme volume time series.

HONEST NOTE ON METHOD (see docs/LIMITATIONS.md):
  Theme assignment here is a transparent keyword taxonomy, not an LLM or an
  embedding classifier. This is a deliberate PoC choice:
    - it is fully reproducible and inspectable (no model download, no API),
    - the hard, novel part of this project is the lead/lag analysis, not the
      text classification, so we keep classification simple and auditable.
  We DO compute TF-IDF top terms per assigned theme so you can sanity-check that
  the buckets are coherent. In production you would replace `classify()` with an
  embedding or LLM classifier and keep everything downstream identical.

  The classifier never sees the generator's theme labels - it only sees text.
"""

import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# keyword taxonomy: theme -> trigger terms (checked as whole-word-ish substrings)
TAXONOMY = {
    "baggage":     ["bag", "baggage", "luggage", "suitcase", "carousel"],
    "delay":       ["delay", "delayed", "late departure", "tarmac", "missed my connection", "behind schedule", "boarding pushed"],
    "callcenter":  ["call center", "hold", "phone", "hotline", "agent", "support", "disconnect"],
    "website":     ["website", "app", "site", "online", "payment", "booking error", "check in", "check-in", "charged"],
    "loyalty":     ["rewards", "points", "loyalty", "miles", "elite status", "frequent flyer", "redemption"],
    "cleanliness": ["dirty", "filthy", "unclean", "trash", "stained", "sticky", "bathroom", "crumbs"],
}

# priority order breaks ties when a text matches more than one bucket
PRIORITY = ["baggage", "website", "loyalty", "cleanliness", "callcenter", "delay"]


def classify(text: str) -> str:
    t = text.lower()
    hits = [theme for theme, kws in TAXONOMY.items() if any(k in t for k in kws)]
    if not hits:
        return "other"
    if len(hits) == 1:
        return hits[0]
    for theme in PRIORITY:
        if theme in hits:
            return theme
    return hits[0]


def build_theme_series(complaints_csv: str):
    """Return (theme_daily_df, tfidf_terms).
    theme_daily_df: index=date, columns=themes, values=daily complaint counts."""
    df = pd.read_csv(complaints_csv)
    df["theme"] = df["text"].map(classify)

    # daily counts per theme
    df["date"] = pd.to_datetime(df["date"])
    pivot = (df.groupby(["date", "theme"]).size()
               .unstack(fill_value=0)
               .sort_index())
    # drop the 'other' bucket from analysis but report how big it was
    other_share = pivot["other"].sum() / pivot.values.sum() if "other" in pivot else 0.0
    if "other" in pivot:
        pivot = pivot.drop(columns=["other"])

    # TF-IDF top terms per theme (validation only)
    tfidf_terms = {}
    vec = TfidfVectorizer(max_features=400, stop_words="english", ngram_range=(1, 2))
    for theme in pivot.columns:
        texts = df.loc[df["theme"] == theme, "text"].tolist()
        if len(texts) < 5:
            tfidf_terms[theme] = []
            continue
        X = vec.fit_transform(texts)
        scores = np.asarray(X.mean(axis=0)).ravel()
        terms = np.array(vec.get_feature_names_out())
        top = terms[scores.argsort()[::-1][:6]].tolist()
        tfidf_terms[theme] = top

    return pivot, tfidf_terms, other_share


if __name__ == "__main__":
    s, terms, other = build_theme_series("data/complaints.csv")
    print("themes:", list(s.columns))
    print("other share: {:.1%}".format(other))
    for k, v in terms.items():
        print(f"  {k:12s} -> {', '.join(v)}")
