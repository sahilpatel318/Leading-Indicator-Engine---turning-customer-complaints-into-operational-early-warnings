"""
validate.py
===========
The ONLY module permitted to read data/ground_truth.json.

Scores how well the discovery step (analysis.py) recovered the planted structure,
honestly:
  - recall over DETECTABLE relationships (strength strong/moderate)
  - correctness of the lead/lag classification and the estimated lag (+/-2 days)
  - false positives: any significant finding that does not match a real constructed
    relationship, including anything flagged on a DECOY theme
  - weak (near-null) relationships are reported separately, never counted as misses
"""

import json


LAG_TOL = 2  # estimated lag counts as correct if within +/- this of the true lag


def _match(true_lag, est_lag):
    if true_lag is None:
        return False
    return abs(est_lag - true_lag) <= LAG_TOL


def validate(results, ground_truth_path="data/ground_truth.json"):
    gt = json.load(open(ground_truth_path, encoding="utf-8"))
    rels = gt["relationships"]

    # index discovered significant findings
    found = {(r.theme, r.metric): r for r in results if r.classification != "none"}
    decoy_themes = {g["theme"] for g in rels if g["relation"] == "none"}
    real_pairs = {(g["theme"], g["metric"]) for g in rels if g["metric"] is not None}

    detail = []
    detectable_total = 0
    detectable_hits = 0
    weak_reported = []

    for g in rels:
        if g["relation"] == "none":
            continue
        key = (g["theme"], g["metric"])
        r = found.get(key)
        row = {
            "theme": g["theme"], "metric": g["metric"],
            "true_relation": g["relation"], "true_lag": g["true_lag"],
            "strength": g["strength"],
            "found_relation": r.classification if r else "missed",
            "found_lag": r.peak_lag if r else None,
            "found_q": r.q_value if r else None,
        }
        class_ok = bool(r and r.classification == g["relation"])
        lag_ok = bool(r and _match(g["true_lag"], r.peak_lag))
        row["correct"] = bool(class_ok and lag_ok)
        if g["strength"] in ("strong", "moderate"):
            detectable_total += 1
            detectable_hits += int(row["correct"])
        else:
            weak_reported.append(row)
        detail.append(row)

    # false positives
    false_positives = []
    for (theme, metric), r in found.items():
        if theme in decoy_themes:
            false_positives.append({"theme": theme, "metric": metric,
                                    "found_relation": r.classification,
                                    "found_lag": r.peak_lag, "reason": "decoy theme flagged"})
        elif (theme, metric) not in real_pairs:
            false_positives.append({"theme": theme, "metric": metric,
                                    "found_relation": r.classification,
                                    "found_lag": r.peak_lag, "reason": "no constructed relationship"})

    recall = detectable_hits / detectable_total if detectable_total else float("nan")
    n_sig = len(found)
    precision = (n_sig - len(false_positives)) / n_sig if n_sig else float("nan")

    return {
        "detectable_total": detectable_total,
        "detectable_hits": detectable_hits,
        "recall": round(recall, 3),
        "precision": round(precision, 3),
        "n_significant_found": n_sig,
        "n_false_positives": len(false_positives),
        "detail": detail,
        "weak_reported": weak_reported,
        "false_positives": false_positives,
    }
