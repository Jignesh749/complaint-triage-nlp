"""Train on earlier weeks, evaluate on later weeks, and produce a routed queue."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score

from .data import PRODUCTS, generate
from .model import (emerging_issues, escalation_review_band, expected_calibration_error, lexicon_flags,
                    predict_escalation, recall_by_type, recall_kpi_alerts, route, select_calibration, train_classifier,
                    train_escalation)


def keyword_product(text: str) -> str:
    """Baseline: first product keyword that appears in the text."""
    t = text.lower()
    hits = [(t.find(kw.lower()), p) for p, kws in PRODUCTS.items() for kw in kws if kw.lower() in t]
    return min(hits)[1] if hits else "chequing"


def esc_scores(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    pos_t, pos_p = y_true != "none", y_pred != "none"
    exact = (y_true == y_pred) & pos_t
    return {"recall_any_escalation": round(float((pos_p & pos_t).sum() / pos_t.sum()), 3),
            "precision_any_escalation": round(float((pos_p & pos_t).sum() / max(pos_p.sum(), 1)), 3),
            "correct_type_recall": round(float(exact.sum() / pos_t.sum()), 3)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=12_000)
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)
    df = generate(a.n)
    train, test = df[df.week < 18], df[df.week >= 18].reset_index(drop=True)

    # calibration method chosen per target on the last 4 training weeks, never on the test period
    calibration = {}
    for target in ("product", "issue"):
        best, losses = select_calibration(train.text, train[target], train.week)
        calibration[target] = {"chosen": best, "validation_log_loss": losses}
    prod = train_classifier(train.text, train["product"], method=calibration["product"]["chosen"])
    issue = train_classifier(train.text, train["issue"], method=calibration["issue"]["chosen"])
    esc = train_escalation(train.text, train.escalation)

    p_proba = prod.predict_proba(test.text)
    p_pred = prod.classes_[p_proba.argmax(1)]
    p_conf = p_proba.max(1)
    i_pred = issue.predict(test.text)
    e_pred = predict_escalation(esc, test.text)
    e_model_only = list(esc.predict(test.text))
    e_lex = [sorted(lexicon_flags(t))[0] if lexicon_flags(t) else "none" for t in test.text]

    band = escalation_review_band(esc, test.text)
    is_esc = (test.escalation != "none").to_numpy()
    caught = is_esc & ((np.array(e_pred) != "none") | band)
    report_band = {"recall_flag_or_review": round(float(caught.sum() / is_esc.sum()), 3),
                   "review_band_size_pct": round(float(band.mean()), 3)}

    # weekly retraining: reviewed complaints from earlier weeks become training data
    weekly, weekly_frozen = [], []
    e_pred_arr = np.array(e_pred)
    for w in sorted(test.week.unique()):
        seen = df[df.week < w]
        m = train_escalation(seen.text, seen.escalation)
        wk = test[test.week == w]
        pred = predict_escalation(m, wk.text)
        weekly.append({"week": int(w), **esc_scores(wk.escalation, pred), "by_type": recall_by_type(wk.escalation, pred)})
        in_wk = (test.week == w).to_numpy()
        weekly_frozen.append({"week": int(w), "by_type": recall_by_type(wk.escalation, e_pred_arr[in_wk])})

    routes = [route(p, c, e) for p, c, e in zip(p_pred, p_conf, e_pred)]
    auto = np.array([r != "Human triage queue" for r in routes])

    # does "confidence 0.6" mean 60% likely correct? Compare with the old default (sigmoid) on the test weeks.
    from sklearn.metrics import log_loss

    def calib_scores(proba, classes, y):
        pred = classes[proba.argmax(1)]
        return {"ece": round(expected_calibration_error(proba.max(1), pred == y.to_numpy()), 3),
                "log_loss": round(float(log_loss(y, proba, labels=classes)), 3)}
    calibration["product"]["test"] = calib_scores(p_proba, prod.classes_, test["product"])
    if calibration["product"]["chosen"] != "sigmoid":
        base = train_classifier(train.text, train["product"], method="sigmoid")
        b_proba = base.predict_proba(test.text)
        b_pred = base.classes_[b_proba.argmax(1)]
        b_auto = np.array([route(p, c, e) != "Human triage queue" for p, c, e in zip(b_pred, b_proba.max(1), e_pred)])
        b_ok = b_pred == test["product"].to_numpy()
        calibration["product"]["sigmoid_baseline_test"] = {
            **calib_scores(b_proba, base.classes_, test["product"]),
            "auto_routed_pct": round(float(b_auto.mean()), 3),
            "auto_routed_product_accuracy": round(float(b_ok[b_auto].mean()), 3)}
    report = {
        "train_complaints": len(train), "test_complaints": len(test),
        "product": {"keyword_baseline_accuracy": round(float(np.mean([keyword_product(t) == y for t, y in zip(test.text, test["product"])])), 3),
                    "model_accuracy": round(float((p_pred == test["product"]).mean()), 3),
                    "model_macro_f1": round(f1_score(test["product"], p_pred, average="macro"), 3)},
        "issue": {"model_accuracy": round(float((i_pred == test.issue).mean()), 3),
                  "model_macro_f1": round(f1_score(test.issue, i_pred, average="macro"), 3),
                  "note": "4% of issue labels are deliberately noisy, so ~0.96 is the practical ceiling"},
        "escalation": {"support": int((test.escalation != "none").sum()),
                       "lexicon_only": esc_scores(test.escalation, e_lex),
                       "model_only": esc_scores(test.escalation, e_model_only),
                       "model_plus_lexicon": esc_scores(test.escalation, e_pred)},
        "routing": {"auto_routed_pct": round(float(auto.mean()), 3),
                    "auto_routed_product_accuracy": round(float((p_pred[auto] == test["product"].to_numpy()[auto]).mean()), 3)},
    }
    report["calibration"] = calibration
    # weekly monitoring over the full history, using model predictions for the test weeks
    monitored = pd.concat([train, test.assign(product=p_pred, issue=i_pred)])
    alerts = emerging_issues(monitored, ["product", "issue"], from_week=8)
    report["emerging_issue_alerts"] = alerts.to_dict(orient="records")
    report["escalation"]["note"] = "test weeks include escalation phrasings never seen in training"
    report["escalation"]["frozen_model_plus_review_band"] = report_band
    report["escalation"]["weekly_retraining"] = weekly
    # recall per escalation type as a monitored KPI: an overall recall can look fine while one rare type collapses
    report["escalation"]["by_type_frozen_model"] = recall_by_type(test.escalation, e_pred)
    report["escalation"]["recall_kpi"] = {
        "floor": 0.8, "min_weekly_support": 5,
        "frozen_model_alerts": recall_kpi_alerts(weekly_frozen),
        "weekly_retraining_alerts": recall_kpi_alerts(weekly)}

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    test.assign(pred_product=p_pred, product_confidence=p_conf.round(3), pred_issue=i_pred, escalation_flag=e_pred, route=routes) \
        .drop(columns=["product", "issue", "escalation"]).to_csv(out / "routed_queue.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))
    print(classification_report(test.escalation, e_pred, digits=3, zero_division=0))


if __name__ == "__main__":
    main()
