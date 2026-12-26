"""Classifiers, escalation detection, routing and emerging-issue alerts."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

# scikit-learn 1.10 replaced LogisticRegression's inverse strength `C` with `alpha` (alpha = 1 / C, same fit)
# and deprecated `C` for removal in 1.14. Pick whichever the installed version understands.
_LR_HAS_ALPHA = "alpha" in LogisticRegression().get_params()


def logistic_regression(C: float = 1.0, **kwargs) -> LogisticRegression:
    """LogisticRegression with regularisation given as the familiar `C`, on any scikit-learn >= 1.3."""
    return LogisticRegression(alpha=1.0 / C, **kwargs) if _LR_HAS_ALPHA else LogisticRegression(C=C, **kwargs)


def text_features():
    # word n-grams for meaning + char n-grams for robustness to typos
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=60_000)),
    ])


# Temperature scaling (one shared softmax temperature, multiclass-native) arrived in scikit-learn 1.8;
# sigmoid and isotonic are one-vs-rest fits renormalised afterwards.
def _supports_temperature() -> bool:
    try:
        return any("temperature" in getattr(c, "options", ()) for c in CalibratedClassifierCV._parameter_constraints["method"])
    except (AttributeError, KeyError, TypeError):
        return False


CALIBRATION_METHODS = ("sigmoid", "isotonic") + (("temperature",) if _supports_temperature() else ())


def train_classifier(texts, labels, method: str = "sigmoid"):
    clf = CalibratedClassifierCV(LinearSVC(C=0.5, dual="auto"), cv=3, method=method)
    # Plain arrays, not Series: scikit-learn 1.8-1.9 temperature scaling reads `y[0]`, which is a label lookup on a
    # pandas Series and raises KeyError whenever the slice does not contain index 0 (fixed upstream in 1.10).
    return make_pipeline(text_features(), clf).fit(np.asarray(texts, dtype=object), np.asarray(labels))


def expected_calibration_error(confidence, correct, bins: int = 10) -> float:
    """Top-label ECE: bin by predicted confidence, average |accuracy - confidence| weighted by bin size."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(correct[idx == b].mean() - confidence[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def select_calibration(texts: pd.Series, labels: pd.Series, weeks: pd.Series, val_weeks: int = 4,
                       methods=CALIBRATION_METHODS) -> tuple[str, dict[str, float]]:
    """Choose the calibration method by log loss on the most recent `val_weeks` of training data
    (a time split, so the choice never sees the test period). Returns (best method, log loss per method)."""
    from sklearn.metrics import log_loss
    cut = weeks.max() - val_weeks + 1
    fit, val = weeks < cut, weeks >= cut
    losses = {}
    for m in methods:
        model = train_classifier(texts[fit], labels[fit], method=m)
        losses[m] = round(float(log_loss(labels[val], model.predict_proba(texts[val]), labels=model.classes_)), 4)
    return min(losses, key=losses.get), losses


# High-recall safety net: escalations are rare and costly to miss, so a lexicon
# check runs alongside the model and either one can raise the flag.
LEXICON = {
    "fraud": r"did ?n.?t make|without (my )?permission|unauthori[sz]ed|scam|fraud|stolen",
    "elder_abuse": r"elderly|caregiver|dementia|grand(mother|father)|\b[7-9]\d year old|pressured to sign",
    "discrimination": r"accent|hijab|race|racis|disabilit(y|ies) .*(refus|denied)|denied service|treated me differently",
    "hardship": r"lost my job|cancer|divorce|can.?t afford|payment break|nothing for food|on disability",
}


def lexicon_flags(text: str) -> set[str]:
    t = text.lower()
    return {k for k, rx in LEXICON.items() if re.search(rx, t)}


def train_escalation(texts, labels):
    return make_pipeline(text_features(), logistic_regression(C=4.0, max_iter=3000, class_weight="balanced")).fit(texts, labels)


def predict_escalation(model, texts: pd.Series, threshold: float = 0.35) -> list[str]:
    proba = model.predict_proba(texts)
    classes = list(model.classes_)
    out = []
    for t, p in zip(texts, proba):
        scores = {c: v for c, v in zip(classes, p) if c != "none"}
        best = max(scores, key=scores.get)
        lex = lexicon_flags(t)
        if scores[best] >= threshold:
            out.append(best)
        elif lex:
            out.append(sorted(lex)[0])
        else:
            out.append("none")
    return out


def escalation_review_band(model, texts: pd.Series, low: float = 0.08, high: float = 0.35) -> np.ndarray:
    """Complaints the model is unsure about (some escalation probability, below the flag threshold)
    go to a specialist for a 30-second check instead of the normal queue."""
    p = model.predict_proba(texts)
    none_idx = list(model.classes_).index("none")
    best = np.delete(p, none_idx, axis=1).max(1)
    return (best >= low) & (best < high)


ROUTES = {"fraud": "Fraud Operations (same day)", "elder_abuse": "Vulnerable Clients Team (same day)",
          "discrimination": "Ombuds / Compliance (24h)", "hardship": "Financial Hardship Team (48h)"}


def route(product: str, product_conf: float, escalation: str, min_conf: float = 0.6) -> str:
    if escalation != "none":
        return ROUTES[escalation]
    if product_conf < min_conf:
        return "Human triage queue"
    return f"{product.replace('_', ' ').title()} Complaints"


def emerging_issues(df: pd.DataFrame, key: list[str], z: float = 4.0, min_count: int = 20, window: int = 8,
                    from_week: int | None = None) -> pd.DataFrame:
    """Run weekly, as a complaints team would: compare each week's volume per (product, issue)
    with the trailing `window` weeks and alert on large positive deviations.
    A series that has alerted is not re-alerted while it stays elevated."""
    counts = df.groupby(["week"] + key).size().unstack(key, fill_value=0).sort_index()
    alerts, active = [], set()
    for w in counts.index:
        if from_week is not None and w < from_week:
            continue
        hist = counts.loc[(counts.index < w) & (counts.index >= w - window)]
        if len(hist) < 4:
            continue
        mean, std = hist.mean(), hist.std().clip(lower=np.sqrt(hist.mean().clip(lower=1)))  # Poisson floor on noise
        zs = (counts.loc[w] - mean) / std
        for col, score in zs.items():
            if score >= z and counts.loc[w, col] >= min_count and col not in active:
                alerts.append({"week": int(w), "series": " / ".join(col) if isinstance(col, tuple) else col,
                               "count": int(counts.loc[w, col]), "baseline": round(float(mean[col]), 1), "z_score": round(float(score), 1)})
                active.add(col)
            elif score < z / 2:
                active.discard(col)
    return pd.DataFrame(alerts)
