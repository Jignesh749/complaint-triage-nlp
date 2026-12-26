# Banking Complaint Triage with NLP

Classifies incoming retail-banking complaints by product and issue, **flags complaints that need a specialist the same day** (fraud, suspected elder financial abuse, discrimination, financial hardship), routes low-confidence cases to a human, and raises an alert when a new problem suddenly spikes.

## Why it matters

Canadian banks must follow the FCAC complaint-handling rules, and regulators expect vulnerable customers and fraud victims to be identified quickly. A large bank receives thousands of free-text complaints a week. Manual coding is slow and inconsistent, and the costly failure is *missing the rare complaint that needed escalation*, not mislabelling a fee dispute.

## Pipeline

| Component | Detail |
|---|---|
| Data | 12,450 synthetic complaints over 26 weeks in varied customer voice, with typos, unrelated product mentions, 4% inconsistent issue labels (as with real agent coding), **escalation wording that changes over time**, and an app outage after a release in weeks 23–25 |
| Product / issue | TF-IDF word + character n-grams (robust to typos) → linear SVM, calibrated with sigmoid, isotonic or temperature scaling, whichever has the lowest log loss on the last 4 training weeks |
| Escalations | Class-weighted logistic regression **plus** a high-recall lexicon safety net; either can raise the flag. Uncertain cases go to a specialist review band |
| Routing | Escalation → specialist team with SLA; product confidence < 0.6 → human triage; otherwise the product complaints team |
| Emerging issues | Weekly z-score monitor on (product, issue) volumes vs the trailing 8 weeks, with a Poisson noise floor and no repeat alerts while a series stays elevated |

## Results (trained on weeks 0–17, tested on weeks 18–25)

| Task | Result |
|---|---|
| Product: keyword baseline → model accuracy | 0.73 → **0.81** |
| Issue accuracy / macro-F1 | **0.97 / 0.97** (label noise caps this at ~0.96–0.97) |
| Auto-routed without a human | 75%, at 95.5% product accuracy |
| Escalation precision | 1.00 (no false alarms to specialist teams) |

### Calibration: does "60% confident" mean 60% likely to be right?

Routing sends a complaint to a human when product confidence is below 0.6, so that number has to be an honest probability. The calibration method is picked on weeks 14–17 of the training data (never on the test weeks):

| Calibration (product model) | Validation log loss | Test log loss | Test ECE |
|---|---|---|---|
| Sigmoid (Platt, one-vs-rest), the previous default | 0.578 | 0.548 | 0.088 |
| Isotonic (one-vs-rest) | 0.569 | – | – |
| **Temperature scaling (one softmax temperature), chosen** | **0.532** | **0.508** | **0.050** |

Temperature scaling cuts the expected calibration error (ECE, the average gap between stated confidence and actual accuracy) by about 40%. Accuracy is unchanged (0.81), and the 0.6 threshold now sends 75% of complaints straight through at 95.5% accuracy, against 76% at 95.0% with sigmoid. For the issue model sigmoid still wins on validation (0.217 vs 0.219), so it stays. Temperature scaling needs scikit-learn ≥ 1.8; on older versions the selector picks between sigmoid and isotonic.

**The key finding: escalation wording drifts.** From week 18, half of fraud, elder-abuse, discrimination and hardship complaints use wording never seen in training ("money vanished after a fake CRA phone call", "my nan's new 'friend' is now on her account"):

| Escalation detection | Recall |
|---|---|
| Lexicon only | 0.43 |
| Frozen model | 0.49 |
| Frozen model + lexicon | 0.50 |
| Frozen model + specialist review band | 0.55 |
| **Weekly retraining on reviewed complaints** | week 18: 0.43 → week 19: 0.85 → **weeks 20–25: 0.97–1.00** |

A model trained once and left alone silently misses half of the new cases. A confidence band barely helps, because unseen wording gets almost no escalation probability. What works is the operating process: specialists confirm or correct each week's flags, and those labels retrain the model. Recall recovers within two weeks.

**Recall per escalation type, monitored weekly.** An overall recall hides the rare types: in week 18 the overall figure is 0.43, but discrimination complaints are caught 1 time in 8. Each week the pipeline now reports recall per type with a 95% Wilson interval (honest for weekly counts of 4–40 cases) against a floor of 0.8. It raises a **breach** when even the top of the interval is below the floor, a **watch** when only the point estimate is, and skips type-weeks with fewer than 5 cases:

| Frozen model, test weeks 18–25 | Fraud | Elder abuse | Discrimination | Hardship |
|---|---|---|---|---|
| Recall (95% CI) | 0.52 (0.45–0.59) | 0.55 (0.43–0.67) | 0.45 (0.33–0.58) | 0.47 (0.39–0.55) |

| KPI alerts over weeks 18–25 | Breach | Watch | Weeks with a breach |
|---|---|---|---|
| Frozen model | 23 | 5 | every week, 18–25 |
| Weekly retraining | 3 (fraud, discrimination, hardship) | 2 (week 19: elder abuse 0.75, hardship 0.74) | week 18 only |

So the KPI does what a monitored metric should: it fires in the first week of the drift, names which teams are losing cases, and goes quiet once retraining has caught up. A next step would be sentence embeddings, so new wording lands near known meanings before any labels arrive.

**Emerging-issue alerts**

| Week | Series | Count | Baseline | z |
|---|---|---|---|---|
| 23 | mobile_app / access | 199 | 59.9 | **18.0**: the app outage, caught in its first week |
| 19 | credit_card / access | 46 | 25.1 | 4.2: a false alarm from normal noise |

## Run it

```bash
pip install -e ".[dev]"
complaint-triage-nlp --n 12000 --out reports     # writes reports/routed_queue.csv and report.json
pytest -q
```

## Compatibility

CI runs Python 3.10 and 3.12 on the latest libraries, plus Python 3.10 on the oldest supported versions (scikit-learn 1.3.2, pandas 2.0.3), and Python 3.12 on scikit-learn 1.9.1. That last job exists because temperature scaling in scikit-learn 1.8–1.9 looks up `y[0]` by label, which fails with `KeyError` on a pandas Series sliced by week; the classifiers are now fitted on plain arrays. scikit-learn `FutureWarning`s fail the tests, so deprecations such as 1.10's switch from `LogisticRegression(C=...)` to `alpha` are fixed before the removal release.

## Tech

Python · scikit-learn (TF-IDF word/char n-grams, LinearSVC + sigmoid/isotonic/temperature calibration, logistic regression) · regex safety lexicon · time-split evaluation · weekly drift simulation · per-type recall KPI with Wilson intervals · pytest · GitHub Actions
