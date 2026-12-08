# Banking Complaint Triage with NLP

Classifies incoming retail-banking complaints by product and issue, **flags complaints that need a specialist the same day** (fraud, suspected elder financial abuse, discrimination, financial hardship), routes low-confidence cases to a human, and raises an alert when a new problem suddenly spikes.

## Why it matters

Canadian banks must follow the FCAC complaint-handling rules, and regulators expect vulnerable customers and fraud victims to be identified quickly. A large bank receives thousands of free-text complaints a week. Manual coding is slow and inconsistent, and the costly failure is *missing the rare complaint that needed escalation*, not mislabelling a fee dispute.

## Pipeline

| Component | Detail |
|---|---|
| Data | 12,450 synthetic complaints over 26 weeks in varied customer voice, with typos, unrelated product mentions, 4% inconsistent issue labels (as with real agent coding), **escalation wording that changes over time**, and an app outage after a release in weeks 23–25 |
| Product / issue | TF-IDF word + character n-grams (robust to typos) → calibrated linear SVM |
| Escalations | Class-weighted logistic regression **plus** a high-recall lexicon safety net; either can raise the flag. Uncertain cases go to a specialist review band |
| Routing | Escalation → specialist team with SLA; product confidence < 0.6 → human triage; otherwise the product complaints team |
| Emerging issues | Weekly z-score monitor on (product, issue) volumes vs the trailing 8 weeks, with a Poisson noise floor and no repeat alerts while a series stays elevated |

## Results (trained on weeks 0–17, tested on weeks 18–25)

| Task | Result |
|---|---|
| Product: keyword baseline → model accuracy | 0.73 → **0.81** |
| Issue accuracy / macro-F1 | **0.97 / 0.97** (label noise caps this at ~0.96–0.97) |
| Auto-routed without a human | 76%, at 95% product accuracy |
| Escalation precision | 1.00 (no false alarms to specialist teams) |

**The key finding: escalation wording drifts.** From week 18, half of fraud, elder-abuse, discrimination and hardship complaints use wording never seen in training ("money vanished after a fake CRA phone call", "my nan's new 'friend' is now on her account"):

| Escalation detection | Recall |
|---|---|
| Lexicon only | 0.43 |
| Frozen model | 0.49 |
| Frozen model + lexicon | 0.50 |
| Frozen model + specialist review band | 0.55 |
| **Weekly retraining on reviewed complaints** | week 18: 0.43 → week 19: 0.85 → **weeks 20–25: 0.97–1.00** |

A model trained once and left alone silently misses half of the new cases. A confidence band barely helps, because unseen wording gets almost no escalation probability. What works is the operating process: specialists confirm or correct each week's flags, and those labels retrain the model. Recall recovers within two weeks. Next steps would be sentence embeddings, so new wording lands near known meanings, and recall tracked per escalation type as a monitored KPI.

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

## Tech

Python · scikit-learn (TF-IDF word/char n-grams, LinearSVC + calibration, logistic regression) · regex safety lexicon · time-split evaluation · weekly drift simulation · pytest · GitHub Actions
