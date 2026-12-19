# Changelog

## 2026-12-19
- Supports scikit-learn 1.10: the escalation model passes `alpha = 1/C` on 1.10+ (where `LogisticRegression(C=...)` is deprecated) and `C` on older releases, so the fit is the same on every version. `LinearSVC(dual="auto")` is now set explicitly.
- scikit-learn `FutureWarning`s now fail the tests. New CI job on the oldest supported versions (Python 3.10, scikit-learn 1.3.2).
- The product and issue models now choose their calibration (sigmoid, isotonic or temperature scaling) by log loss on the last 4 training weeks. Temperature scaling wins for the product model: test ECE 0.088 → 0.050, log loss 0.548 → 0.508, accuracy unchanged.
- `report.json` now has a `calibration` section with validation losses, test ECE and log loss, and the sigmoid baseline.
