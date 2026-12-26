import pandas as pd

from triage.cli import esc_scores, keyword_product
from triage.data import generate
from triage.model import emerging_issues, lexicon_flags, predict_escalation, route, train_classifier, train_escalation


def test_generator_has_rare_escalations_and_outage():
    df = generate(3000, weeks=26)
    share = (df.escalation != "none").mean()
    assert 0.05 < share < 0.2
    assert df[df.week >= 23].query("product == 'mobile_app' and issue == 'access'").shape[0] > 300


def test_lexicon_catches_core_signals():
    assert lexicon_flags("There are transactions I did not make") == {"fraud"}
    assert "elder_abuse" in lexicon_flags("my elderly mother's caregiver is draining her account")


def test_routing_rules():
    assert route("credit_card", 0.95, "fraud").startswith("Fraud")
    assert route("credit_card", 0.40, "none") == "Human triage queue"
    assert route("mobile_app", 0.90, "none") == "Mobile App Complaints"


def test_models_learn_product_and_escalation():
    df = generate(3000)
    tr, te = df[df.week < 18], df[df.week >= 18]
    prod = train_classifier(tr.text, tr["product"])
    kw = sum(keyword_product(t) == y for t, y in zip(te.text, te["product"])) / len(te)
    assert (prod.predict(te.text) == te["product"]).mean() > kw
    esc = train_escalation(tr.text, tr.escalation)
    s = esc_scores(te.escalation, predict_escalation(esc, te.text))
    assert s["precision_any_escalation"] > 0.9


def test_emerging_issue_detector_finds_spike():
    rows = [{"week": w, "product": "app", "issue": "access"} for w in range(12) for _ in range(20)]
    rows += [{"week": 12, "product": "app", "issue": "access"} for _ in range(80)]
    alerts = emerging_issues(pd.DataFrame(rows), ["product", "issue"])
    assert list(alerts.week) == [12]


def test_logistic_regression_helper_matches_C_semantics():
    from sklearn.linear_model import LogisticRegression

    from triage.model import logistic_regression
    params = logistic_regression(C=4.0).get_params()
    if "alpha" in LogisticRegression().get_params():
        assert params["alpha"] == 0.25
    else:
        assert params["C"] == 4.0


def test_expected_calibration_error():
    from triage.model import expected_calibration_error
    assert expected_calibration_error([0.9] * 10, [1] * 9 + [0]) < 1e-9
    assert abs(expected_calibration_error([0.9] * 10, [1] * 5 + [0] * 5) - 0.4) < 1e-9


def test_calibration_selected_on_training_weeks_only():
    from triage.model import CALIBRATION_METHODS, select_calibration
    df = generate(2000)
    tr = df[df.week < 18]
    best, losses = select_calibration(tr.text, tr["product"], tr.week)
    assert set(losses) == set(CALIBRATION_METHODS) and best == min(losses, key=losses.get)
    assert all(0 < v < 5 for v in losses.values())


def test_temperature_scaling_detected_on_new_scikit_learn():
    import sklearn

    from triage.model import CALIBRATION_METHODS
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    assert ("temperature" in CALIBRATION_METHODS) == ((major, minor) >= (1, 8))


def test_classifier_fits_on_a_slice_without_index_zero():
    # regression: scikit-learn 1.8-1.9 temperature scaling indexed y[0] and failed on sliced Series
    from triage.model import CALIBRATION_METHODS
    df = generate(1500)
    tr = df[df.week >= 5]
    tr = tr.drop(index=0, errors="ignore")
    for m in CALIBRATION_METHODS:
        model = train_classifier(tr.text, tr["product"], method=m)
        assert set(model.predict(tr.text[:20])) <= set(tr["product"])
