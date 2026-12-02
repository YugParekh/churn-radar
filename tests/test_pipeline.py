import pytest

from churnradar import model as model_lib
from churnradar.data import load_customers, split_xy
from churnradar.explain import top_drivers
from churnradar.outreach import DEFAULT_ACTION, action_for
from churnradar.triage import risk_tier, triage


@pytest.fixture(scope="module")
def trained():
    df = load_customers()
    X, y = split_xy(df)
    pipe, X_te, y_te = model_lib.train(X, y)
    return df, pipe, X_te, y_te


def test_loader_cleans_total_charges():
    df = load_customers()
    assert df["TotalCharges"].notna().all()
    assert set(df["churn"].unique()) == {0, 1}


def test_model_beats_baseline(trained):
    _, pipe, X_te, y_te = trained
    metrics = model_lib.evaluate(pipe, X_te, y_te)
    assert metrics["roc_auc"] > 0.80
    assert metrics["precision_at_top_decile"] > metrics["base_churn_rate"] * 2


def test_drivers_shape(trained):
    df, pipe, X_te, _ = trained
    drivers = top_drivers(pipe, X_te.head(5))
    assert len(drivers) == 5
    assert all(len(d) <= 3 for d in drivers)


def test_triage_sorted_and_tiered(trained):
    df, pipe, _, _ = trained
    out = triage(pipe, df, k=20)
    assert out["risk"].is_monotonic_decreasing
    assert set(out["tier"]) <= {"escalate_to_human", "ai_outreach", "monitor"}


@pytest.mark.parametrize(
    "prob,tier", [(0.9, "escalate_to_human"), (0.5, "ai_outreach"), (0.1, "monitor")]
)
def test_risk_tier(prob, tier):
    assert risk_tier(prob) == tier


def test_action_fallback():
    assert action_for("unknown_feature") == DEFAULT_ACTION
