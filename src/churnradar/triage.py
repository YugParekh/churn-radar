import pandas as pd

from .explain import top_drivers
from .outreach import draft_message

ESCALATE_AT = 0.75
OUTREACH_AT = 0.45


def risk_tier(prob):
    if prob >= ESCALATE_AT:
        return "escalate_to_human"
    if prob >= OUTREACH_AT:
        return "ai_outreach"
    return "monitor"


def triage(pipe, df, k=10):
    X = df.drop(columns=["customerID", "churn"], errors="ignore")
    probs = pipe.predict_proba(X)[:, 1]
    drivers = top_drivers(pipe, X)
    out = pd.DataFrame(
        {
            "customerID": df["customerID"].values,
            "risk": probs.round(3),
            "tier": [risk_tier(p) for p in probs],
            "drivers": drivers,
        }
    )
    out["suggested_action"] = [
        draft_message(cid, d) for cid, d in zip(out["customerID"], out["drivers"])
    ]
    return out.sort_values("risk", ascending=False).head(k).reset_index(drop=True)
