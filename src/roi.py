"""Retention ROI planner: pick how many customers to contact.

Every input here (offer cost, customer value, save rate) is an ASSUMPTION the
user sets. The dataset cannot tell you whether an offer actually works.
"""
import numpy as np
import pandas as pd


def roi_curve(proba, offer_cost: float, customer_value: float, save_rate: float,
              y_true=None) -> pd.DataFrame:
    """Expected net gain when contacting the top-N riskiest customers.

    expected saved = sum of churn probability over contacted customers * save_rate
    net gain       = expected saved * customer_value - N * offer_cost
    """
    proba = np.asarray(proba, dtype=float)
    order = np.argsort(-proba)
    p_sorted = proba[order]
    n = np.arange(1, len(p_sorted) + 1)
    expected_churners = np.cumsum(p_sorted)
    out = pd.DataFrame({
        "contacted": n,
        "threshold": p_sorted,
        "expected_churners_reached": expected_churners,
        "expected_saved": expected_churners * save_rate,
    })
    out["cost"] = out["contacted"] * offer_cost
    out["value_saved"] = out["expected_saved"] * customer_value
    out["net_gain"] = out["value_saved"] - out["cost"]
    if y_true is not None:
        y_sorted = np.asarray(y_true)[order]
        out["actual_churners_reached"] = np.cumsum(y_sorted)
    return out


def best_plan(curve: pd.DataFrame, budget_contacts=None) -> dict:
    sub = curve if budget_contacts is None else curve[curve["contacted"] <= budget_contacts]
    if sub.empty or sub["net_gain"].max() <= 0:
        return {"contacted": 0, "threshold": 1.0, "net_gain": 0.0, "expected_saved": 0.0,
                "cost": 0.0, "message": "With these inputs no outreach pays for itself."}
    row = sub.loc[sub["net_gain"].idxmax()]
    return {"contacted": int(row["contacted"]), "threshold": float(row["threshold"]),
            "net_gain": float(row["net_gain"]), "expected_saved": float(row["expected_saved"]),
            "cost": float(row["cost"]), "message": ""}


def random_baseline(contacted: int, churn_rate: float, offer_cost: float,
                    customer_value: float, save_rate: float) -> dict:
    """Net gain from contacting the same number of customers chosen at random."""
    saved = contacted * churn_rate * save_rate
    return {"expected_saved": saved, "cost": contacted * offer_cost,
            "net_gain": saved * customer_value - contacted * offer_cost}
