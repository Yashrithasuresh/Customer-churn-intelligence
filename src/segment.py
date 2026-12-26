"""Customer segmentation with K-Means, plus a suggested action per segment.

Run from the project root after training:
    python -m src.segment
"""
import argparse

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config

CONTRACT_ORDER = {"Month-to-month": 0, "One year": 1, "Two year": 2}
SERVICE_COLUMNS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                   "StreamingTV", "StreamingMovies"]


def segment_features(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame(index=df.index)
    feats["tenure"] = df["tenure"]
    feats["MonthlyCharges"] = df["MonthlyCharges"]
    feats["contract_level"] = df["Contract"].map(CONTRACT_ORDER).fillna(0)
    present = [c for c in SERVICE_COLUMNS if c in df.columns]
    feats["n_services"] = sum((df[c] == "Yes").astype(int) for c in present) if present else 0
    return feats


def choose_k(X, k_range=(3, 4, 5)) -> int:
    scores = {}
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit_predict(X)
        scores[k] = silhouette_score(X, labels, sample_size=min(3000, len(X)),
                                     random_state=config.RANDOM_STATE)
    return max(scores, key=scores.get)


def name_segment(row, overall) -> tuple:
    """Rule-based label and action from a segment's averages."""
    short = row["tenure"] < overall["tenure"] * 0.6
    long_ = row["tenure"] > overall["tenure"] * 1.3
    pricey = row["MonthlyCharges"] > overall["MonthlyCharges"] * 1.1
    risky = row["churn_rate"] > overall["churn_rate"] * 1.15
    safe = row["churn_rate"] < overall["churn_rate"] * 0.7

    if short and risky:
        return ("New and at risk",
                "Onboarding call and an offer to move to a longer contract.")
    if pricey and risky:
        return ("High bill, at risk",
                "Review the plan and offer a bill-saving bundle or a loyalty discount.")
    if long_ and safe:
        return ("Loyal long-term",
                "No discounts needed; use loyalty rewards and referral offers.")
    if risky:
        return ("At risk, mixed profile",
                "Prioritize for proactive support outreach and a satisfaction check.")
    if safe:
        return ("Stable",
                "Keep monitoring; good targets for cross-selling extra services.")
    if long_:
        return ("Long-tenure, average risk",
                "Reward loyalty early (renewal perks) before a competitor offer tempts them.")
    return ("Middle of the pack",
            "Watch for changes in usage or bills; low-cost reminders only.")


def build_segments(scored: pd.DataFrame, k=None):
    feats = segment_features(scored)
    X = StandardScaler().fit_transform(feats)
    k = k or choose_k(X)
    labels = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit_predict(X)

    work = scored.copy()
    work["cluster"] = labels
    work["n_services"] = feats["n_services"]
    work["month_to_month"] = (work["Contract"] == "Month-to-month").astype(int)

    prof = work.groupby("cluster").agg(
        customers=("cluster", "size"),
        tenure=("tenure", "mean"),
        MonthlyCharges=("MonthlyCharges", "mean"),
        n_services=("n_services", "mean"),
        month_to_month=("month_to_month", "mean"),
        churn_rate=(config.TARGET, "mean"),
        avg_predicted_risk=("churn_probability", "mean"),
    )
    overall = {"tenure": work["tenure"].mean(),
               "MonthlyCharges": work["MonthlyCharges"].mean(),
               "churn_rate": work[config.TARGET].mean()}

    names, actions, seen = [], [], {}
    for _, row in prof.iterrows():
        name, action = name_segment(row, overall)
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
        actions.append(action)
    prof["segment"] = names
    prof["suggested_action"] = actions

    work["segment"] = work["cluster"].map(prof["segment"])
    return work.drop(columns=["n_services", "month_to_month"]), prof.reset_index()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=None, help="number of segments (default: auto 3-5)")
    args = parser.parse_args(argv)

    scored = pd.read_csv(config.SCORED_CUSTOMERS)
    segmented, prof = build_segments(scored, args.k)
    segmented.to_csv(config.SCORED_CUSTOMERS, index=False)
    prof.to_csv(config.SEGMENT_PROFILE, index=False)
    print(f"Created {len(prof)} segments")
    print(prof[["segment", "customers", "tenure", "MonthlyCharges", "churn_rate",
                "avg_predicted_risk"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
