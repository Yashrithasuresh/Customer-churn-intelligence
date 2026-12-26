"""Generate a SYNTHETIC dataset with the same columns as the Telco file.

This is only for testing that the code runs. The numbers it produces mean
nothing: never report results from this file. Use the real Kaggle dataset.

    python -m src.make_sample_data --out data/sample_telco_synthetic.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make(n=3000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    yn = lambda p: np.where(rng.random(n) < p, "Yes", "No").astype(object)

    tenure = np.clip(rng.gamma(2.0, 18.0, n).astype(int), 0, 72)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.22, 0.23])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.20])
    base = np.where(internet == "Fiber optic", 80, np.where(internet == "DSL", 55, 22))
    monthly = np.round(base + rng.normal(0, 8, n), 2).clip(18, 120)
    total = np.round(monthly * tenure, 2).astype(object)
    total[tenure == 0] = " "  # same blank-text quirk as the real file

    def addon(p):
        v = np.where(rng.random(n) < p, "Yes", "No").astype(object)
        v[internet == "No"] = "No internet service"
        return v

    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)",
                          "Credit card (automatic)"], n, p=[0.34, 0.23, 0.22, 0.21])
    phone = yn(0.9)
    tech = addon(0.3)

    logit = (-1.0 + 1.3 * (contract == "Month-to-month") - 0.9 * (contract == "Two year")
             - 0.03 * tenure + 0.015 * (monthly - 65) + 0.6 * (internet == "Fiber optic")
             + 0.5 * (payment == "Electronic check") + 0.6 * (tech == "No"))
    churn = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")

    return pd.DataFrame({
        "customerID": [f"SYN-{i:05d}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": (rng.random(n) < 0.16).astype(int),
        "Partner": yn(0.48), "Dependents": yn(0.3),
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": np.where(phone == "No", "No phone service", yn(0.42)),
        "InternetService": internet,
        "OnlineSecurity": addon(0.3), "OnlineBackup": addon(0.35),
        "DeviceProtection": addon(0.35), "TechSupport": tech,
        "StreamingTV": addon(0.4), "StreamingMovies": addon(0.4),
        "Contract": contract, "PaperlessBilling": yn(0.6),
        "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total, "Churn": churn,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/sample_telco_synthetic.csv")
    p.add_argument("--rows", type=int, default=3000)
    a = p.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    make(a.rows).to_csv(a.out, index=False)
    print(f"Wrote {a.rows} SYNTHETIC rows to {a.out} (for testing only)")
