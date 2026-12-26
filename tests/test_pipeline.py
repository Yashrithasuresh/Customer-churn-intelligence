"""Small sanity tests. Run from the project root:  python -m pytest -q

They use synthetic data, so they check the code, not the model quality.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, roi, segment
from src.make_sample_data import make


def sample_clean():
    return data.clean(make(1500, seed=1))


def test_clean_fixes_total_charges_and_target():
    raw = make(1500, seed=1)
    assert raw["TotalCharges"].astype(str).str.strip().eq("").any()  # blanks exist in raw
    df = data.clean(raw)
    assert df["TotalCharges"].notna().all()
    assert set(df[config.TARGET].unique()) <= {0, 1}
    assert df["TotalCharges"].dtype.kind == "f"


def test_split_is_stratified_and_disjoint():
    df = sample_clean()
    X_train, X_test, y_train, y_test = data.split(df)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert config.ID_COLUMN not in X_train.columns and config.TARGET not in X_train.columns


def test_roi_curve_and_plan():
    rng = np.random.default_rng(0)
    p = rng.random(500)
    curve = roi.roi_curve(p, offer_cost=100, customer_value=2000, save_rate=0.3)
    assert curve["cost"].is_monotonic_increasing
    assert curve["threshold"].is_monotonic_decreasing
    plan = roi.best_plan(curve)
    assert plan["contacted"] > 0 and plan["net_gain"] > 0
    capped = roi.best_plan(curve, budget_contacts=10)
    assert capped["contacted"] <= 10


def test_roi_says_no_when_offers_never_pay():
    p = np.full(100, 0.01)
    curve = roi.roi_curve(p, offer_cost=1000, customer_value=500, save_rate=0.2)
    assert roi.best_plan(curve)["contacted"] == 0


def test_random_baseline_arithmetic():
    out = roi.random_baseline(contacted=1000, churn_rate=0.25, offer_cost=10,
                              customer_value=100, save_rate=0.4)
    assert abs(out["expected_saved"] - 100) < 1e-9
    assert abs(out["net_gain"] - (100 * 100 - 1000 * 10)) < 1e-9


def test_segments_cover_every_customer_with_unique_names():
    df = sample_clean()
    df["churn_probability"] = np.clip(df[config.TARGET] * 0.5 + 0.2, 0, 1)
    segmented, prof = segment.build_segments(df, k=4)
    assert segmented["segment"].notna().all()
    assert prof["segment"].is_unique
    assert prof["customers"].sum() == len(df)
