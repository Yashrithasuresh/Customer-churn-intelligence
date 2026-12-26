"""Train, tune, compare and calibrate the churn models.

Run from the project root:
    python -m src.train            # full run
    python -m src.train --fast     # quicker run (3-fold CV, smaller models)
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config, data
from .features import build_preprocessor


def make_models(pos_weight: float, fast: bool):
    n_trees = 100 if fast else 300
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=n_trees, class_weight="balanced_subsample",
                                   random_state=config.RANDOM_STATE, n_jobs=1),
            {"clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [1, 5, 10]},
        ),
        "XGBoost": (
            XGBClassifier(n_estimators=n_trees, eval_metric="logloss", tree_method="hist",
                          scale_pos_weight=pos_weight, random_state=config.RANDOM_STATE,
                          n_jobs=1),
            {"clf__max_depth": [3, 4, 6], "clf__learning_rate": [0.03, 0.1]},
        ),
        "Neural Network (MLP)": (
            MLPClassifier(hidden_layer_sizes=(32, 16), early_stopping=True,
                          max_iter=400, random_state=config.RANDOM_STATE),
            {"clf__alpha": [1e-4, 1e-3, 1e-2]},
        ),
    }


def evaluate(y_true, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def best_f1_threshold(y_true, proba) -> float:
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[int(np.argmax(f1))])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="path to the churn CSV")
    parser.add_argument("--fast", action="store_true", help="3-fold CV and smaller models")
    args = parser.parse_args(argv)

    config.ensure_dirs()
    df = data.load_clean(args.data)
    numeric, categorical = data.feature_columns(df)
    X_train, X_test, y_train, y_test = data.split(df)
    print(f"Rows: {len(df)} | churn rate: {df[config.TARGET].mean():.1%} | "
          f"train {len(X_train)} / test {len(X_test)}")

    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = StratifiedKFold(n_splits=3 if args.fast else 5, shuffle=True,
                         random_state=config.RANDOM_STATE)

    results, searches, test_proba = [], {}, {}
    for name, (estimator, grid) in make_models(pos_weight, args.fast).items():
        print(f"Tuning {name} ...")
        pipe = Pipeline([("prep", build_preprocessor(numeric, categorical)),
                         ("clf", estimator)])
        search = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        searches[name] = search
        proba = search.best_estimator_.predict_proba(X_test)[:, 1]
        test_proba[name] = proba
        row = {"model": name, "cv_pr_auc": search.best_score_,
               "best_params": json.dumps({k.replace("clf__", ""): v
                                          for k, v in search.best_params_.items()})}
        row.update(evaluate(y_test, proba))
        results.append(row)

    # Pick the model on cross-validated PR-AUC from the TRAINING data, never on the test set.
    best_name = max(searches, key=lambda n: searches[n].best_score_)
    best_pipe = searches[best_name].best_estimator_
    print(f"Selected model: {best_name} (CV PR-AUC {searches[best_name].best_score_:.3f})")

    # Calibrate so predicted probabilities can be read as risks.
    calibrated = CalibratedClassifierCV(clone(best_pipe), method="sigmoid", cv=3)
    calibrated.fit(X_train, y_train)
    cal_proba = calibrated.predict_proba(X_test)[:, 1]

    # Default decision threshold: best F1 on out-of-fold training predictions.
    oof = cross_val_predict(CalibratedClassifierCV(clone(best_pipe), method="sigmoid", cv=3),
                            X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = best_f1_threshold(y_train, oof)

    cal_row = {"model": f"{best_name} (calibrated)", "cv_pr_auc": np.nan, "best_params": ""}
    cal_row.update(evaluate(y_test, cal_proba, threshold))
    results.append(cal_row)
    test_proba[f"{best_name} (calibrated)"] = cal_proba

    metrics = pd.DataFrame(results)
    metrics.to_csv(config.METRICS_CSV, index=False)

    preds = pd.DataFrame({"y_true": y_test.to_numpy()})
    for name, p in test_proba.items():
        preds[name] = p
    preds.to_csv(config.TEST_PREDICTIONS, index=False)

    # Score every customer. Rows marked "train" were seen by the model, so use
    # the "test" rows for any honest evaluation.
    full = df.copy()
    full["split"] = "train"
    full.loc[X_test.index, "split"] = "test"
    full["churn_probability"] = calibrated.predict_proba(
        full.drop(columns=[config.TARGET, config.ID_COLUMN, "split"]))[:, 1]
    full.to_csv(config.SCORED_CUSTOMERS, index=False)

    joblib.dump(calibrated, config.FINAL_MODEL)
    joblib.dump(best_pipe, config.BEST_PIPELINE)

    meta = {
        "best_model": best_name,
        "default_threshold": threshold,
        "n_rows": int(len(df)),
        "churn_rate": float(df[config.TARGET].mean()),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "categories": {c: sorted(df[c].dropna().unique().tolist()) for c in categorical},
        "numeric_ranges": {c: [float(df[c].min()), float(df[c].max()), float(df[c].median())]
                           for c in numeric},
        "brier_uncalibrated": float(brier_score_loss(y_test, test_proba[best_name])),
        "brier_calibrated": float(brier_score_loss(y_test, cal_proba)),
    }
    config.META_JSON.write_text(json.dumps(meta, indent=2))

    show = metrics[["model", "cv_pr_auc", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
    print("\nTest-set results (these are YOUR numbers to report):")
    print(show.round(3).to_string(index=False))
    print(f"\nDefault decision threshold (best F1 on training folds): {threshold:.3f}")
    print(f"Saved model and tables to {config.MODELS_DIR}")


if __name__ == "__main__":
    main()
