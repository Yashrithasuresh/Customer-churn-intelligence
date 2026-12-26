"""Explainability: permutation importance (any model) and SHAP (tree/linear models).

Run from the project root after training:
    python -m src.explain
"""
import argparse

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from . import config, data


def shap_values_for(pipe, X: pd.DataFrame, background_X: pd.DataFrame = None):
    """Return (values, feature_names, transformed_X) for the churn class, or None.

    SHAP values describe the model's raw output (log-odds for XGBoost and
    logistic regression, probability for random forest). Their ranking and sign
    are what matter. Neural networks are skipped here (use permutation importance).
    """
    import shap

    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt = prep.transform(X)
    names = list(prep.get_feature_names_out())

    if isinstance(clf, (RandomForestClassifier, XGBClassifier)):
        explainer = shap.TreeExplainer(clf)
    elif isinstance(clf, LogisticRegression):
        if background_X is None:
            return None
        explainer = shap.LinearExplainer(clf, prep.transform(background_X))
    else:
        return None

    vals = explainer.shap_values(Xt)
    if isinstance(vals, list):
        vals = vals[1]
    vals = np.asarray(vals)
    if vals.ndim == 3:
        vals = vals[:, :, 1]
    return vals, names, Xt


def top_contributions(values_row, names, Xt_row, k=8) -> pd.DataFrame:
    df = pd.DataFrame({"feature": names, "shap": values_row, "value": Xt_row})
    df["abs"] = df["shap"].abs()
    return df.sort_values("abs", ascending=False).head(k).drop(columns="abs")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None)
    args = parser.parse_args(argv)

    config.ensure_dirs()
    df = data.load_clean(args.data)
    X_train, X_test, y_train, y_test = data.split(df)
    pipe = joblib.load(config.BEST_PIPELINE)
    model_name = type(pipe.named_steps["clf"]).__name__
    print(f"Explaining the selected model ({model_name}) on the held-out test set")

    # 1. Permutation importance on held-out data (works for every model).
    perm = permutation_importance(pipe, X_test, y_test, scoring="average_precision",
                                  n_repeats=10, random_state=config.RANDOM_STATE, n_jobs=-1)
    imp = (pd.DataFrame({"feature": X_test.columns,
                         "importance": perm.importances_mean,
                         "std": perm.importances_std})
           .sort_values("importance", ascending=False))
    imp.to_csv(config.PERMUTATION_CSV, index=False)
    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color="#3b6ea5")
    ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
    ax.set_title("Permutation importance (held-out test data)")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "permutation_importance.png", dpi=150)
    plt.close(fig)
    print(imp.head(8).round(4).to_string(index=False))

    # 2. SHAP summary (tree and linear models).
    try:
        import shap

        sample = X_test.sample(min(500, len(X_test)), random_state=config.RANDOM_STATE)
        background = X_train.sample(min(100, len(X_train)), random_state=config.RANDOM_STATE)
        out = shap_values_for(pipe, sample, background)
        if out is None:
            print("SHAP skipped for this model type; permutation importance is available.")
        else:
            vals, names, Xt = out
            plt.figure()
            shap.summary_plot(vals, Xt, feature_names=names, show=False, max_display=15)
            plt.tight_layout()
            plt.savefig(config.REPORTS_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
            plt.close()
            print("Saved reports/shap_summary.png")
    except Exception as exc:  # SHAP is optional; do not break the pipeline
        print(f"SHAP step skipped: {exc}")


if __name__ == "__main__":
    main()
