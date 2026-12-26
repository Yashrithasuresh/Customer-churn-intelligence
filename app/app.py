"""Customer Churn Intelligence: Streamlit dashboard.

Run from the project root:  streamlit run app/app.py
(train first:  python -m src.train && python -m src.explain && python -m src.segment)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src import config, roi
from src.explain import shap_values_for, top_contributions

st.set_page_config(page_title="Churn Intelligence", page_icon="📉", layout="wide")

REQUIRED = [config.FINAL_MODEL, config.BEST_PIPELINE, config.META_JSON,
            config.METRICS_CSV, config.SCORED_CUSTOMERS, config.TEST_PREDICTIONS]
missing = [p.name for p in REQUIRED if not p.exists()]
if missing:
    st.title("Customer Churn Intelligence")
    st.error("The trained model files are missing: " + ", ".join(missing))
    st.markdown(
        "Run these commands from the project folder, then reload this page:\n\n"
        "```\npython -m src.train\npython -m src.explain\npython -m src.segment\n```\n"
        "(The dataset must be in `data/`; see `data/README.md`.)")
    st.stop()


@st.cache_resource
def load_models():
    return joblib.load(config.FINAL_MODEL), joblib.load(config.BEST_PIPELINE)


@st.cache_data
def load_tables():
    meta = json.loads(config.META_JSON.read_text())
    metrics = pd.read_csv(config.METRICS_CSV)
    scored = pd.read_csv(config.SCORED_CUSTOMERS)
    preds = pd.read_csv(config.TEST_PREDICTIONS)
    seg = pd.read_csv(config.SEGMENT_PROFILE) if config.SEGMENT_PROFILE.exists() else None
    perm = pd.read_csv(config.PERMUTATION_CSV) if config.PERMUTATION_CSV.exists() else None
    return meta, metrics, scored, preds, seg, perm


final_model, best_pipe = load_models()
meta, metrics, scored, preds, seg_profile, perm = load_tables()
NUMERIC, CATEGORICAL = meta["numeric_features"], meta["categorical_features"]
FEATURES = NUMERIC + CATEGORICAL
has_segments = "segment" in scored.columns
CUR = "₹"


def money(x: float) -> str:
    return f"{CUR}{x:,.0f}"


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Churn Intelligence")
PAGES = ["Overview", "Customer analysis", "Segments", "Model comparison",
         "Predict and what-if", "Retention planner"]
page = st.sidebar.radio("Page", PAGES)
threshold = st.sidebar.slider(
    "Risk threshold", 0.05, 0.95, float(round(meta["default_threshold"], 2)), 0.01,
    help="Customers at or above this churn probability count as high risk. "
         "The default is the cutoff with the best F1 on training folds.")
st.sidebar.caption(f"Selected model: {meta['best_model']} (calibrated)")
st.sidebar.caption("Predictions show risk, not certainty, and do not prove that an offer "
                   "will stop a customer leaving.")


# ---------------------------------------------------------------- helpers
def predict_proba(rows: pd.DataFrame) -> np.ndarray:
    return final_model.predict_proba(rows[FEATURES])[:, 1]


def risk_band(p: float) -> str:
    if p >= max(threshold, 0.5):
        return "High"
    if p >= threshold:
        return "Elevated"
    return "Low"


def suggestions(c: dict, p: float) -> list:
    """Transparent, rule-based ideas for a human to review."""
    if p < threshold:
        return ["Below the risk threshold: no action needed, keep monitoring."]
    tips = []
    if c.get("Contract") == "Month-to-month":
        tips.append("Offer a discount for moving to a one- or two-year contract.")
    if c.get("tenure", 99) <= 12:
        tips.append("Newer customer: schedule an onboarding check-in call.")
    if c.get("InternetService") not in (None, "No") and c.get("TechSupport") == "No":
        tips.append("Offer a free trial of tech support or online security.")
    if c.get("PaymentMethod") == "Electronic check":
        tips.append("Encourage automatic payment (bank transfer or card), with a small incentive.")
    median_bill = meta["numeric_ranges"]["MonthlyCharges"][2]
    if c.get("MonthlyCharges", 0) > 1.2 * median_bill:
        tips.append("Bill is well above the typical customer: review the plan for a cheaper bundle.")
    return tips or ["Proactive support outreach and a satisfaction check."]


def explain_row(row: pd.DataFrame):
    """Top feature contributions for one customer from the selected model, or None."""
    try:
        background = scored[FEATURES].sample(min(100, len(scored)), random_state=0)
        out = shap_values_for(best_pipe, row[FEATURES], background)
        if out is None:
            return None
        values, names, Xt = out
        return top_contributions(values[0], names, Xt[0], 8)
    except Exception:
        return None


def curve_on_grid(x, y, grid):
    order = np.argsort(x)
    return np.interp(grid, np.asarray(x)[order], np.asarray(y)[order])


# ---------------------------------------------------------------- pages
def page_overview():
    st.title("Customer churn overview")
    risk = scored["churn_probability"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(scored):,}")
    c2.metric("Actual churn rate", f"{scored[config.TARGET].mean():.1%}")
    c3.metric("Predicted high-risk customers", f"{int((risk >= threshold).sum()):,}",
              help=f"Churn probability at or above {threshold:.2f}")
    c4.metric("Average predicted risk", f"{risk.mean():.1%}")

    st.subheader("Distribution of predicted churn risk")
    counts, edges = np.histogram(risk, bins=20, range=(0, 1))
    hist = pd.DataFrame({"customers": counts},
                        index=[f"{lo:.2f}-{hi:.2f}" for lo, hi in zip(edges[:-1], edges[1:])])
    st.bar_chart(hist)

    st.subheader("How well does the model do on unseen customers?")
    cal = metrics[metrics["model"].str.contains("calibrated")].iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recall (churners caught)", f"{cal['recall']:.1%}")
    m2.metric("Precision", f"{cal['precision']:.1%}")
    m3.metric("ROC-AUC", f"{cal['roc_auc']:.3f}")
    m4.metric("PR-AUC", f"{cal['pr_auc']:.3f}")
    st.caption("These come from the held-out test split, using the default threshold. "
               "Customers marked 'train' in the data were used to fit the model, so their "
               "scores look better than they would for new customers.")


def page_customers():
    st.title("Customer analysis")
    cols = [c for c in ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                        "PaperlessBilling", "SeniorCitizen"] if c in scored.columns]
    col = st.selectbox("Churn rate by", cols)
    by = scored.groupby(col)[config.TARGET].agg(["mean", "size"])
    by.columns = ["Churn rate", "Customers"]
    st.bar_chart(by["Churn rate"])
    st.dataframe(by.style.format({"Churn rate": "{:.1%}", "Customers": "{:,}"}))

    st.subheader("Churn rate by tenure band (months)")
    bands = pd.cut(scored["tenure"], [-1, 6, 12, 24, 48, 100],
                   labels=["0-6", "7-12", "13-24", "25-48", "49+"])
    st.bar_chart(scored.groupby(bands, observed=True)[config.TARGET].mean())

    st.subheader("Find high-risk customers")
    f1, f2, f3 = st.columns(3)
    min_risk = f1.slider("Minimum predicted risk", 0.0, 1.0, float(threshold), 0.01)
    contracts = f2.multiselect("Contract", sorted(scored["Contract"].unique()),
                               default=sorted(scored["Contract"].unique()))
    if has_segments:
        segs = f3.multiselect("Segment", sorted(scored["segment"].unique()),
                              default=sorted(scored["segment"].unique()))
    view = scored[(scored["churn_probability"] >= min_risk) & scored["Contract"].isin(contracts)]
    if has_segments:
        view = view[view["segment"].isin(segs)]
    show_cols = [c for c in [config.ID_COLUMN, "churn_probability", "segment", "Contract",
                             "tenure", "MonthlyCharges", "InternetService", "PaymentMethod",
                             "split", config.TARGET] if c in view.columns]
    view = view.sort_values("churn_probability", ascending=False)[show_cols]
    st.write(f"{len(view):,} customers match")
    st.dataframe(view.head(500).style.format({"churn_probability": "{:.1%}"}),
                 width="stretch")
    st.download_button("Download matching customers (CSV)", view.to_csv(index=False),
                       "high_risk_customers.csv", "text/csv")


def page_segments():
    st.title("Customer segments")
    if seg_profile is None or not has_segments:
        st.info("Run `python -m src.segment` to create segments, then reload.")
        return
    st.caption("Segments come from K-Means on tenure, monthly charges, contract level and "
               "number of add-on services. Names and actions are simple rules, so review them.")
    table = seg_profile[["segment", "customers", "tenure", "MonthlyCharges", "churn_rate",
                         "avg_predicted_risk", "suggested_action"]]
    st.dataframe(table.style.format({"tenure": "{:.1f}", "MonthlyCharges": "{:.2f}",
                                     "churn_rate": "{:.1%}", "avg_predicted_risk": "{:.1%}"}),
                 width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.subheader("Customers per segment")
    c1.bar_chart(seg_profile.set_index("segment")["customers"])
    c2.subheader("Churn rate per segment")
    c2.bar_chart(seg_profile.set_index("segment")["churn_rate"])


def page_models():
    st.title("Model comparison")
    st.caption("Models were tuned with cross-validation on the training data (scored by PR-AUC) "
               "and then scored once on the held-out test data. Non-calibrated rows use a 0.5 "
               "cutoff; the calibrated row uses the default threshold.")
    show = metrics[["model", "cv_pr_auc", "precision", "recall", "f1", "roc_auc", "pr_auc",
                    "brier"]].copy()
    st.dataframe(show.style.format({c: "{:.3f}" for c in show.columns if c != "model"},
                                   na_rep="-"),
                 width="stretch", hide_index=True)
    st.subheader("PR-AUC on the test set")
    st.bar_chart(show.set_index("model")["pr_auc"])

    model_cols = [c for c in preds.columns if c != "y_true"]
    chosen = st.selectbox("Confusion matrix for", model_cols, index=len(model_cols) - 1)
    y = preds["y_true"].to_numpy()
    pred = (preds[chosen].to_numpy() >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actually stayed", "Actually churned"],
                      columns=["Predicted stay", "Predicted churn"])
    st.write(f"At threshold {threshold:.2f} (sidebar):")
    st.dataframe(cm)

    grid = np.linspace(0, 1, 101)
    roc_df, pr_df = {}, {}
    for m in model_cols:
        fpr, tpr, _ = roc_curve(y, preds[m])
        roc_df[m] = curve_on_grid(fpr, tpr, grid)
        prec, rec, _ = precision_recall_curve(y, preds[m])
        pr_df[m] = curve_on_grid(rec, prec, grid)
    c1, c2 = st.columns(2)
    c1.subheader("ROC curves (true vs false positive rate)")
    c1.line_chart(pd.DataFrame(roc_df, index=grid))
    c2.subheader("Precision vs recall")
    c2.line_chart(pd.DataFrame(pr_df, index=grid))

    st.subheader("Calibration")
    st.write(f"Brier score (lower is better): {meta['brier_uncalibrated']:.4f} before "
             f"calibration, {meta['brier_calibrated']:.4f} after.")


def page_predict():
    st.title("Predict and what-if")
    st.write("Enter a customer's details to get a churn probability, then change one thing "
             "to see how the risk moves.")

    defaults = {c: scored[c].mode()[0] for c in CATEGORICAL}
    left, right = st.columns([1, 1])
    cust = {}
    with left:
        st.subheader("Customer profile")
        lo, hi, med = meta["numeric_ranges"]["tenure"]
        cust["tenure"] = st.slider("Tenure (months)", int(lo), int(hi), int(med))
        lo, hi, med = meta["numeric_ranges"]["MonthlyCharges"]
        cust["MonthlyCharges"] = st.number_input("Monthly charges", float(lo), float(hi),
                                                  float(round(med, 2)), 1.0)
        cust["TotalCharges"] = round(cust["tenure"] * cust["MonthlyCharges"], 2)
        st.caption(f"Total charges are estimated as tenure x monthly charges: "
                   f"{cust['TotalCharges']:,.2f}")
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        cust["SeniorCitizen"] = 1 if senior == "Yes" else 0
        for c in CATEGORICAL:
            options = meta["categories"][c]
            cust[c] = st.selectbox(c, options, index=options.index(defaults[c]))

    row = pd.DataFrame([cust])
    p = float(predict_proba(row)[0])
    with right:
        st.subheader("Result")
        st.metric("Churn probability", f"{p:.1%}")
        band = risk_band(p)
        {"High": st.error, "Elevated": st.warning, "Low": st.success}[band](
            f"{band} risk (threshold {threshold:.2f})")
        st.markdown("**Suggestions for review**")
        for tip in suggestions(cust, p):
            st.write("- " + tip)

        st.markdown("**Why this score?**")
        contrib = explain_row(row)
        if contrib is not None:
            contrib = contrib.assign(effect=np.where(contrib["shap"] > 0, "raises risk",
                                                      "lowers risk"))
            st.bar_chart(contrib, x="feature", y="shap", horizontal=True, sort="-shap")
            st.dataframe(contrib[["feature", "effect"]], hide_index=True)
            st.caption("From the selected model before calibration. Longer bars mean a "
                       "bigger push; the scale is the model's internal score, not a probability.")
        elif perm is not None:
            st.info("Per-customer explanations are available for Logistic Regression, Random "
                    "Forest and XGBoost. Showing overall permutation importance instead.")
            st.dataframe(perm.head(8), hide_index=True)

    st.divider()
    st.subheader("What-if simulator")
    change = st.selectbox("Change this feature", [f for f in FEATURES if f != "TotalCharges"])
    new = dict(cust)
    if change in CATEGORICAL:
        options = meta["categories"][change]
        new[change] = st.selectbox("New value", options, index=options.index(cust[change]))
    elif change == "SeniorCitizen":
        new[change] = 1 if st.selectbox("New value", ["No", "Yes"]) == "Yes" else 0
    else:
        lo, hi, _ = meta["numeric_ranges"][change]
        new[change] = st.number_input("New value", float(lo), float(hi), float(cust[change]))
    new["TotalCharges"] = round(new["tenure"] * new["MonthlyCharges"], 2)
    p_new = float(predict_proba(pd.DataFrame([new]))[0])
    w1, w2, w3 = st.columns(3)
    w1.metric("Current risk", f"{p:.1%}")
    w2.metric("Risk after change", f"{p_new:.1%}", f"{(p_new - p) * 100:+.1f} points",
              delta_color="inverse")
    w3.metric("Risk band", risk_band(p_new))
    st.caption("This shows how the model's score moves, which is a starting point for ideas. "
               "It does not prove the change would cause the customer to stay.")


def page_planner():
    st.title("Retention planner")
    st.warning("Every number here except the model's probabilities is an assumption you "
               "choose. The data cannot tell you whether an offer works.")
    a, b, c, d = st.columns(4)
    offer_cost = a.number_input(f"Offer cost per customer ({CUR})", 0.0, 100000.0, 500.0, 50.0)
    cust_value = b.number_input(f"Value of a saved customer ({CUR})", 0.0, 1000000.0, 20000.0, 500.0)
    save_rate = c.slider("Share of churners an offer saves", 1, 100, 25) / 100
    population = d.radio("Customers to plan for", ["Held-out test customers", "All customers"],
                         help="Test customers were not seen by the model, so they give the "
                              "honest picture. 'All' includes customers the model trained on.")
    pool = scored[scored["split"] == "test"] if population.startswith("Held") else scored
    budget = st.number_input("Maximum customers the team can contact", 1, len(pool),
                             min(len(pool), max(1, len(pool) // 5)), 10)

    curve = roi.roi_curve(pool["churn_probability"], offer_cost, cust_value, save_rate,
                          y_true=pool[config.TARGET])
    plan = roi.best_plan(curve, int(budget))
    if plan["contacted"] == 0:
        st.error(plan["message"])
        return

    n = plan["contacted"]
    rand = roi.random_baseline(n, float(pool[config.TARGET].mean()), offer_cost, cust_value,
                               save_rate)
    reached = int(curve.loc[curve["contacted"] == n, "actual_churners_reached"].iloc[0])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best number to contact", f"{n:,}")
    m2.metric("Contact customers with risk of at least", f"{plan['threshold']:.2f}")
    m3.metric("Expected customers saved", f"{plan['expected_saved']:.0f}")
    m4.metric("Expected net gain", money(plan["net_gain"]))
    st.write(f"Contacting the same number of customers at random would give an expected net "
             f"gain of **{money(rand['net_gain'])}**, against **{money(plan['net_gain'])}** "
             f"when the model picks who to call.")
    st.write(f"In the data, {reached:,} of these {n:,} customers actually churned "
             f"({reached / n:.0%}), against {pool[config.TARGET].mean():.0%} across the whole group.")

    step = max(1, len(curve) // 400)
    chart = curve.iloc[::step][["contacted", "net_gain"]].set_index("contacted")
    st.subheader("Net gain by number of customers contacted")
    st.line_chart(chart)
    st.caption("Expected saved = sum of churn probabilities of those contacted x save rate. "
               "Net gain = expected saved x customer value - contacted x offer cost.")


{"Overview": page_overview, "Customer analysis": page_customers, "Segments": page_segments,
 "Model comparison": page_models, "Predict and what-if": page_predict,
 "Retention planner": page_planner}[page]()
