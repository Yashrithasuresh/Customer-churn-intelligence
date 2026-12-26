# Customer Churn Intelligence

Predict which telecom customers will leave, understand why, group them into segments, and
decide how many to contact given an assumed offer cost and customer value.

Built on the IBM Telco Customer Churn dataset (7,043 customers, 21 columns).

## What is in it

| Part | What it does | File |
|---|---|---|
| Data cleaning | Fixes blank `TotalCharges`, encodes the `Churn` target, stratified 80/20 split | `src/data.py` |
| EDA | 10 charts: churn by contract, tenure, charges, services and more | `src/eda.py` |
| Modeling | Logistic Regression, Random Forest, XGBoost, MLP neural network; class-imbalance handling; cross-validated tuning; sigmoid calibration | `src/train.py` |
| Explainability | Permutation importance and SHAP on held-out data | `src/explain.py` |
| Segmentation | K-Means segments with a suggested action each | `src/segment.py` |
| Retention ROI | Best number of customers to contact for assumed costs | `src/roi.py` |
| Dashboard | 6-page Streamlit app including a what-if simulator | `app/app.py` |

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows;  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```
python run_all.py               # EDA, training, explainability, segments (about 1 minute)
streamlit run app/app.py        # open the dashboard
python -m pytest -q             # optional sanity tests
```

`run_all.py --fast` gives a quicker, rougher run. Trained models are saved in `models/`
and charts in `reports/`. Re-run `run_all.py` on your own machine so the saved model matches
your library versions.

## How the modeling avoids common mistakes

- **No leakage:** the data is split first. Scaling and encoding sit inside each scikit-learn
  Pipeline, so they are fitted on training data only, including inside cross-validation folds.
- **Imbalance:** about 26.5% of customers churn, so accuracy is misleading. Models use class
  weights and are compared on recall, precision, F1, ROC-AUC and PR-AUC.
- **Honest model choice:** the model is picked on cross-validated PR-AUC from training data.
  The test set is scored once and never used to choose.
- **Calibration:** the selected model is calibrated so its probabilities can be read as risks.
  The default threshold is the best-F1 cutoff on training folds, adjustable in the dashboard.

## Example results from the build run

These come from one run on the real dataset (test split of 1,409 customers, default
threshold 0.325 for the calibrated row). Your numbers may differ slightly; report the ones
your own run prints.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.504 | 0.783 | 0.614 | 0.842 | 0.633 |
| Random Forest | 0.535 | 0.781 | 0.635 | 0.843 | 0.653 |
| XGBoost | 0.509 | 0.789 | 0.618 | 0.845 | 0.661 |
| Neural Network (MLP) | 0.616 | 0.527 | 0.568 | 0.829 | 0.604 |
| XGBoost (calibrated) | 0.542 | 0.759 | 0.633 | 0.845 | 0.663 |

The first four rows use a 0.5 cutoff, so their precision and recall are not directly
comparable with the calibrated row. PR-AUC and ROC-AUC do not depend on the cutoff.

Strongest drivers on held-out data: tenure, contract type, tech support, internet service.
Calibration lowered the Brier score from 0.163 to 0.136.

## Dashboard pages

1. **Overview:** customers, churn rate, predicted high-risk count, risk distribution, test metrics.
2. **Customer analysis:** churn by category and tenure, plus a filterable, downloadable high-risk list.
3. **Segments:** each segment's profile and suggested action.
4. **Model comparison:** metrics table, confusion matrix, ROC and precision-recall curves, calibration.
5. **Predict and what-if:** enter a customer, get the probability, reasons and suggestions, then change one feature.
6. **Retention planner:** set offer cost, customer value and save rate; get the best number to contact.

## Limitations (say these in your presentation)

- The dataset is a public sample, so results may not transfer to a real company without validation.
- The model predicts risk. It does not show that an offer will stop a customer leaving.
- Offer cost, customer value and save rate in the planner are assumptions, not findings.
- Rule-based suggestions and segment names are simple heuristics for a person to review.
- The app scores customers you enter or load; it is not a streaming, real-time system.

## Folder structure

```
churn_intelligence/
  app/app.py            Streamlit dashboard
  src/                  data, features, train, explain, segment, roi, eda, make_sample_data
  tests/                sanity tests
  data/                 dataset (see data/README.md)
  models/               saved models and tables (created by training)
  reports/              charts (created by eda and explain)
  run_all.py            one command for the whole pipeline
  requirements.txt
```
