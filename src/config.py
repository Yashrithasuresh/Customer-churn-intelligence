"""Central settings for the churn project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Real dataset (download from Kaggle and place here). Override with the
# CHURN_DATA environment variable or the --data argument of each script.
DATA_PATH = Path(os.environ.get(
    "CHURN_DATA", ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"))

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
EDA_DIR = REPORTS_DIR / "eda"

TARGET = "Churn"
ID_COLUMN = "customerID"
RANDOM_STATE = 42
TEST_SIZE = 0.2

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

FINAL_MODEL = MODELS_DIR / "final_model.joblib"        # calibrated model used by the app
BEST_PIPELINE = MODELS_DIR / "best_pipeline.joblib"    # uncalibrated, used for SHAP
METRICS_CSV = MODELS_DIR / "metrics.csv"
TEST_PREDICTIONS = MODELS_DIR / "test_predictions.csv"
SCORED_CUSTOMERS = MODELS_DIR / "scored_customers.csv"
META_JSON = MODELS_DIR / "meta.json"
SEGMENT_PROFILE = MODELS_DIR / "segment_profile.csv"
PERMUTATION_CSV = REPORTS_DIR / "permutation_importance.csv"


def ensure_dirs() -> None:
    for d in (MODELS_DIR, REPORTS_DIR, EDA_DIR):
        d.mkdir(parents=True, exist_ok=True)
