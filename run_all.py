"""Run the whole pipeline: EDA charts, training, explainability, segmentation.

    python run_all.py              # full run on data/WA_Fn-UseC_-Telco-Customer-Churn.csv
    python run_all.py --fast       # quicker run for a smoke test
    python run_all.py --data path/to/file.csv

Then start the dashboard:  streamlit run app/app.py
"""
import argparse
import time

from src import eda, explain, segment, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="path to the churn CSV")
    parser.add_argument("--fast", action="store_true", help="3-fold CV and smaller models")
    args = parser.parse_args()

    data_args = ["--data", args.data] if args.data else []
    steps = [
        ("1/4 Exploratory charts", lambda: eda.main(data_args)),
        ("2/4 Train and compare models", lambda: train.main(data_args + (["--fast"] if args.fast else []))),
        ("3/4 Explainability (permutation importance and SHAP)", lambda: explain.main(data_args)),
        ("4/4 Customer segments", lambda: segment.main([])),
    ]
    for title, fn in steps:
        print(f"\n=== {title} ===")
        start = time.time()
        fn()
        print(f"(done in {time.time() - start:.0f}s)")
    print("\nAll done. Start the dashboard with:  streamlit run app/app.py")


if __name__ == "__main__":
    main()
