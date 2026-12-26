"""Exploratory charts. Run from the project root:  python -m src.eda"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import config, data


def tenure_bands(s):
    return pd.cut(s, bins=[-1, 6, 12, 24, 48, 100], labels=["0-6", "7-12", "13-24", "25-48", "49+"])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None)
    args = parser.parse_args(argv)

    config.ensure_dirs()
    df = data.load_clean(args.data)
    sns.set_theme(style="whitegrid")
    rate = df[config.TARGET].mean()
    print(f"{len(df)} customers, overall churn rate {rate:.1%}")

    # 1. Class balance
    fig, ax = plt.subplots(figsize=(4, 4))
    counts = df[config.TARGET].map({0: "Stayed", 1: "Churned"}).value_counts()
    ax.bar(counts.index, counts.values, color=["#3b6ea5", "#c0504d"])
    ax.set_title(f"Class balance (churn rate {rate:.1%})")
    fig.tight_layout()
    fig.savefig(config.EDA_DIR / "01_class_balance.png", dpi=150)
    plt.close(fig)

    # 2. Churn rate by key categorical columns
    for i, col in enumerate(["Contract", "InternetService", "PaymentMethod", "TechSupport"], start=2):
        if col not in df.columns:
            continue
        fig, ax = plt.subplots(figsize=(6, 3.8))
        by = df.groupby(col)[config.TARGET].mean().sort_values()
        ax.barh(by.index, by.values * 100, color="#3b6ea5")
        ax.set_xlabel("Churn rate (%)")
        ax.set_title(f"Churn rate by {col}")
        fig.tight_layout()
        fig.savefig(config.EDA_DIR / f"{i:02d}_churn_by_{col}.png", dpi=150)
        plt.close(fig)

    # 3. Numeric distributions split by churn
    labelled = df.assign(Churn=df[config.TARGET].map({0: "Stayed", 1: "Churned"}))
    for i, col in enumerate(["tenure", "MonthlyCharges", "TotalCharges"], start=6):
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.histplot(data=labelled, x=col, hue="Churn", bins=30, element="step",
                     stat="density", common_norm=False, ax=ax,
                     palette={"Stayed": "#3b6ea5", "Churned": "#c0504d"})
        ax.set_title(f"{col} by churn")
        fig.tight_layout()
        fig.savefig(config.EDA_DIR / f"{i:02d}_{col}_distribution.png", dpi=150)
        plt.close(fig)

    # 4. Tenure bands
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bands = df.assign(band=tenure_bands(df["tenure"])).groupby("band", observed=True)[config.TARGET].mean()
    ax.bar(bands.index.astype(str), bands.values * 100, color="#3b6ea5")
    ax.set_ylabel("Churn rate (%)")
    ax.set_title("Churn rate by tenure band (months)")
    fig.tight_layout()
    fig.savefig(config.EDA_DIR / "09_churn_by_tenure_band.png", dpi=150)
    plt.close(fig)

    # 5. Correlation of numeric columns with churn
    fig, ax = plt.subplots(figsize=(5, 4))
    corr = df[config.NUMERIC_FEATURES + [config.TARGET]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Correlation (numeric columns)")
    fig.tight_layout()
    fig.savefig(config.EDA_DIR / "10_correlation.png", dpi=150)
    plt.close(fig)

    print(f"Saved charts to {config.EDA_DIR}")


if __name__ == "__main__":
    main()
