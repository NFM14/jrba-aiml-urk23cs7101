"""Task 1 - Load, clean and explore the Malligai Fibernet customer data.

Usage:  python prep.py [path]      (default: data/customers.csv)
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")  # no window needed - we only save PNG files
import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_PATH = "data/customers.csv"
OUT_DIR = "out"
INT_COLUMNS = ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]


def load_raw(path):
    """Read every value as text, so nothing is changed before cleaning."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (Claude), checked by me
def clean_with_report(raw):
    """Apply rules R1-R8 and also return how many rows each rule removed."""
    columns = list(raw.columns)
    df = raw.copy()  # never change the caller's DataFrame
    removed = {"R4": 0, "R5": 0, "R6": 0}

    # R1 - strip spaces at the start and end of every value
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    # R2 - plan and area_type in Title case
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3 - monthly_fee as a whole number ("Rs 1,099" -> 1099)
    fee = (df["monthly_fee"]
           .str.replace(r"(?i)rs\.?", "", regex=True)
           .str.replace(",", "", regex=False)
           .str.strip())
    df["monthly_fee"] = pd.to_numeric(fee).astype(int)

    # R4 - churned Yes/No -> 1/0, drop anything else (outcome not known yet)
    churn = df["churned"].str.lower().map({"yes": 1, "no": 0})
    before = len(df)
    df = df[churn.notna()].copy()
    df["churned"] = churn[churn.notna()].astype(int)
    removed["R4"] = before - len(df)

    # R5 - drop repeated customer_id rows, keep the first one
    before = len(df)
    df = df.drop_duplicates(subset="customer_id", keep="first")
    removed["R5"] = before - len(df)

    # R6 - tenure_months must be a whole number >= 1
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    keep = tenure.notna() & (tenure >= 1) & (tenure == tenure.round())
    before = len(df)
    df = df[keep].copy()
    df["tenure_months"] = tenure[keep].astype(int)
    removed["R6"] = before - len(df)

    # R7 - avg_speed_mbps as a number; missing stays NaN (filled later, on training rows only)
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8 - count columns as int, original column order, index 0..n-1
    for col in INT_COLUMNS:
        df[col] = pd.to_numeric(df[col]).astype(int)

    return df[columns].reset_index(drop=True), removed


def clean_customers(raw):
    """Return a NEW cleaned DataFrame (the input is not changed)."""
    clean, _ = clean_with_report(raw)
    return clean


def churn_rate_by(df, column):
    """Churn rate in % for each value of `column`, 1 decimal, sorted A-Z / smallest first."""
    rate = df.groupby(column)["churned"].mean() * 100
    return rate.round(1).sort_index()


def save_eda_chart(df, path):
    """Two bar charts side by side: churn % by payment_mode and by support_calls_last_3m."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, colour in [(axes[0], "payment_mode", "#2b6cb0"),
                            (axes[1], "support_calls_last_3m", "#c05621")]:
        rate = churn_rate_by(df, col)
        bars = ax.bar(rate.index.astype(str), rate.values, color=colour)
        ax.bar_label(bars, fmt="%.1f")
        ax.set_title(f"Churn % by {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Churn rate (%)")
        ax.set_ylim(0, max(rate.values) * 1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_tenure_chart(df, path):
    """Extra chart for the Report: churn % by tenure band."""
    bands = pd.cut(df["tenure_months"], bins=[0, 6, 12, 24, 36, 1000],
                   labels=["1-6", "7-12", "13-24", "25-36", "37+"])
    rate = (df.groupby(bands, observed=False)["churned"].mean() * 100).round(1)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(rate.index.astype(str), rate.values, color="#2f855a")
    ax.bar_label(bars, fmt="%.1f")
    ax.set_ylim(0, rate.max() * 1.15)
    ax.set_title("Churn % by tenure (months)")
    ax.set_xlabel("tenure_months band")
    ax.set_ylabel("Churn rate (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else DEFAULT_PATH

    raw = load_raw(path)
    clean, removed = clean_with_report(raw)

    os.makedirs(OUT_DIR, exist_ok=True)
    clean.to_csv(os.path.join(OUT_DIR, "customers_clean.csv"), index=False)
    save_eda_chart(clean, os.path.join(OUT_DIR, "eda.png"))
    save_tenure_chart(clean, os.path.join(OUT_DIR, "churn_by_tenure.png"))
    pd.Series(removed, name="rows_removed").to_csv(os.path.join(OUT_DIR, "rows_removed.csv"))

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {int(clean['avg_speed_mbps'].isna().sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
