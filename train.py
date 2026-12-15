"""Task 2 - Train, compare and check the churn models.

Usage:  python train.py
"""
import json
import os
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import prep

DATA_PATH = "data/customers.csv"
OUT_DIR = "out"

# customer_id, area and area_type are NOT features (MFN policy: offers must not
# depend on where a customer lives). final_bill_raised is NOT a feature (leakage).
NUMERIC = ["tenure_months", "monthly_fee", "avg_speed_mbps",
           "outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    """75/25 stratified split -> X_train, X_test, y_train, y_test."""
    return train_test_split(df[features], df[TARGET], test_size=0.25,
                            stratify=df[TARGET], random_state=42)


# AI-assisted (Claude), checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Imputer + scaler for numbers, one-hot for text, then the model.
    Everything is inside one Pipeline, so .fit(X_train, y_train) learns the
    medians, scaling and categories from the training rows only."""
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_steps, list(numeric)),
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical)),
    ])
    return Pipeline([("prep", preprocess), ("model", model)])


def evaluate(pipe, X_test, y_test):
    """Accuracy, precision, recall, F1 (class 1) rounded to 3 decimals + confusion matrix."""
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "recall": round(recall_score(y_test, pred, zero_division=0), 3),
        "f1": round(f1_score(y_test, pred, zero_division=0), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


# AI-assisted (Claude), checked by me
def group_report(y_true, y_pred, groups):
    """One row per group (sorted A-Z): customers, actual_churn_pct,
    predicted_churn_pct (1 decimal) and recall (3 decimals, 0.0 if no churners)."""
    data = pd.DataFrame({"y": list(y_true), "pred": list(y_pred), "group": list(groups)})
    rows = {}
    for name, part in data.groupby("group", sort=True):
        churners = part[part["y"] == 1]
        recall = (churners["pred"] == 1).mean() if len(churners) else 0.0
        rows[name] = {
            "customers": len(part),
            "actual_churn_pct": round(part["y"].mean() * 100, 1),
            "predicted_churn_pct": round(part["pred"].mean() * 100, 1),
            "recall": round(float(recall), 3),
        }
    report = pd.DataFrame.from_dict(rows, orient="index")
    report.index.name = "group"
    return report.sort_index()


def make_models():
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }


def print_result(name, m):
    print(f"{name:<20} acc={m['accuracy']:.3f}  prec={m['precision']:.3f}  "
          f"rec={m['recall']:.3f}  f1={m['f1']:.3f}  confusion={m['confusion']}")


def main(argv=None):
    df = prep.clean_customers(prep.load_raw(DATA_PATH))
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train rows: {len(X_train)}  Test rows: {len(X_test)}  "
          f"Test churners: {int(y_test.sum())}")
    print()

    results = {}
    pipes = {}
    for name, model in make_models().items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        pipes[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)
        print_result(name, results[name])

    # 5-fold cross-validation on the TRAINING rows only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced")),
        X_train, y_train, cv=cv, scoring="f1")
    print()
    print(f"5-fold CV F1 (logistic_balanced, training rows): "
          f"{scores.mean():.3f} +/- {scores.std():.3f}")

    # Leakage experiment: add final_bill_raised as a third categorical feature
    leak_cat = CATEGORICAL + ["final_bill_raised"]
    Xl_train, Xl_test, yl_train, yl_test = split_data(df, NUMERIC + leak_cat)
    leak_pipe = build_pipeline(LogisticRegression(max_iter=1000),
                               categorical=leak_cat).fit(Xl_train, yl_train)
    results["leakage_logistic_final_bill_raised"] = evaluate(leak_pipe, Xl_test, yl_test)
    print()
    print("LEAKAGE RUN (logistic + final_bill_raised) - do NOT use:")
    print_result("leakage", results["leakage_logistic_final_bill_raised"])

    # Fairness check by area_type (area_type is NOT a feature)
    groups = df.loc[X_test.index, "area_type"]
    report = group_report(y_test, pipes["logistic_balanced"].predict(X_test), groups)
    print()
    print("Group report - logistic_balanced on the test set:")
    print(report.to_string())

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
