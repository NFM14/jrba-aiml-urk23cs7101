from pathlib import Path

import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733

# ---- my own tests below ----
def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_unknown_answer_raises_keyerror():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])




def test_split_and_scale_fits_scaler_on_training_rows_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    a, b, c, d, s = ml_utils.split_and_scale(X, y)
    assert (len(a), len(b), sum(d)) == (30, 10, 3)
    # if the scaler saw only the training rows, the training means are exactly 0
    assert [round(v, 6) for v in a.mean(axis=0)] == [0.0, 0.0]




def test_apply_threshold_custom_threshold():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0] 



def test_confusion_counts_false_positive_and_false_negative():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)



def test_precision_recall_values():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.precision_recall(y_true, y_pred) == (0.667, 0.5)


def test_precision_recall_no_zero_division():
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)



def test_f1_is_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0

# ---------- prep.py ----------

def test_clean_customers_does_not_change_input():
    raw = prep.load_raw("data/customers.csv")
    copy = raw.copy()
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, copy)


def test_clean_customers_values_and_types(customers):
    assert list(customers.columns) == list(prep.load_raw("data/customers.csv").columns)
    assert customers.loc[0, "customer_id"] == "MFN1001"
    assert customers.loc[599, "customer_id"] == "MFN1609"
    assert int(customers["churned"].sum()) == 158
    assert set(customers["plan"]) == {"Basic", "Plus", "Pro"}
    assert set(customers["payment_mode"]) == {"AutoPay", "Cash", "UPI"}
    assert customers["monthly_fee"].dtype.kind == "i"
    assert customers["tenure_months"].min() >= 1
    assert int(customers["avg_speed_mbps"].isna().sum()) == 31


def test_churn_rate_by_payment_mode(customers):
    rate = prep.churn_rate_by(customers, "payment_mode")
    assert rate.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}


def test_prep_main_prints_and_writes_files(tmp_path, monkeypatch, capsys):
    data = Path("data/customers.csv").resolve()
    monkeypatch.chdir(tmp_path)
    assert prep.main([str(data)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == ["Raw rows: 621", "Clean rows: 600", "Churn rate: 26.3%",
                   "Missing avg_speed_mbps: 31"]
    assert (tmp_path / "out" / "customers_clean.csv").exists()
    assert (tmp_path / "out" / "eda.png").exists()


# ---------- train.py ----------

def test_features_have_no_ids_area_or_leakage():
    for bad in ["customer_id", "area", "area_type", "final_bill_raised", "churned"]:
        assert bad not in train.FEATURES


def test_split_data_sizes(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert (len(X_train), len(X_test), int(y_test.sum())) == (450, 150, 40)


def test_logistic_balanced_results(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.LogisticRegression(max_iter=1000, class_weight="balanced")
    result = train.evaluate(train.build_pipeline(model).fit(X_train, y_train), X_test, y_test)
    assert result["recall"] == 0.6
    assert result["confusion"] == [[78, 32], [16, 24]]


def test_group_report_small_example():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert list(report.index) == ["A", "B"]
    assert report.loc["A"].tolist() == [2, 0.0, 50.0, 0.0]
    assert report.loc["B"].tolist() == [3, 100.0, 66.7, 0.667]


# ---------- tickets.py ----------

@pytest.fixture(scope="module")
def ticket_model():
    return tickets.train_and_evaluate(pd.read_csv("data/tickets.csv"))


def test_clean_text_examples():
    assert tickets.clean_text(" NET not working!!! Since 9AM... ") == "net not working since 9am"
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"


def test_ticket_metrics(ticket_model):
    model, metrics, X_test, y_test = ticket_model
    assert len(X_test) == 60
    assert metrics == {"accuracy": 0.967, "macro_f1": 0.963}


def test_top_words(ticket_model):
    model = ticket_model[0]
    assert tickets.top_words(model, "no_connection", 3) == ["internet", "no", "no internet"]


def test_predict_ticket_unsure_goes_to_human(ticket_model):
    category, p = tickets.predict_ticket(ticket_model[0], "இணையம் வேலை செய்யவில்லை")
    assert category == "needs_human"
    assert p < 0.5


def test_tickets_main_without_text_shows_usage(capsys):
    assert tickets.main([]) == 1
    captured = capsys.readouterr()
    assert captured.err.strip() == 'Usage: python tickets.py "<ticket text>"'


def test_tickets_main_prints_category(capsys):
    assert tickets.main(["bill amount double this month"]) == 0
    assert capsys.readouterr().out.strip() == "billing (1.00)"
