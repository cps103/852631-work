"""数据、编码与基线测试。"""
from __future__ import annotations

import numpy as np

from src import config
from src.conformal import calibrate_threshold, make_prediction_set
from src.data_loader import load_clean, load_raw
from src.evaluate import _conditional_frequency_predict, _rule_predict_issue
from src.features import FeatureEncoder
from src.models import MajorityBaseline


def test_raw_xlsx_has_68_records_and_16_columns():
    raw = load_raw()
    assert len(raw) == 68
    assert raw.shape[1] == 16 + 1  # 16 个原始列 + _ragged 标记


def test_cleaning_keeps_67_records_and_expected_class_balance():
    df = load_clean()
    assert len(df) == 67
    assert int(df["target"].sum()) == 36
    assert int((df["target"] == 0).sum()) == 31


def test_company_distribution_and_relief_rates_match_phase2():
    df = load_clean()
    counts = df["Company"].value_counts().to_dict()
    assert counts["Experian Information Solutions Inc."] == 25
    assert counts["TRANSUNION INTERMEDIATE HOLDINGS, INC."] == 21
    assert counts["EQUIFAX, INC."] == 21
    rates = df.groupby("Company")["target"].mean()
    assert abs(float(rates["Experian Information Solutions Inc."]) - 1 / 25) < 1e-12
    assert abs(float(rates["TRANSUNION INTERMEDIATE HOLDINGS, INC."]) - 20 / 21) < 1e-12
    assert abs(float(rates["EQUIFAX, INC."]) - 15 / 21) < 1e-12


def test_single_zip_state_web_and_missing_narratives():
    df = load_clean()
    assert set(df["State"]) == {"TN"}
    assert set(df["ZIP code"]) == {"38141"}
    assert set(df["Submitted via"]) == {"Web"}
    assert (df["Consumer complaint narrative"].fillna("").str.strip() == "").all()


def test_encoder_is_deterministic_and_has_14_binary_features():
    df = load_clean()
    enc1 = FeatureEncoder().fit(df)
    enc2 = FeatureEncoder().fit(df)
    X1 = enc1.transform(df)
    X2 = enc2.transform(df)
    assert enc1.n_features == 14
    assert enc1.feature_names() == enc2.feature_names()
    assert np.array_equal(X1, X2)
    assert X1.sum(axis=1).min() >= 3  # 至少命中 3 个必需类别特征


def test_unseen_category_is_detected_and_encoded_as_zero():
    df = load_clean()
    enc = FeatureEncoder().fit(df)
    rec = {
        "Company": "NEW COMPANY",
        "Issue": "Incorrect information on your report",
        "Sub-issue": "Account status incorrect",
        "has_public_response": 0,
    }
    X, defaults, unseen = enc.transform_one(rec)
    assert X.shape == (1, 14)
    assert "Company=NEW COMPANY" in unseen
    assert defaults == []


def test_majority_baseline_accuracy_matches_report():
    df = load_clean()
    y = df["target"].to_numpy()
    model = MajorityBaseline().fit(np.zeros((len(y), 1)), y)
    pred = model.predict(np.zeros((len(y), 1)))
    assert abs(float((pred == y).mean()) - 36 / 67) < 1e-12


def test_rule_baseline_reproduces_reported_negative_result():
    df = load_clean()
    pred = _rule_predict_issue(df["Issue"])
    assert abs(float((pred == df["target"]).mean()) - 24 / 67) < 1e-12


def test_conditional_frequency_baseline_is_strong_floor():
    df = load_clean()
    pred = np.zeros(len(df), dtype=int)
    for i in range(len(df)):
        train = df.drop(index=i)
        pred[i] = _conditional_frequency_predict(train, df.iloc[[i]])[0]
    assert abs(float((pred == df["target"]).mean()) - 59 / 67) < 1e-12


def test_conformal_threshold_rounding_and_prediction_set():
    cal = calibrate_threshold([0.01] * 10 + [0.245586] * 5 + [0.99] * 5, alpha=0.20)
    assert cal["served_q"] >= cal["raw_q"]
    assert make_prediction_set(0.99, 0.246) == [1]
    assert make_prediction_set(0.01, 0.246) == [0]
    assert make_prediction_set(0.50, 0.246) == []
