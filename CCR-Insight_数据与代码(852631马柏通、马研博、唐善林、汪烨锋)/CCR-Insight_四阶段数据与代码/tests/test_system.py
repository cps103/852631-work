"""端到端服务、异常处理与 bundle 测试。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import config
from src.cli import run_cli
from src.errors import BundleLoadError
from src.predict import load_bundle, predict, predict_batch


@pytest.fixture(scope="module")
def bundle():
    return load_bundle()


def valid_record():
    return {
        "Company": "TRANSUNION INTERMEDIATE HOLDINGS, INC.",
        "Issue": "Incorrect information on your report",
        "Sub-issue": "Account status incorrect",
        "has_public_response": 0,
    }


def test_bundle_contains_version_metadata(bundle):
    required = {
        "model", "encoder", "conformal_threshold", "feature_version",
        "model_version", "model_name", "default_values", "training_rows",
    }
    assert required.issubset(bundle)
    assert bundle["training_rows"] == 67
    assert 0 <= bundle["conformal_threshold"] <= 1
    assert bundle["encoder"].n_features == 14


def test_valid_record_returns_complete_contract(bundle):
    out = predict(valid_record(), bundle, request_id="t-valid")
    assert out["request_id"] == "t-valid"
    assert out["decision"] in {"PREDICT", "ABSTAIN"}
    for key in [
        "decision", "label", "label_name", "probability", "predictive_set",
        "reason", "error_code", "defaults_used", "unseen_levels",
        "model_name", "model_version", "feature_version",
    ]:
        assert key in out
    json.dumps(out, ensure_ascii=False)


def test_missing_required_field_abstains_without_crash(bundle):
    rec = valid_record()
    rec.pop("Issue")
    out = predict(rec, bundle)
    assert out["decision"] == "ABSTAIN"
    assert out["error_code"] == "MISSING_REQUIRED_FIELD"
    assert out["label"] is None
    assert out["predictive_set"] == [0, 1]


def test_empty_value_abstains(bundle):
    rec = {**valid_record(), "Sub-issue": "   "}
    out = predict(rec, bundle)
    assert out["decision"] == "ABSTAIN"
    assert out["error_code"] == "EMPTY_REQUIRED_FIELD"


def test_wrong_type_abstains(bundle):
    rec = {**valid_record(), "Company": ["TRANSUNION"]}
    out = predict(rec, bundle)
    assert out["decision"] == "ABSTAIN"
    assert out["error_code"] == "INVALID_FIELD_TYPE"


def test_unseen_category_abstains_and_lists_levels(bundle):
    rec = {
        "Company": "brand new company",
        "Issue": "brand new issue",
        "Sub-issue": "brand new sub-issue",
        "has_public_response": 0,
    }
    out = predict(rec, bundle)
    assert out["decision"] == "ABSTAIN"
    assert out["error_code"] == "UNSEEN_CATEGORY"
    assert len(out["unseen_levels"]) == 3
    assert out["probability"] is None


def test_overlong_input_abstains(bundle):
    rec = {**valid_record(), "Issue": "A" * 10000}
    out = predict(rec, bundle)
    assert out["decision"] == "ABSTAIN"
    assert out["error_code"] == "OVERLONG_FIELD"


def test_sql_injection_is_not_executed(bundle):
    rec = {**valid_record(), "Company": "x'; DROP TABLE complaints; --"}
    out = predict(rec, bundle)
    assert out["decision"] == "ABSTAIN"
    assert out["error_code"] == "SUSPICIOUS_INPUT"
    assert out["label"] is None


def test_script_injection_is_not_executed(bundle):
    rec = {**valid_record(), "Issue": "<script>alert(1)</script>"}
    out = predict(rec, bundle)
    assert out["decision"] == "ABSTAIN"
    assert out["error_code"] == "SUSPICIOUS_INPUT"


def test_optional_field_missing_uses_default_and_records_it(bundle):
    rec = valid_record()
    rec.pop("has_public_response")
    out = predict(rec, bundle)
    assert out["defaults_used"] == ["has_public_response"]
    assert out["decision"] in {"PREDICT", "ABSTAIN"}


def test_invalid_optional_value_abstains(bundle):
    rec = {**valid_record(), "has_public_response": "maybe"}
    out = predict(rec, bundle)
    assert out["decision"] == "ABSTAIN"
    assert out["error_code"] == "INVALID_OPTIONAL_VALUE"


def test_non_dict_record_abstains(bundle):
    out = predict("not a dict", bundle)
    assert out["decision"] == "ABSTAIN"
    assert out["error_code"] == "INVALID_RECORD_TYPE"


def test_input_record_is_not_mutated(bundle):
    rec = valid_record()
    before = dict(rec)
    predict(rec, bundle)
    assert rec == before


def test_prediction_is_deterministic(bundle):
    rec = {**valid_record(), "has_public_response": 1}
    out1 = predict(rec, bundle, request_id="same")
    out2 = predict(rec, bundle, request_id="same")
    assert out1 == out2


def test_batch_continues_after_invalid_rows(bundle):
    records = [valid_record(), {}, {"Company": "X", "Issue": "Y", "Sub-issue": "Z"}, valid_record()]
    out = predict_batch(records, bundle)
    assert len(out) == 4
    assert out[1]["decision"] == "ABSTAIN"
    assert out[2]["decision"] == "ABSTAIN"


def test_missing_bundle_raises_clear_error(tmp_path: Path):
    with pytest.raises(BundleLoadError) as e:
        load_bundle(tmp_path / "missing.joblib")
    assert e.value.code == "BUNDLE_NOT_FOUND"


def test_corrupt_bundle_raises_clear_error(tmp_path: Path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a joblib file")
    with pytest.raises(BundleLoadError) as e:
        load_bundle(bad)
    assert e.value.code == "BUNDLE_CORRUPT"


def test_cli_handles_malformed_json_line(tmp_path: Path, bundle):
    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    inp.write_text(json.dumps(valid_record(), ensure_ascii=False) + "\nNOT-JSON\n{}", encoding="utf-8")
    rows = run_cli(inp, out)
    assert len(rows) == 3
    assert rows[1]["error_code"] == "MALFORMED_JSON"
    assert rows[2]["error_code"] == "MISSING_REQUIRED_FIELD"
    assert out.exists()
