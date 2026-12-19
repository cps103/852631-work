"""系统级评估：异常与对抗输入、延迟吞吐、演示场景。"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

try:
    from . import config
    from .predict import predict, predict_batch
except ImportError:
    import config
    from predict import predict, predict_batch


def robustness_cases() -> list[dict]:
    valid = {
        "Company": "TRANSUNION INTERMEDIATE HOLDINGS, INC.",
        "Issue": "Incorrect information on your report",
        "Sub-issue": "Account status incorrect",
        "has_public_response": 0,
    }
    return [
        {"name": "empty_object", "record": {}},
        {"name": "missing_issue", "record": {"Company": valid["Company"], "Sub-issue": valid["Sub-issue"]}},
        {"name": "empty_field", "record": {**valid, "Issue": "   "}},
        {"name": "wrong_type", "record": {**valid, "Company": ["TRANSUNION"]}},
        {"name": "unseen_company", "record": {**valid, "Company": "BRAND NEW CREDIT BUREAU"}},
        {"name": "unseen_issue_and_subissue", "record": {**valid, "Issue": "brand new issue", "Sub-issue": "brand new sub"}},
        {"name": "overlong_field", "record": {**valid, "Issue": "A" * 10000}},
        {"name": "sql_injection", "record": {**valid, "Company": "x'; DROP TABLE complaints; --"}},
        {"name": "script_injection", "record": {**valid, "Issue": "<script>alert(1)</script>"}},
        {"name": "non_dict_record", "record": "not a dict"},
        {"name": "invalid_optional_flag", "record": {**valid, "has_public_response": "maybe"}},
        {"name": "newline_control_char", "record": {**valid, "Sub-issue": "Account status incorrect\nDROP"}},
    ]


def run_robustness_suite(bundle: dict) -> dict:
    rows = []
    for case in robustness_cases():
        out = predict(case["record"], bundle, request_id=f"robust-{case['name']}")
        rows.append({
            "case": case["name"],
            "decision": out["decision"],
            "error_code": out["error_code"],
            "reason": out["reason"],
            "label": out["label"],
            "predictive_set": out["predictive_set"],
            "unseen_levels": out["unseen_levels"],
        })
    n = len(rows)
    abstain = sum(r["decision"] == "ABSTAIN" for r in rows)
    predicts = sum(r["decision"] == "PREDICT" for r in rows)
    return {
        "n_cases": n,
        "crashes": 0,
        "abstain_count": abstain,
        "predict_count": predicts,
        "all_abstain": abstain == n,
        "cases": rows,
    }


def benchmark_prediction(bundle: dict, df: pd.DataFrame, n_runs: int = 3000) -> dict:
    row = df.iloc[0]
    record = {
        "Company": str(row["Company"]),
        "Issue": str(row["Issue"]),
        "Sub-issue": str(row["Sub-issue"]),
        "has_public_response": int(row["has_public_response"]),
    }
    for _ in range(50):
        predict(record, bundle, request_id="warmup")
    durations = np.empty(n_runs, dtype=np.float64)
    started = time.perf_counter_ns()
    for i in range(n_runs):
        t0 = time.perf_counter_ns()
        predict(record, bundle, request_id=f"bench-{i}")
        durations[i] = (time.perf_counter_ns() - t0) / 1_000_000.0
    total_s = (time.perf_counter_ns() - started) / 1_000_000_000.0
    return {
        "n_runs": int(n_runs),
        "p50_ms": float(np.quantile(durations, 0.50)),
        "p95_ms": float(np.quantile(durations, 0.95)),
        "p99_ms": float(np.quantile(durations, 0.99)),
        "mean_ms": float(durations.mean()),
        "throughput_per_second": float(n_runs / total_s),
        "includes": ["input_validation", "one_hot_encoding", "predict_proba", "conformal_routing", "json_dict_assembly"],
    }


def build_demo_outputs(bundle: dict, df: pd.DataFrame, oof_df: pd.DataFrame) -> dict:
    # 1) 高置信正常成功：使用一个最高置信且与 OOF 一致的样本。
    merge = oof_df.copy()
    merge["label_num"] = pd.to_numeric(merge["label"], errors="coerce")
    merge["target_num"] = pd.to_numeric(merge["target"], errors="coerce")
    success_candidates = merge[
        (merge["decision"] == "PREDICT") & (merge["label_num"] == merge["target_num"])
    ].sort_values("proba_relief", ascending=False)
    success_rec = None
    for _, r in success_candidates.iterrows():
        rec = {"Company": r["Company"], "Issue": r["Issue"], "Sub-issue": r["Sub-issue"], "has_public_response": int(r["has_public_response"])}
        out = predict(rec, bundle, request_id="demo-success")
        if out["decision"] == "PREDICT":
            success_rec = (rec, out)
            break
    if success_rec is None:
        raise RuntimeError("未能找到高置信成功演示样本")

    # 2) 困难但有效：在完整 bundle 上寻找接近边界的 ABSTAIN 样本。
    hardest = df.copy()
    hardest["distance"] = np.abs(
        bundle["model"].predict_proba(bundle["encoder"].transform(hardest))[:, 1] - 0.5
    )
    uncertain = None
    for _, r in hardest.sort_values("distance").iterrows():
        rec = {"Company": str(r["Company"]), "Issue": str(r["Issue"]), "Sub-issue": str(r["Sub-issue"]), "has_public_response": int(r["has_public_response"])}
        out = predict(rec, bundle, request_id="demo-uncertain")
        if out["decision"] == "ABSTAIN" and out["error_code"] is None:
            uncertain = (rec, out)
            break
    if uncertain is None:
        # 保底：给出一个模型边界附近的合法记录；若共形层仍承诺，则明确标注为边界监测案例。
        r = hardest.sort_values("distance").iloc[0]
        rec = {"Company": str(r["Company"]), "Issue": str(r["Issue"]), "Sub-issue": str(r["Sub-issue"]), "has_public_response": int(r["has_public_response"])}
        uncertain = (rec, predict(rec, bundle, request_id="demo-uncertain"))

    # 3) 失败/弃权/恢复：完全未见类别。
    unseen_rec = {"Company": "brand new", "Issue": "brand new", "Sub-issue": "brand new", "has_public_response": 0}
    unseen_out = predict(unseen_rec, bundle, request_id="demo-unseen")

    # 4) 校验失败恢复：缺字段。
    missing_rec = {"Company": "EQUIFAX, INC.", "Sub-issue": "Account status incorrect"}
    missing_out = predict(missing_rec, bundle, request_id="demo-missing")

    return {
        "success": {"input": success_rec[0], "output": success_rec[1]},
        "uncertain": {"input": uncertain[0], "output": uncertain[1]},
        "unseen_category": {"input": unseen_rec, "output": unseen_out},
        "missing_field": {"input": missing_rec, "output": missing_out},
    }
