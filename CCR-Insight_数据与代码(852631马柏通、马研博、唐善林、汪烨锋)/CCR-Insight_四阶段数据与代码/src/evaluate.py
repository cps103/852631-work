"""评估：五项方案 LOOCV、置信区间、共形指标与消融。"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut

try:
    from . import config
    from .features import FeatureEncoder
    from .models import make_model
except ImportError:
    import config
    from features import FeatureEncoder
    from models import make_model


def classification_metrics(y_true, y_pred, y_prob=None) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }
    if y_prob is not None and len(set(y_true.tolist())) == 2:
        out["auc"] = float(roc_auc_score(y_true, np.asarray(y_prob, dtype=float)))
    else:
        out["auc"] = None
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return out


def bootstrap_ci(correct_flags, n_boot: int = config.N_BOOTSTRAP, seed: int = config.RANDOM_SEED) -> dict:
    arr = np.asarray(correct_flags, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)])
    return {
        "mean": float(arr.mean()),
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
    }


def _conditional_frequency_predict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """按 Company 统计训练折救济率，>=0.5 预测 1，未知公司回退训练多数类。"""
    global_majority = int(train_df["target"].mean() >= 0.5)
    rates = train_df.groupby("Company")["target"].mean().to_dict()
    return np.asarray([int(rates.get(c, global_majority) >= 0.5) for c in test_df["Company"]], dtype=int)


def _rule_predict_issue(issue_series: pd.Series) -> np.ndarray:
    hits = {
        "Improper use of your report",
        "Credit inquiries on your report that you don't recognize",
    }
    return np.asarray([int(x in hits) for x in issue_series.astype(str)], dtype=int)


def loocv_all(df: pd.DataFrame, *, feature_columns: list[str] | None = None, models: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """在同一 LOOCV 折序列上评估各候选方案，每折重拟编码器。"""
    cols = list(feature_columns or config.MODEL_FEATURES)
    y = df["target"].to_numpy(dtype=int)
    loo = LeaveOneOut()
    wanted = models or [
        "majority",
        "rule",
        "conditional_frequency",
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "gradient_boosting",
    ]
    metrics_rows: list[dict] = []
    oof_store: dict[str, dict] = {}
    for name in wanted:
        t0 = time.perf_counter()
        pred = np.zeros(len(y), dtype=int)
        prob = np.zeros(len(y), dtype=float)
        for train_idx, test_idx in loo.split(df):
            train_df = df.iloc[train_idx]
            test_df = df.iloc[test_idx]
            if name == "majority":
                p = float(train_df["target"].mean())
                prob[test_idx] = p
                pred[test_idx] = int(p >= 0.5)
            elif name == "rule":
                p = _rule_predict_issue(test_df["Issue"])
                pred[test_idx] = p
                prob[test_idx] = p.astype(float)
            elif name == "conditional_frequency":
                p = _conditional_frequency_predict(train_df, test_df)
                pred[test_idx] = p
                prob[test_idx] = p.astype(float)
            else:
                enc = FeatureEncoder(cols).fit(train_df)
                Xtr = enc.transform(train_df)
                Xte = enc.transform(test_df)
                model = make_model(name, seed=config.RANDOM_SEED).fit(Xtr, y[train_idx])
                prob[test_idx] = model.predict_proba(Xte)[:, 1]
                pred[test_idx] = model.predict(Xte)
        m = classification_metrics(y, pred, prob)
        m["model"] = name
        m["train_seconds"] = float(time.perf_counter() - t0)
        m["ci"] = bootstrap_ci((pred == y).astype(int))
        metrics_rows.append(m)
        oof_store[name] = {"pred": pred, "prob": prob}
    return pd.DataFrame(metrics_rows), oof_store


def gradient_boosting_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """在梯度提升上复核特征组消融（LOOCV）。"""
    subsets = {
        "all_4_features": ["Company", "Issue", "Sub-issue", "has_public_response"],
        "without_issue": ["Company", "Sub-issue", "has_public_response"],
        "without_sub_issue": ["Company", "Issue", "has_public_response"],
        "without_company": ["Issue", "Sub-issue", "has_public_response"],
        "without_has_public_response": ["Company", "Issue", "Sub-issue"],
        "company_only": ["Company"],
    }
    rows = []
    y = df["target"].to_numpy(dtype=int)
    for label, cols in subsets.items():
        metrics, _ = loocv_all(df, feature_columns=cols, models=["gradient_boosting"])
        m = metrics.iloc[0].to_dict()
        rows.append({"feature_set": label, "features": "+".join(cols), "accuracy": m["accuracy"], "f1": m["f1"], "mcc": m["mcc"], "auc": m["auc"], "train_seconds": m["train_seconds"]})
    result = pd.DataFrame(rows)
    baseline = float(result.loc[result["feature_set"] == "all_4_features", "accuracy"].iloc[0])
    result["delta_accuracy"] = (result["accuracy"] - baseline).round(6)
    return result
