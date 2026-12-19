"""训练、打包与离线结果生成。"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import config
    from .conformal import calibration_and_evaluation, make_prediction_set
    from .data_loader import export_clean_csv, load_clean
    from .evaluate import gradient_boosting_ablation, loocv_all
    from .features import FeatureEncoder
    from .models import make_model
    from .predict import save_bundle
except ImportError:
    import config
    from conformal import calibration_and_evaluation, make_prediction_set
    from data_loader import export_clean_csv, load_clean
    from evaluate import gradient_boosting_ablation, loocv_all
    from features import FeatureEncoder
    from models import make_model
    from predict import save_bundle


def _flatten_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in metrics.iterrows():
        ci = r["ci"]
        cm = r["confusion_matrix"]
        rows.append({
            "model": r["model"],
            "accuracy": r["accuracy"],
            "balanced_accuracy": r["balanced_accuracy"],
            "f1": r["f1"],
            "precision": r["precision"],
            "recall": r["recall"],
            "mcc": r["mcc"],
            "auc": r["auc"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "tn": cm["tn"],
            "fp": cm["fp"],
            "fn": cm["fn"],
            "tp": cm["tp"],
            "train_seconds": r["train_seconds"],
        })
    return pd.DataFrame(rows)


def train_bundle(df: pd.DataFrame, conformal_info: dict) -> dict:
    """在全部清洗数据上重训梯度提升，并打包编码器、阈值和版本元数据。"""
    encoder = FeatureEncoder(config.MODEL_FEATURES).fit(df)
    X = encoder.transform(df)
    y = df["target"].to_numpy(dtype=int)
    model = make_model("gradient_boosting", seed=config.RANDOM_SEED).fit(X, y)
    q = float(conformal_info["calibration"]["served_q"])
    bundle = {
        "model": model,
        "encoder": encoder,
        "conformal_threshold": q,
        "conformal_alpha": config.CONFORMAL_ALPHA,
        "calibration_size": config.CALIBRATION_SIZE,
        "calibration_seed": config.CALIBRATION_SEED,
        "calibration_raw_q": float(conformal_info["calibration"]["raw_q"]),
        "feature_version": encoder.vocab_hash,
        "model_version": config.MODEL_VERSION,
        "model_name": config.MODEL_NAME,
        "bundle_schema_version": config.BUNDLE_SCHEMA_VERSION,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "training_rows": int(len(df)),
        "model_features": list(config.MODEL_FEATURES),
        "default_values": dict(encoder.default_values),
        "feature_names": encoder.feature_names(),
        "hyperparameters": config.HYPERPARAMETERS["gradient_boosting"],
    }
    save_bundle(config.BUNDLE_PATH, bundle)
    return bundle


def build_artifacts(df: pd.DataFrame | None = None) -> dict:
    """生成所有可复核的表、图、bundle 与指标。"""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if df is None:
        df = load_clean()
    export_clean_csv(df, config.CLEAN_CSV)

    metrics_raw, oof_store = loocv_all(df)
    metrics = _flatten_metrics(metrics_raw)
    metrics.to_csv(config.RESULTS_DIR / "all_models_loocv.csv", index=False, encoding="utf-8-sig")

    gb = oof_store["gradient_boosting"]
    y = df["target"].to_numpy(dtype=int)
    conformal = calibration_and_evaluation(y, gb["prob"])
    conformal_path = config.RESULTS_DIR / "conformal_metrics.json"
    conformal_path.write_text(json.dumps(conformal, ensure_ascii=False, indent=2), encoding="utf-8")

    # 生成全量 OOF 明细，便于逐行复核。
    q_served = conformal["calibration"]["served_q"]
    eval_idx = set(conformal["evaluation_fold"]["evaluation_indices"])
    cal_idx = set(conformal["evaluation_fold"]["calibration_indices"])
    oof_rows = []
    for i, row in df.iterrows():
        raw_set = make_prediction_set(float(gb["prob"][i]), q_served)
        if len(raw_set) == 1:
            decision = "PREDICT"
            label = raw_set[0]
            reason = "single_conforming_set"
        else:
            decision = "ABSTAIN"
            label = None
            reason = "non_singleton_set"
        served_set = raw_set if len(raw_set) == 2 else [0, 1]
        oof_rows.append({
            "row_id": i,
            "Company": row["Company"],
            "Issue": row["Issue"],
            "Sub-issue": row["Sub-issue"],
            "has_public_response": int(row["has_public_response"]),
            "target": int(row["target"]),
            "proba_relief": round(float(gb["prob"][i]), 6),
            "predicted_label": int(gb["pred"][i]),
            "decision": decision,
            "label": label,
            "predictive_set": json.dumps(served_set),
            "reason": reason,
            "split": "calibration" if i in cal_idx else ("evaluation" if i in eval_idx else "other"),
        })
    oof_df = pd.DataFrame(oof_rows)
    oof_df.to_csv(config.RESULTS_DIR / "oof_predictions.csv", index=False, encoding="utf-8-sig")

    ablation = gradient_boosting_ablation(df)
    ablation.to_csv(config.RESULTS_DIR / "feature_ablation.csv", index=False, encoding="utf-8-sig")

    bundle = train_bundle(df, conformal)

    # 结果摘要（不含非确定性时间戳，便于报告引用）。
    gb_row = metrics.loc[metrics["model"] == "gradient_boosting"].iloc[0].to_dict()
    system_metrics = {
        "metadata": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "random_seed": config.RANDOM_SEED,
            "n_rows": int(len(df)),
            "positive_n": int(y.sum()),
            "negative_n": int((y == 0).sum()),
            "feature_count": int(bundle["encoder"].n_features),
            "feature_names": bundle["encoder"].feature_names(),
        },
        "model_metrics": {
            "selected_model": "gradient_boosting",
            "loocv": gb_row,
            "candidate_count": int(len(metrics)),
        },
        "conformal": conformal,
        "ablation": ablation.to_dict(orient="records"),
        "bundle_summary": {
            "model_version": bundle["model_version"],
            "feature_version": bundle["feature_version"],
            "conformal_threshold": bundle["conformal_threshold"],
            "training_rows": bundle["training_rows"],
            "bundle_schema_version": bundle["bundle_schema_version"],
        },
    }
    (config.RESULTS_DIR / "system_metrics.json").write_text(
        json.dumps(system_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 画两张核心图：模型比较与选择性风险曲线。
    _plot_model_comparison(metrics)
    _plot_selective_risk(y, gb["prob"])
    return {"df": df, "metrics": metrics, "oof_store": oof_store, "conformal": conformal, "ablation": ablation, "bundle": bundle}


def _plot_model_comparison(metrics: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    names = {
        "majority": "多数类",
        "rule": "规则基线",
        "conditional_frequency": "条件频率",
        "logistic_regression": "逻辑回归",
        "decision_tree": "决策树",
        "random_forest": "随机森林",
        "gradient_boosting": "梯度提升",
    }
    labels = [names.get(x, x) for x in metrics["model"]]
    acc = metrics["accuracy"].to_numpy()
    low = acc - metrics["ci_low"].to_numpy()
    high = metrics["ci_high"].to_numpy() - acc
    colors = ["#9AA5B1", "#C69026", "#7C93B2", "#5B84B1", "#6AAE8B", "#8E7DBE", "#2F5597"]
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=180)
    bars = ax.bar(labels, acc, color=colors[: len(labels)], width=0.62)
    ax.errorbar(range(len(labels)), acc, yerr=[low, high], fmt="none", ecolor="#1F2933", capsize=3, linewidth=1)
    ax.axhline(0.881, color="#C69026", linestyle="--", linewidth=1, label="阶段2条件频率门槛 0.881")
    ax.axhline(0.537, color="#8A94A6", linestyle=":", linewidth=1, label="多数类基线 0.537")
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("LOOCV 准确率")
    ax.set_title("五类方案与基线的 LOOCV 准确率（95% 自助置信区间）")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    for bar, v in zip(bars, acc):
        ax.text(bar.get_x() + bar.get_width() / 2, min(1.01, v + 0.028), f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def _plot_selective_risk(y: np.ndarray, p1: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    pred = (p1 >= 0.5).astype(int)
    correct = (pred == y).astype(int)
    confidence = np.maximum(p1, 1 - p1)
    order = np.argsort(-confidence, kind="stable")
    coverages, accs = [], []
    for k in range(1, len(y) + 1):
        coverages.append(k / len(y))
        accs.append(float(correct[order[:k]].mean()))
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=180)
    ax.plot(coverages, accs, color="#2F5597", linewidth=2, label="保留最自信样本")
    ax.axhline(0.940, color="#1E7145", linestyle="--", linewidth=1, label="全量 OOF 准确率 0.940")
    ax.set_xlim(0.1, 1.01)
    ax.set_ylim(0.70, 1.01)
    ax.set_xlabel("自动处理覆盖比例（保留最自信样本）")
    ax.set_ylabel("保留子集准确率")
    ax.set_title("选择性风险曲线（梯度提升 OOF 概率）")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "selective_risk_curve.png", bbox_inches="tight")
    plt.close(fig)

