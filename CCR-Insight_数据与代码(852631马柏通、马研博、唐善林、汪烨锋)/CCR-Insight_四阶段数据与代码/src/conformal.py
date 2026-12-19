"""共形预测：非一致性分数、阈值标定、预测集与运行点评估。"""
from __future__ import annotations

import math

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

try:
    from . import config
except ImportError:
    import config


def nonconformity_scores(y_true, p1) -> np.ndarray:
    """s(x,y)=1-p(true label)。"""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p1, dtype=float)
    return 1.0 - np.where(y == 1, p, 1.0 - p)


def calibrate_threshold(scores, alpha: float = config.CONFORMAL_ALPHA, decimals: int = 3) -> dict:
    """按 (1-alpha) 分位数标定 q；服务阈值向上取整到 3 位小数，避免放松覆盖。"""
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        raise ValueError("标定分数为空")
    raw_q = float(np.quantile(scores, 1.0 - alpha))
    scale = 10 ** decimals
    served_q = math.ceil((raw_q - 1e-15) * scale) / scale
    return {"raw_q": raw_q, "served_q": served_q, "alpha": float(alpha), "n": int(scores.size)}


def make_prediction_set(p1: float, q: float) -> list[int]:
    """当 1-p(y) <= q 时把 y 纳入预测集；返回 []、[0]、[1] 或 [0,1]。"""
    p1 = float(p1)
    scores = {0: p1, 1: 1.0 - p1}
    return [label for label in (0, 1) if scores[label] <= q]


def evaluate_prediction_sets(y_true, p1, q: float) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p1, dtype=float)
    sets = [make_prediction_set(p[i], q) for i in range(len(y))]
    committed = [len(s) == 1 for s in sets]
    committed_correct = [committed[i] and sets[i][0] == int(y[i]) for i in range(len(y))]
    covered = [int(y[i]) in sets[i] for i in range(len(y))]
    singleton_correct = [len(s) == 1 and s[0] == int(y[i]) for i, s in enumerate(sets)]
    return {
        "q": float(q),
        "n": int(len(y)),
        "committed_n": int(sum(committed)),
        "abstain_n": int(len(y) - sum(committed)),
        "commit_rate": float(sum(committed) / len(y)),
        "abstain_rate": float((len(y) - sum(committed)) / len(y)),
        "committed_accuracy": float(sum(committed_correct) / sum(committed)) if sum(committed) else None,
        "empirical_coverage": float(sum(covered) / len(y)),
        "singleton_correct_rate": float(sum(singleton_correct) / len(y)),
        "both_labels_n": int(sum(len(s) == 2 for s in sets)),
        "empty_set_n": int(sum(len(s) == 0 for s in sets)),
        "prediction_sets": sets,
    }


def calibration_and_evaluation(
    y_true,
    p1,
    *,
    calibration_size: int = config.CALIBRATION_SIZE,
    seed: int = config.CALIBRATION_SEED,
    alpha: float = config.CONFORMAL_ALPHA,
) -> dict:
    """固定分层切分：21 条标定 q，余下 46 条作独立评估；另给全量 OOF 描述性回放。"""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p1, dtype=float)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=calibration_size, random_state=seed)
    eval_idx, cal_idx = next(sss.split(np.zeros(len(y)), y))
    scores = nonconformity_scores(y, p)
    cal = calibrate_threshold(scores[cal_idx], alpha=alpha)
    q = cal["served_q"]
    eval_metrics = evaluate_prediction_sets(y[eval_idx], p[eval_idx], q)
    eval_metrics["evaluation_indices"] = [int(i) for i in eval_idx]
    eval_metrics["calibration_indices"] = [int(i) for i in cal_idx]
    all_metrics = evaluate_prediction_sets(y, p, q)
    return {
        "calibration": {**cal, "calibration_size": int(len(cal_idx)), "evaluation_size": int(len(eval_idx)), "seed": seed},
        "evaluation_fold": eval_metrics,
        "full_oof_replay": all_metrics,
    }
