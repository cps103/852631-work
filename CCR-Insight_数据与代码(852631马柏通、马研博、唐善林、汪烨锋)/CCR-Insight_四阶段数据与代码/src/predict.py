"""输入校验、模型加载、共形路由与统一 JSON 输出。"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from pathlib import Path as _Path
import sys as _sys
_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

try:
    from . import config
    from .conformal import make_prediction_set
    from .errors import BundleLoadError, InputValidationError, ModelOutputError
    from .features import FeatureEncoder
except ImportError:
    import config
    from conformal import make_prediction_set
    from errors import BundleLoadError, InputValidationError, ModelOutputError
    from features import FeatureEncoder

LOGGER = logging.getLogger("ccr_insight.predict")

_SUSPICIOUS_RE = re.compile(
    r"(?is)(?:<\s*/?\s*script\b|javascript\s*:|union\s+select\b|drop\s+table\b|"
    r"insert\s+into\b|delete\s+from\b|update\s+\w+\s+set\b|;\s*--|"
    r"\bos\.system\s*\(|\beval\s*\(|\bexec\s*\(|powershell\b|cmd\.exe\b|"
    r"\brm\s+-rf\b|\$\([^)]*\))"
)

_LABEL_NAMES = {0: config.NEGATIVE_LABEL, 1: config.POSITIVE_LABEL}


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _normalize_boolish(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return str(int(value))
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {"1", "true", "yes", "y"}:
            return "1"
        if s in {"0", "false", "no", "n", ""}:
            return "0"
    raise InputValidationError(
        "has_public_response 只接受 0/1、true/false 或 yes/no",
        code="INVALID_OPTIONAL_VALUE",
        field="has_public_response",
    )


def validate_record(record: Any, bundle: dict | None = None) -> dict:
    """校验单条记录；失败抛 InputValidationError，由 predict 统一转为 ABSTAIN。"""
    if not isinstance(record, dict):
        raise InputValidationError("record 必须是 dict", code="INVALID_RECORD_TYPE")

    clean: dict[str, str] = {}
    for field in config.REQUIRED_FIELDS:
        if field not in record:
            raise InputValidationError(f"缺少必填字段: {field}", code="MISSING_REQUIRED_FIELD", field=field)
        value = record[field]
        if value is None:
            raise InputValidationError(f"字段 {field} 为空", code="EMPTY_REQUIRED_FIELD", field=field)
        if not isinstance(value, str):
            raise InputValidationError(f"字段 {field} 必须是字符串", code="INVALID_FIELD_TYPE", field=field)
        value = value.strip()
        if not value:
            raise InputValidationError(f"字段 {field} 为空", code="EMPTY_REQUIRED_FIELD", field=field)
        if len(value) > config.MAX_CATEGORY_LENGTH:
            raise InputValidationError(
                f"字段 {field} 超过 {config.MAX_CATEGORY_LENGTH} 字符", code="OVERLONG_FIELD", field=field
            )
        if any(ch in value for ch in ["\r", "\n", "\t", "\x00"]):
            raise InputValidationError(
                f"字段 {field} 含控制字符", code="CONTROL_CHARACTER", field=field
            )
        if _SUSPICIOUS_RE.search(value):
            raise InputValidationError(
                f"字段 {field} 含疑似注入内容", code="SUSPICIOUS_INPUT", field=field
            )
        clean[field] = value

    if "has_public_response" in record:
        clean["has_public_response"] = _normalize_boolish(record["has_public_response"])
    else:
        default = "0"
        if bundle is not None:
            default = str(bundle.get("default_values", {}).get("has_public_response", "0"))
        clean["has_public_response"] = default
        clean["_defaults_used"] = ["has_public_response"]
    # 不复制/执行其他字段，避免携带叙述文本或 PII 进入服务层。
    return clean


def _abstain_base(
    *,
    request_id: str,
    reason: str,
    error_code: str,
    predictive_set: list[int] | None = None,
    defaults_used: list[str] | None = None,
    unseen_levels: list[str] | None = None,
    bundle: dict | None = None,
) -> dict:
    return {
        "request_id": request_id,
        "decision": "ABSTAIN",
        "label": None,
        "label_name": None,
        "probability": None,
        "predictive_set": list(predictive_set if predictive_set is not None else [0, 1]),
        "reason": reason,
        "error_code": error_code,
        "defaults_used": list(defaults_used or []),
        "unseen_levels": list(unseen_levels or []),
        "model_name": bundle.get("model_name") if bundle else None,
        "model_version": bundle.get("model_version") if bundle else None,
        "feature_version": bundle.get("feature_version") if bundle else None,
    }


def predict(record: Any, bundle: dict, request_id: str | None = None) -> dict:
    """端到端预测入口；无论输入异常还是模型异常，始终返回结构化 JSON 字典。"""
    request_id = request_id or f"req-{time.time_ns()}"
    try:
        clean = validate_record(record, bundle)
        defaults_used = clean.pop("_defaults_used", [])
        encoder: FeatureEncoder = bundle["encoder"]
        X, enc_defaults, unseen = encoder.transform_one(clean)
        defaults_used = sorted(set(defaults_used + enc_defaults))
        if unseen:
            return _abstain_base(
                request_id=request_id,
                reason="unseen_levels: " + ", ".join(unseen),
                error_code="UNSEEN_CATEGORY",
                predictive_set=[0, 1],
                defaults_used=defaults_used,
                unseen_levels=unseen,
                bundle=bundle,
            )

        proba = np.asarray(bundle["model"].predict_proba(X), dtype=float)
        if proba.shape != (1, 2) or not np.all(np.isfinite(proba)) or np.any(proba < 0) or np.any(proba > 1):
            raise ModelOutputError("模型输出不是合法的二分类概率")
        p1 = float(proba[0, 1])
        q = float(bundle["conformal_threshold"])
        pred_set = make_prediction_set(p1, q)
        if len(pred_set) != 1:
            reason = (
                "model_uncertain: no label meets conformal threshold"
                if len(pred_set) == 0
                else "model_uncertain: prediction set contains both labels"
            )
            out = _abstain_base(
                request_id=request_id,
                reason=reason,
                error_code="NON_SINGLETON_SET",
                predictive_set=(pred_set if len(pred_set) == 2 else [0, 1]),
                defaults_used=defaults_used,
                unseen_levels=[],
                bundle=bundle,
            )
            out["probability"] = round(p1, 6)
            return out

        label = int(pred_set[0])
        return {
            "request_id": request_id,
            "decision": "PREDICT",
            "label": label,
            "label_name": _LABEL_NAMES[label],
            "probability": round(p1, 6),
            "predictive_set": [label],
            "reason": "single_conforming_set",
            "error_code": None,
            "defaults_used": defaults_used,
            "unseen_levels": [],
            "model_name": bundle.get("model_name"),
            "model_version": bundle.get("model_version"),
            "feature_version": bundle.get("feature_version"),
        }
    except InputValidationError as exc:
        return _abstain_base(
            request_id=request_id,
            reason=f"{exc.code}: {exc}",
            error_code=exc.code,
            predictive_set=[0, 1],
            bundle=bundle,
        )
    except ModelOutputError as exc:
        return _abstain_base(
            request_id=request_id,
            reason=f"{exc.code}: {exc}",
            error_code=exc.code,
            predictive_set=[0, 1],
            bundle=bundle,
        )
    except Exception as exc:  # pragma: no cover - 防御性兜底
        LOGGER.exception("unexpected inference error request_id=%s error=%s", request_id, type(exc).__name__)
        return _abstain_base(
            request_id=request_id,
            reason=f"INTERNAL_ERROR: {type(exc).__name__}",
            error_code="INTERNAL_ERROR",
            predictive_set=[0, 1],
            bundle=bundle,
        )


def predict_batch(records: list[Any], bundle: dict) -> list[dict]:
    """逐条处理批量请求；单条错误不终止整批。"""
    return [predict(rec, bundle, request_id=f"batch-{i:04d}") for i, rec in enumerate(records)]


def save_bundle(path: str | Path, bundle: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_bundle(path: str | Path | None = None) -> dict:
    """加载并验证版本化 bundle；失败时抛出 BundleLoadError，不带着坏模型启动服务。"""
    path = Path(path or config.BUNDLE_PATH)
    if not path.exists():
        raise BundleLoadError(f"找不到模型 bundle: {path}", code="BUNDLE_NOT_FOUND")
    try:
        obj = joblib.load(path)
    except Exception as exc:
        raise BundleLoadError(f"bundle 无法读取或已损坏: {path}", code="BUNDLE_CORRUPT") from exc
    if not isinstance(obj, dict):
        raise BundleLoadError("bundle 顶层必须是 dict", code="BUNDLE_SCHEMA_INVALID")
    required = {
        "model",
        "encoder",
        "conformal_threshold",
        "feature_version",
        "model_version",
        "model_name",
        "default_values",
    }
    missing = sorted(required - set(obj))
    if missing:
        raise BundleLoadError(f"bundle 缺少字段: {missing}", code="BUNDLE_SCHEMA_INVALID")
    enc = obj["encoder"]
    if not (hasattr(enc, "transform") and hasattr(enc, "transform_one") and hasattr(enc, "known_values")):
        raise BundleLoadError("bundle.encoder 类型错误", code="BUNDLE_SCHEMA_INVALID")
    if not (0.0 <= float(obj["conformal_threshold"]) <= 1.0):
        raise BundleLoadError("bundle.conformal_threshold 超出 [0,1]", code="BUNDLE_SCHEMA_INVALID")
    return obj


def bundle_summary(bundle: dict) -> dict:
    return {
        "model_name": bundle.get("model_name"),
        "model_version": bundle.get("model_version"),
        "feature_version": bundle.get("feature_version"),
        "conformal_threshold": bundle.get("conformal_threshold"),
        "training_rows": bundle.get("training_rows"),
        "feature_count": bundle["encoder"].n_features,
        "trained_at": bundle.get("trained_at"),
    }


def dumps_result(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))

