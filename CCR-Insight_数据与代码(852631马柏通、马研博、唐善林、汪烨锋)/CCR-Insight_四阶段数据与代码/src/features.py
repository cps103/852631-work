"""冻结词表编码器：折内拟合、确定性词表、未见类别与缺省值审计。"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd

try:
    from . import config
except ImportError:
    import config


def _norm_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if pd.isna(value):
        return ""
    s = str(value).strip()
    if s.lower() in {"true", "yes"}:
        return "1"
    if s.lower() in {"false", "no"}:
        return "0"
    return s


class FeatureEncoder:
    """固定词表的 One-Hot 编码器。

    fit 只使用训练折；transform 对未见取值置零并记录，供路由层触发 ABSTAIN。
    """

    def __init__(self, columns: list[str] | None = None):
        self.columns = list(columns or config.MODEL_FEATURES)
        self.vocab: list[tuple[str, str]] = []
        self.known_values: dict[str, list[str]] = {}
        self.default_values: dict[str, str] = {}
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "FeatureEncoder":
        vocab: list[tuple[str, str]] = []
        known: dict[str, list[str]] = {}
        defaults: dict[str, str] = {}
        for col in self.columns:
            if col not in df.columns:
                raise ValueError(f"训练数据缺少字段: {col}")
            values = sorted({_norm_value(v) for v in df[col].tolist()})
            # 空字符串不作为可选特征的合法词表项，但保留在 known 中用于审计。
            vocab_values = [v for v in values if v != ""]
            known[col] = values
            vocab.extend((col, v) for v in vocab_values)
            nonempty = [v for v in values if v != ""]
            if nonempty:
                defaults[col] = Counter(nonempty).most_common(1)[0][0]
            else:
                defaults[col] = ""
        self.vocab = vocab
        self.known_values = known
        self.default_values = defaults
        self.fitted = True
        return self

    def _value_for(self, row: pd.Series | dict, col: str) -> str:
        raw = row.get(col, "") if isinstance(row, dict) else row.get(col, "")
        return _norm_value(raw)

    def transform_one(self, record: dict) -> tuple[np.ndarray, list[str], list[str]]:
        """返回 (1, d) 向量、defaults_used、unseen_levels。"""
        if not self.fitted:
            raise RuntimeError("FeatureEncoder 未 fit")
        idx = {key: i for i, key in enumerate(self.vocab)}
        x = np.zeros((1, len(self.vocab)), dtype=float)
        defaults_used: list[str] = []
        unseen_levels: list[str] = []
        for col in self.columns:
            value = self._value_for(record, col)
            if value == "" and col in config.OPTIONAL_FIELDS:
                value = self.default_values.get(col, "0")
                defaults_used.append(col)
            if (col, value) in idx:
                x[0, idx[(col, value)]] = 1.0
            else:
                unseen_levels.append(f"{col}={value}")
        return x, defaults_used, unseen_levels

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("FeatureEncoder 未 fit")
        idx = {key: i for i, key in enumerate(self.vocab)}
        x = np.zeros((len(df), len(self.vocab)), dtype=float)
        for r in range(len(df)):
            record = {c: df.iloc[r][c] for c in self.columns}
            for col in self.columns:
                value = _norm_value(record.get(col, ""))
                if value == "" and col in config.OPTIONAL_FIELDS:
                    value = self.default_values.get(col, "0")
                j = idx.get((col, value))
                if j is not None:
                    x[r, j] = 1.0
        return x

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    def feature_names(self) -> list[str]:
        return [f"{c}={v}" for c, v in self.vocab]

    @property
    def n_features(self) -> int:
        return len(self.vocab)

    @property
    def vocab_hash(self) -> str:
        payload = json.dumps(self.feature_names(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]
