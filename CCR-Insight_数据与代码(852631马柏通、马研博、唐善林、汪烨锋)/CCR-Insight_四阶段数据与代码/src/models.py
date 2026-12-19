"""模型工厂与简单基线。"""
from __future__ import annotations

import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

try:
    from . import config
except ImportError:
    import config


class MajorityBaseline(BaseEstimator, ClassifierMixin):
    def fit(self, X, y):
        y = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1])
        self.majority_ = int(np.argmax(np.bincount(y, minlength=2)))
        self.p1_ = float(np.mean(y == 1))
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_, dtype=int)

    def predict_proba(self, X):
        p1 = np.full(len(X), self.p1_, dtype=float)
        return np.column_stack([1 - p1, p1])


class RuleBaseline(BaseEstimator, ClassifierMixin):
    """阶段 1 的朴素领域规则：命中所列 Issue 即预测救济。"""

    RULE_ISSUES = {
        "Improper use of your report",
        "Credit inquiries on your report that you don't recognize",
    }

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return np.asarray(X, dtype=int)

    def predict_proba(self, X):
        p1 = self.predict(X).astype(float)
        return np.column_stack([1 - p1, p1])


def make_model(name: str, seed: int = config.RANDOM_SEED):
    name = name.lower()
    if name in {"logreg", "logistic", "logistic_regression"}:
        p = config.HYPERPARAMETERS["logistic_regression"]
        return LogisticRegression(C=p["C"], max_iter=p["max_iter"], random_state=seed)
    if name in {"tree", "decision_tree"}:
        p = config.HYPERPARAMETERS["decision_tree"]
        return DecisionTreeClassifier(
            max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"], random_state=seed
        )
    if name in {"forest", "random_forest"}:
        p = config.HYPERPARAMETERS["random_forest"]
        return RandomForestClassifier(
            n_estimators=p["n_estimators"],
            min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"],
            random_state=seed,
            n_jobs=-1,
        )
    if name in {"gb", "gradient_boosting"}:
        p = config.HYPERPARAMETERS["gradient_boosting"]
        return GradientBoostingClassifier(
            n_estimators=p["n_estimators"],
            learning_rate=p["learning_rate"],
            max_depth=p["max_depth"],
            random_state=seed,
        )
    if name == "majority":
        return MajorityBaseline()
    raise ValueError(f"未知模型: {name}")


MODEL_NAMES = [
    "majority",
    "conditional_frequency",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
]
