"""项目配置：路径、字段、模型超参数与可复现参数。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_XLSX = DATA_DIR / "raw" / "complaints_sample.xlsx"
CLEAN_CSV = DATA_DIR / "processed" / "complaints_clean.csv"
MODELS_DIR = ROOT / "models"
BUNDLE_PATH = MODELS_DIR / "model_bundle.joblib"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

EXPECTED_COLUMNS = [
    "Date received",
    "Product",
    "Sub-product",
    "Issue",
    "Sub-issue",
    "Consumer complaint narrative",
    "Company public response",
    "Company",
    "State",
    "ZIP code",
    "Tags",
    "Complaint ID",
    "Submitted via",
    "Date sent to company",
    "Company response to consumer",
    "Timely response?",
]
# 交付包中的 xlsx 使用 CFPB 原始 16 列格式（含 Complaint ID）。
REPORT_COLUMNS = EXPECTED_COLUMNS

DATE_COLUMN = "Date received"
RESPONSE_COLUMN = "Company response to consumer"
PUBLIC_RESPONSE_COLUMN = "Company public response"

POSITIVE_LABEL = "Closed with non-monetary relief"
NEGATIVE_LABEL = "Closed with explanation"
TARGETS = [POSITIVE_LABEL, NEGATIVE_LABEL]

# 阶段 3 主模型使用的四个输入字段（Company public response 被压缩为二值审计特征）。
MODEL_FEATURES = ["Company", "Issue", "Sub-issue", "has_public_response"]
REQUIRED_FIELDS = ["Company", "Issue", "Sub-issue"]
OPTIONAL_FIELDS = ["has_public_response"]

RANDOM_SEED = 42
CONFORMAL_ALPHA = 0.20
CALIBRATION_SIZE = 21
CALIBRATION_SEED = 1

MODEL_FAMILY = "gradient_boosting"
MODEL_VERSION = "ccr-gb-v1.0.0"
MODEL_NAME = "Gradient Boosting"
BUNDLE_SCHEMA_VERSION = "ccr-bundle-v1"

# 阶段 3 固定超参数；不在阶段 4 重新调参。
HYPERPARAMETERS = {
    "logistic_regression": {"C": 1.0, "max_iter": 5000},
    "decision_tree": {"max_depth": 3, "min_samples_leaf": 3},
    "random_forest": {"n_estimators": 300, "min_samples_leaf": 2, "max_features": None},
    "gradient_boosting": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 2},
}

# 输入安全检查
MAX_CATEGORY_LENGTH = 160
N_BOOTSTRAP = 2000

