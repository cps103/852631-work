"""统一的异常类型，供校验、bundle 加载与推理层使用。"""
from __future__ import annotations


class CCRInsightError(Exception):
    """项目异常基类。"""

    code = "CCR_ERROR"

    def __init__(self, message: str, *, code: str | None = None, field: str | None = None):
        super().__init__(message)
        if code:
            self.code = code
        self.field = field


class InputValidationError(CCRInsightError):
    code = "VALIDATION_ERROR"


class BundleLoadError(CCRInsightError):
    code = "BUNDLE_LOAD_ERROR"


class ModelOutputError(CCRInsightError):
    code = "MODEL_OUTPUT_INVALID"
