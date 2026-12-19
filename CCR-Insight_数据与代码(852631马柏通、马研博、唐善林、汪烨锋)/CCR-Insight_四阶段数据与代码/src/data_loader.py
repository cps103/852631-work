"""数据加载：解析 A 列内嵌 CSV 的 xlsx，清洗并派生目标变量。"""
from __future__ import annotations

import csv
import io
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

try:
    from . import config
except ImportError:  # 允许以脚本方式导入
    import config

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ].*)?$")


def _read_cell_lines(path: str | Path) -> list[str]:
    """读取 A 列所有非空单元格；每个单元格是一条完整 CSV 记录。"""
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    lines: list[str] = []
    for row in ws.iter_rows(min_col=1, max_col=1, values_only=True):
        cell = row[0]
        if cell is None:
            continue
        text = str(cell).strip()
        if text:
            lines.append(str(cell).rstrip("\n"))
    wb.close()
    return lines


def _is_iso_date(value) -> bool:
    """接受 YYYY-MM-DD 或 ISO-8601 时间戳。"""
    if value is None:
        return False
    s = str(value).strip()
    if not _ISO_DATE_RE.match(s):
        return False
    try:
        datetime.fromisoformat(s.replace("Z", "+00:00"))
        return True
    except (ValueError, TypeError):
        return False


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """加载原始 xlsx，用标准 csv.reader 解析引号内逗号并标记残缺行。"""
    path = Path(path or config.RAW_XLSX)
    if not path.exists():
        raise FileNotFoundError(f"找不到原始数据文件: {path}")
    lines = _read_cell_lines(path)
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    if not rows:
        raise ValueError("xlsx A 列为空，无法解析")

    header, body = rows[0], rows[1:]
    if len(header) != 16:
        raise ValueError(f"表头应为 16 列，实际为 {len(header)} 列")
    n = len(header)
    norm: list[list[str]] = []
    ragged: list[bool] = []
    for row in body:
        is_ragged = len(row) != n
        ragged.append(is_ragged)
        if len(row) < n:
            row = row + [""] * (n - len(row))
        else:
            row = row[:n]
        norm.append(row)
    df = pd.DataFrame(norm, columns=header)
    df["_ragged"] = ragged
    return df


def load_clean(path: str | Path | None = None) -> pd.DataFrame:
    """清洗数据：去除残缺行、非法日期和两类目标之外的结果，并派生字段。"""
    df = load_raw(path)
    df = df.loc[~df["_ragged"]].copy()
    df = df.loc[df[config.DATE_COLUMN].map(_is_iso_date)].copy()
    df = df.loc[df[config.RESPONSE_COLUMN].isin(config.TARGETS)].copy()
    df["target"] = (df[config.RESPONSE_COLUMN] == config.POSITIVE_LABEL).astype(int)
    df["has_public_response"] = (
        df[config.PUBLIC_RESPONSE_COLUMN].fillna("").astype(str).str.strip() != ""
    ).astype(int)
    df = df.drop(columns=["_ragged"]).reset_index(drop=True)
    return df


def load_processed_csv(path: str | Path | None = None) -> pd.DataFrame:
    """读取已导出清洗表（也用于离线重放）。"""
    path = Path(path or config.CLEAN_CSV)
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def export_clean_csv(df: pd.DataFrame, path: str | Path | None = None) -> Path:
    path = Path(path or config.CLEAN_CSV)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


if __name__ == "__main__":
    data = load_clean()
    print(f"n={len(data)}, positives={int(data['target'].sum())}, negatives={int((data['target'] == 0).sum())}")
