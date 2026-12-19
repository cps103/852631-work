# CCR-Insight 四阶段数据与代码包

本项目是“信用报告消费者投诉处理结果预测建模”的阶段 1-4 可运行交付包。它把前三个阶段的 67 条投诉样本、模型比较与选择结果，落实为阶段 4 可离线运行的端到端系统：输入校验 → 特征编码 → 梯度提升预测 → 共形弃权路由 → 统一 JSON 输出 → 日志/故障处理。

## 一键运行

```powershell
cd CCR-Insight_四阶段数据与代码
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\run_all.py
```

或直接运行 `run_all.ps1` / `run_all.bat`。`run_all.py` 会重生成清洗表、五方案 LOOCV、共形评估、消融表、模型 bundle、12 类鲁棒性测试、延迟测量、3 个演示场景、图表，并执行全部 pytest。

运行 CLI 演示：

```powershell
.\.venv\Scripts\python.exe -m src.cli --input data\demo_records.jsonl --output results\cli_demo_output.jsonl
```

在 Python 中加载并调用：

```python
from src.predict import load_bundle, predict

bundle = load_bundle("models/model_bundle.joblib")
result = predict({
    "Company": "TRANSUNION INTERMEDIATE HOLDINGS, INC.",
    "Issue": "Problem with a company's investigation into an existing problem",
    "Sub-issue": "Their investigation did not fix an error on your report",
    "has_public_response": 1,
}, bundle)
print(result)
```

## 目录说明

| 路径 | 内容 |
|---|---|
| `data/raw/complaints_sample.xlsx` | 原始 68 行样本（A 列每单元格一条 CSV；清洗后 67 条） |
| `data/processed/complaints_clean.csv` | 清洗后 67 条可用记录与派生字段 |
| `data/demo_records.jsonl` | 4 条演示请求 + 1 条故意损坏的 JSON 行 |
| `src/data_loader.py` | xlsx/CSV 解析、日期与目标校验 |
| `src/features.py` | 冻结词表 One-Hot 编码器、未见类别检测 |
| `src/models.py` | 基线、逻辑回归、决策树、随机森林、梯度提升 |
| `src/conformal.py` | 共形分数、q=0.246 标定、预测集 |
| `src/evaluate.py` | LOOCV、95% 自助 CI、特征消融 |
| `src/pipeline.py` | 训练、打包、图表与评估导出 |
| `src/predict.py` | `load_bundle()`、`predict()`、异常处理、JSON 契约 |
| `src/cli.py` | JSONL 命令行入口 |
| `src/system_eval.py` | 12 类异常/对抗输入、延迟吞吐、演示场景 |
| `models/model_bundle.joblib` | 版本化部署产物（模型+词表+阈值+元数据） |
| `results/` | 全部可复核的 CSV、JSON、PNG 与 pytest 输出 |
| `tests/` | 28 个单元/集成/端到端测试 |
| `docs/` | 数据卡、模型卡、错误处理、AI 协作记录、四阶段报告 |

## 关键结果（由 `scripts/run_all.py` 实测生成）

- 样本：67 条（36 relief / 31 explanation）；三家公司 25 / 21 / 21，救济率 0.040 / 0.952 / 0.714。
- LOOCV：梯度提升准确率 0.940、平衡准确率 0.938、F1 0.946、召回 0.972、MCC 0.881；仅 1 例假阴。
- 共形运行点：21 条标定集得到原始 q=0.2456，服务阈值向上取整为 0.246（目标误覆盖率 α=0.20）。
- 独立评估折（n=46）：承诺率 97.8%（45/46），承诺准确率 95.6%，经验覆盖率 93.5%。
- 全量 OOF 回放（n=67）：承诺率 97.0%（65/67），承诺准确率 93.8%，经验覆盖率 91.0%。
- 鲁棒性：12/12 异常/对抗输入均返回 `ABSTAIN`，0 次崩溃。
- 测试：28/28 通过。
- 性能：纯 CPU 单条 P50 约 0.70 ms、P95 约 0.96 ms，约 1,333 次/秒（实测环境，详见 `results/measurements.json`）。

## 错误处理规则

| 情况 | `decision` | `error_code` |
|---|---|---|
| 缺必填字段 | `ABSTAIN` | `MISSING_REQUIRED_FIELD` |
| 空值/类型错误 | `ABSTAIN` | `EMPTY_REQUIRED_FIELD` / `INVALID_FIELD_TYPE` |
| 未见类别 | `ABSTAIN` | `UNSEEN_CATEGORY` |
| 超长/控制字符 | `ABSTAIN` | `OVERLONG_FIELD` / `CONTROL_CHARACTER` |
| SQL/脚本注入样式 | `ABSTAIN` | `SUSPICIOUS_INPUT` |
| 可选字段缺失 | 使用默认值并记录 | `defaults_used` |
| 模型边界/预测集非单类 | `ABSTAIN` | `NON_SINGLETON_SET` |
| bundle 缺失/损坏 | 启动失败并明确报错 | `BUNDLE_NOT_FOUND` / `BUNDLE_CORRUPT` |
| 运行时未知异常 | `ABSTAIN` | `INTERNAL_ERROR` |

## 数据与使用边界

- 数据为 CFPB 公开投诉数据库的 67 条小样本切片（TN, ZIP 38141, Web），仅用于方法学演示与课程评估，不代表全国总体。
- 不做信用评分、不做机构内部决策仿真、不做因果推断，也不得用于对个人的差别待遇。
- 部署 bundle 在全量 67 条上重训；诚实性能估计来自 OOF。小样本的置信区间宽、统计功效有限，实际生产前需要独立留出集、时间外验证与真实用户走查。

详细内容见 `docs/` 与 `results/`。
