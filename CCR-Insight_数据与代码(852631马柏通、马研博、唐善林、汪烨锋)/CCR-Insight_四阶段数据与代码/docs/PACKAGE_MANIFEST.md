# 可运行包清单（Package Manifest）

## 顶层结构

```text
CCR-Insight_四阶段数据与代码/
├── README.md
├── requirements.txt
├── run_all.ps1 / run_all.bat
├── data/
│   ├── raw/complaints_sample.xlsx
│   ├── processed/complaints_clean.csv
│   └── demo_records.jsonl
├── src/
│   ├── config.py / errors.py / data_loader.py / features.py
│   ├── models.py / conformal.py / evaluate.py / pipeline.py
│   ├── predict.py / cli.py / system_eval.py
├── scripts/
│   ├── run_all.py
│   └── demo.py
├── tests/
│   ├── conftest.py / test_project.py / test_system.py
├── models/
│   └── model_bundle.joblib
├── results/
│   ├── all_models_loocv.csv
│   ├── oof_predictions.csv
│   ├── conformal_metrics.json
│   ├── feature_ablation.csv
│   ├── robustness_tests.json
│   ├── measurements.json
│   ├── system_metrics.json
│   ├── system_evaluation.json
│   ├── demo_outputs.json
│   ├── cli_demo_output.jsonl
│   ├── pytest_output.txt
│   ├── run_manifest.json
│   └── figures/model_comparison.png, selective_risk_curve.png
└── docs/
    ├── DATA_CARD.md
    ├── MODEL_CARD.md
    ├── ERROR_HANDLING.md
    ├── AI_COLLABORATION.md
    ├── PACKAGE_MANIFEST.md
    └── reports/（四份阶段报告原版 + 阶段 4 修改版）
```

## 四份报告到代码/数据的映射

| 阶段 | 报告中的数据/结论 | 包内对应文件 |
|---|---|---|
| 阶段 1 | n=67、36/31、16 列、多数类 0.537、规则基线 0.358、解析残缺行/引号内逗号 | `data/raw/complaints_sample.xlsx`、`src/data_loader.py`、`src/models.py`、`src/evaluate.py`、`results/all_models_loocv.csv` |
| 阶段 2 | 数据卡、16 字段字典、单 ZIP/州/Web、叙述 100% 缺失、条件频率基线 0.881 | `data/processed/complaints_clean.csv`、`docs/DATA_CARD.md`、`src/features.py`、`src/evaluate.py` |
| 阶段 3 | 五方案 LOOCV、梯度提升 0.940/0.972/0.881、错误分析、消融、共形前评估 | `src/models.py`、`src/evaluate.py`、`results/all_models_loocv.csv`、`results/feature_ablation.csv`、`results/oof_predictions.csv` |
| 阶段 4 | bundle、共形弃权、CLI/predict()、12 类异常处理、系统指标、演示、个人分工 | `models/model_bundle.joblib`、`src/conformal.py`、`src/pipeline.py`、`src/predict.py`、`src/cli.py`、`src/system_eval.py`、`results/`、`docs/ERROR_HANDLING.md`、`docs/AI_COLLABORATION.md` |

## 已验证结果

- `scripts/run_all.py` 成功退出码 0，生成全部结果并执行测试。
- pytest：28 passed。
- 鲁棒性：12/12 异常或对抗输入返回 `ABSTAIN`，0 次崩溃。
- 共形：21 条标定，q_raw=0.245586，服务阈值 0.246；独立评估折 n=46 承诺率 97.8%、承诺准确率 95.6%、覆盖率 93.5%；全量 OOF 承诺率 97.0%、承诺准确率 93.8%、覆盖率 91.0%。
- 模型：梯度提升 LOOCV 准确率 0.940、召回 0.972、MCC 0.881、FN=1、FP=3。
- CLI 演示：5/5 行均产出结构化 JSON；损坏 JSON 行返回 `MALFORMED_JSON` 且不终止后续处理。
- 性能：P50 0.70 ms、P95 0.96 ms、约 1,333 次/秒。

完整文件哈希由 `scripts/run_all.py` 写入 `results/run_manifest.json`。
