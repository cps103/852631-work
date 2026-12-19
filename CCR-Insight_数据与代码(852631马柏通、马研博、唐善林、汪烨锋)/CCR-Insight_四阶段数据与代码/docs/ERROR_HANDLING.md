# 错误处理与安全降级规范

## 处理原则

1. **合法且高置信才承诺**：只有输入通过校验、所有类别在训练词表中、共形预测集为单类时，才返回 `PREDICT`。
2. **不确定就停下**：其余情况统一返回 `ABSTAIN`，保留原因、错误码与模型版本，转人工复核。
3. **服务路径不抛异常**：`predict()` 捕获校验、模型输出和未知异常，始终返回固定 JSON 结构。
4. **启动失败要明确**：bundle 缺失、损坏或 schema 不合法时，`load_bundle()` 抛 `BundleLoadError`，CLI 以非零退出码终止，不带病运行。
5. **不执行外部字符串**：输入只做长度、类型、控制字符和注入样式检查，不拼接 SQL/Shell，不调用 `eval/exec`。

## 错误码矩阵

| `error_code` | 触发条件 | 系统动作 | 面向用户的结果 |
|---|---|---|---|
| `MISSING_REQUIRED_FIELD` | 缺 `Company` / `Issue` / `Sub-issue` | 不调用模型 | `ABSTAIN`, `label=null`, `predictive_set=[0,1]` |
| `EMPTY_REQUIRED_FIELD` | 必填字段为空或仅空白 | 不调用模型 | 同上 |
| `INVALID_FIELD_TYPE` | 必填字段不是字符串 | 不调用模型 | 同上 |
| `OVERLONG_FIELD` | 字段超过 160 字符 | 不调用模型 | 同上 |
| `CONTROL_CHARACTER` | 含换行/制表/空字符 | 不调用模型 | 同上 |
| `SUSPICIOUS_INPUT` | SQL/脚本/命令注入样式 | 不执行、不调用模型 | 同上 |
| `INVALID_RECORD_TYPE` | 请求不是 JSON object | 不调用模型 | 同上 |
| `INVALID_OPTIONAL_VALUE` | `has_public_response` 非 0/1/yes/no/true/false | 不调用模型 | 同上 |
| `UNSEEN_CATEGORY` | 取值不在冻结词表中 | 记录 `unseen_levels`，不输出概率 | `ABSTAIN`, `probability=null` |
| `NON_SINGLETON_SET` | 共形预测集为空或两类 | 路由层拒绝承诺 | `ABSTAIN`, 输出原始概率与 `[0,1]` |
| `MODEL_OUTPUT_INVALID` | 概率非有限/越界 | 安全兜底 | `ABSTAIN`, `INTERNAL_ERROR` 之外的明确码 |
| `INTERNAL_ERROR` | 未预期异常 | 记录类型与 request_id，不泄露堆栈 | `ABSTAIN` |

## 可选字段默认值

`has_public_response` 缺失时，服务层使用 bundle 中保存的训练众数填充，并在 `defaults_used` 列出 `has_public_response`。若该值由用户显式提供，则不再重复记录。

## 批量与 CLI 行为

- 批量模式逐条处理，单条坏记录不会中止整批。
- CLI 遇到无法解析的 JSON 行，输出 `error_code=MALFORMED_JSON` 的 `ABSTAIN` 记录，并继续处理后续行。
- bundle 无法加载时，CLI 输出单条错误 JSON 到 stderr，并返回退出码 2。

## 运行验证

`scripts/run_all.py` 固定执行 12 类异常/对抗输入：空对象、缺字段、空值、类型错误、未见公司、未见 Issue/Sub-issue、超长串、SQL 注入、脚本注入、非 dict、非法可选值、控制字符。结果写入 `results/robustness_tests.json`。
