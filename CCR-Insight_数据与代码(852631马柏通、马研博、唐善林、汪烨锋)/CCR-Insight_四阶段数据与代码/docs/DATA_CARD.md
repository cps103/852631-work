# 数据卡（Data Card）

## 来源与样本边界

- 来源：美国消费者金融保护局（CFPB）Consumer Complaint Database。
- 样本范围：信用报告类投诉；州 `TN`、邮编 `38141`、提交渠道 `Web`。
- 交付的 `data/raw/complaints_sample.xlsx` 包含 68 条记录：前 67 条为两类目标结果，清洗后保留；第 68 条结果为 `Closed with monetary relief`，不属于本项目二分类目标，在清洗时剔除，最终 n=67。
- 目标：`Closed with non-monetary relief` 记 y=1（可获实质纠正），`Closed with explanation` 记 y=0（解释性结案）。

## 关键统计

| 项目 | 数值 |
|---|---|
| 有效样本 | 67 |
| relief / explanation | 36 / 31 |
| Experian | 25 条，救济率 1/25 = 0.040 |
| TransUnion | 21 条，救济率 20/21 = 0.952 |
| Equifax | 21 条，救济率 15/21 = 0.714 |
| Issue 水平 | 3 |
| Sub-issue 水平 | 6 |
| Company 水平 | 3 |
| has_public_response | 46 个 1 / 21 个 0 |
| 投诉叙述正文 | 67 条有效记录全部为空 |

## 16 个原始字段

| 字段 | 用途 |
|---|---|
| Date received | 日期合法性校验；时间压力测试 |
| Product / Sub-product | 范围审计（本切片为常量） |
| Issue / Sub-issue / Company | 主模型输入 |
| Company public response | 派生 `has_public_response`；阶段 2 曾提示时点存疑 |
| Consumer complaint narrative | 100% 缺失，不使用 |
| State / ZIP code / Submitted via | 样本边界审计（本切片均为常量） |
| Tags / Timely response? / Date sent to company | 审计字段，不入模 |
| Company response to consumer | 目标来源，严禁入模 |
| Complaint ID | 行级追踪，不入模 |

## 隐私、伦理与限制

- 不输入叙述正文，不保存额外 PII；服务层只复制 4 个建模字段，其余字段不进入模型或日志。
- `Company` 是强信号；单独使用 Company 的 LOOCV 准确率为 0.881，去掉 Company 后梯度提升准确率降至 0.537。因此系统只能作为决策支持，不得用于个人级差别对待或信用评分。
- 单一州、单一邮编、单一提交渠道，样本量仅 67，结论不能外推到全国或新渠道。
- `Company public response` 在阶段 2 被指出可能晚于预测时点；本包按阶段 3 的比较口径将其压缩为 `has_public_response`，生产化前须确认其可得时点，否则应训练不含该字段的版本。
