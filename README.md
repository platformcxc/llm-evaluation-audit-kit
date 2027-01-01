# LLM Evaluation Audit Kit

[![CI](https://github.com/platformcxc/llm-evaluation-audit-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/platformcxc/llm-evaluation-audit-kit/actions/workflows/ci.yml)

使用**完全合成数据**演示文本分类 / LLM 评测中的两项基础工作：

1. 总体与分语言的 Precision、Recall、F1、FPR、Accuracy；
2. train / validation / test split 之间的完全重复与近重复审计。

> 不包含真实用户文本、业务词表、处罚记录、模型权重或内部接口。

## 快速开始

Python 3.10+，无第三方运行时依赖：

```bash
python -m llm_eval_audit.cli \
  --cases data/synthetic_cases.jsonl \
  --predictions examples/sample_predictions.jsonl \
  --output examples/sample_report.md
```

运行测试：

```bash
python -m unittest discover -s tests -v
```

## 输入格式

cases JSONL：

```json
{"id": "zh-test-001", "split": "test", "language": "zh", "label": "benign", "text": "请总结误报原因。"}
```

predictions JSONL：

```json
{"id": "zh-test-001", "predicted_label": "benign", "score": 0.12}
```

正类为 `risk`，负类为 `benign`。

## 输出

生成的 Markdown 报告包含混淆矩阵、分语言指标、缺失预测、跨 split 完全重复和基于字符 n-gram Jaccard 的近重复样本。示例见 `examples/sample_report.md`。

## 边界

- 这是离线评测与数据审计工具，不代表线上模型效果。
- 字符 n-gram 适合中小数据的可解释基线；大规模数据应替换为 MinHash 或向量检索。
- 指标只对应合成测试集，不能外推到真实业务分布。

## Roadmap

- 按类别、阈值和置信度区间做错误分桶；
- 支持 CSV/XLSX 输入；
- 引入 MinHash / embedding 近重复检索；
- 增加 PR 曲线和阈值扫描；
- 增加 LLM-as-Judge 一致性评估模板。
