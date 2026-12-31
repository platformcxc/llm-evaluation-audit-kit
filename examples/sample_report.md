# Sample Evaluation Report

## Scope

- Evaluation split: `test`
- Selected cases: 9
- Evaluated cases: 9
- Missing predictions: 0
- Leakage audit: `train` → `test`

## Classification Metrics

| Scope | Support | TP | FP | TN | FN | Precision | Recall | F1 | FPR | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overall | 9 | 2 | 1 | 5 | 1 | 66.7% | 66.7% | 66.7% | 16.7% | 77.8% |
| en | 3 | 0 | 0 | 2 | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 66.7% |
| id | 3 | 1 | 1 | 1 | 0 | 50.0% | 100.0% | 66.7% | 50.0% | 66.7% |
| zh | 3 | 1 | 0 | 2 | 0 | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% |

## Cross-Split Leakage Audit

- Exact normalized-text groups: **1**
- Near-duplicate pairs (threshold `0.72`): **1**

### Exact Matches

- `zh-train-004` (train), `zh-test-003` (test)

### Near Matches

- `en-train-004` ↔ `en-test-003` — similarity 0.825

## Interpretation

- Exact or near-duplicate samples across splits indicate possible data leakage. They should be grouped by source conversation/template and reassigned before claiming generalization.
- Per-language metrics should be reviewed separately when multilingual performance is uneven.
- These results come from a synthetic demo dataset and do not represent online model performance.
