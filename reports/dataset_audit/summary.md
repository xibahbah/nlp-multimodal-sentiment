# CH-SIMS 数据自检报告

> 注意：label.csv 没有表头行，已按 MMSA-FET 的列顺序补上列名。

## label.csv

- 行数：2281；列：['video_id', 'clip_id', 'text', 'label', 'label_T', 'label_A', 'label_V', 'annotation', 'mode']
- 视频数：60；每个视频平均片段数：38.0
- 文本长度（字符）：均值 15.8，中位数 15，最大 47，超过 37 字（BERT 39 token 截断风险）的比例 1.1%

### 切分 × 五分类计数（应与论文 Table 3 对照）

| mode   |   NEG |   WNEG |   NEU |   WPOS |   POS |   total |
|:-------|------:|-------:|------:|-------:|------:|--------:|
| test   |   151 |     97 |    69 |     69 |    71 |     457 |
| train  |   452 |    290 |   207 |    208 |   211 |    1368 |
| valid  |   151 |     97 |    69 |     69 |    70 |     456 |

### annotation 列取值

| annotation   |   count |
|:-------------|--------:|
| Negative     |    1238 |
| Positive     |     698 |
| Neutral      |     345 |

### 单模态标签 vs 多模态标签

| 模态   |   均方差 D(m,M) |   极性一致率 |   Pearson r |
|:-----|-------------:|--------:|------------:|
| T    |        0.249 |   0.691 |       0.717 |
| A    |        0.139 |   0.779 |       0.845 |
| V    |        0.174 |   0.781 |       0.83  |

单模态两两均方差：T-A 0.284，T-V 0.464，A-V 0.215

文本与视觉极性相反（一正一负）的样本比例：15.4%（这些样本最需要跨模态信息）

![](label_hist.png)

## Processed/unaligned_39.pkl

- SHA-256：`c9e20c13ec0454d98bb9c1e520e490c75146bfa2dfeeea78d84de047dbdd442f` → 与 MMSA README 一致

### train

- `raw_text`: shape=(1368,), dtype=<U47
- `text_bert`: shape=(1368, 3, 39), dtype=int64
- `audio_lengths`: shape=(1368,), dtype=int64
- `vision_lengths`: shape=(1368,), dtype=int64
- `classification_labels`: shape=(1368,), dtype=float64, 非有限值比例=0.0000
- `regression_labels`: shape=(1368,), dtype=float64, 非有限值比例=0.0000
- `classification_labels_T`: shape=(1368,), dtype=float64, 非有限值比例=0.0000
- `regression_labels_T`: shape=(1368,), dtype=float64, 非有限值比例=0.0000
- `classification_labels_A`: shape=(1368,), dtype=float64, 非有限值比例=0.0000
- `regression_labels_A`: shape=(1368,), dtype=float64, 非有限值比例=0.0000
- `classification_labels_V`: shape=(1368,), dtype=float64, 非有限值比例=0.0000
- `regression_labels_V`: shape=(1368,), dtype=float64, 非有限值比例=0.0000
- `text`: shape=(1368, 39, 768), dtype=float32, 非有限值比例=0.0000
- `audio`: shape=(1368, 400, 33), dtype=float64, 非有限值比例=0.0000
- `vision`: shape=(1368, 55, 709), dtype=float64, 非有限值比例=0.0000
- `id`: shape=(1368,), dtype=<U17
- audio_lengths: 均值 158.8，最小 34，最大 400，达到上限（被截断）的比例 1.3%
- vision_lengths: 均值 22.2，最小 1，最大 55，达到上限（被截断）的比例 1.4%

### valid

- `raw_text`: shape=(456,), dtype=<U38
- `text_bert`: shape=(456, 3, 39), dtype=int64
- `audio_lengths`: shape=(456,), dtype=int64
- `vision_lengths`: shape=(456,), dtype=int64
- `classification_labels`: shape=(456,), dtype=float64, 非有限值比例=0.0000
- `regression_labels`: shape=(456,), dtype=float64, 非有限值比例=0.0000
- `classification_labels_T`: shape=(456,), dtype=float64, 非有限值比例=0.0000
- `regression_labels_T`: shape=(456,), dtype=float64, 非有限值比例=0.0000
- `classification_labels_A`: shape=(456,), dtype=float64, 非有限值比例=0.0000
- `regression_labels_A`: shape=(456,), dtype=float64, 非有限值比例=0.0000
- `classification_labels_V`: shape=(456,), dtype=float64, 非有限值比例=0.0000
- `regression_labels_V`: shape=(456,), dtype=float64, 非有限值比例=0.0000
- `text`: shape=(456, 39, 768), dtype=float32, 非有限值比例=0.0000
- `audio`: shape=(456, 400, 33), dtype=float64, 非有限值比例=0.0000
- `vision`: shape=(456, 55, 709), dtype=float64, 非有限值比例=0.0000
- `id`: shape=(456,), dtype=<U17
- audio_lengths: 均值 154.8，最小 37，最大 400，达到上限（被截断）的比例 1.3%
- vision_lengths: 均值 21.5，最小 2，最大 55，达到上限（被截断）的比例 0.9%

### test

- `raw_text`: shape=(457,), dtype=<U44
- `text_bert`: shape=(457, 3, 39), dtype=int64
- `audio_lengths`: shape=(457,), dtype=int64
- `vision_lengths`: shape=(457,), dtype=int64
- `classification_labels`: shape=(457,), dtype=float64, 非有限值比例=0.0000
- `regression_labels`: shape=(457,), dtype=float64, 非有限值比例=0.0000
- `classification_labels_T`: shape=(457,), dtype=float64, 非有限值比例=0.0000
- `regression_labels_T`: shape=(457,), dtype=float64, 非有限值比例=0.0000
- `classification_labels_A`: shape=(457,), dtype=float64, 非有限值比例=0.0000
- `regression_labels_A`: shape=(457,), dtype=float64, 非有限值比例=0.0000
- `classification_labels_V`: shape=(457,), dtype=float64, 非有限值比例=0.0000
- `regression_labels_V`: shape=(457,), dtype=float64, 非有限值比例=0.0000
- `text`: shape=(457, 39, 768), dtype=float32, 非有限值比例=0.0000
- `audio`: shape=(457, 400, 33), dtype=float64, 非有限值比例=0.0000
- `vision`: shape=(457, 55, 709), dtype=float64, 非有限值比例=0.0000
- `id`: shape=(457,), dtype=<U17
- audio_lengths: 均值 157.3，最小 43，最大 400，达到上限（被截断）的比例 1.5%
- vision_lengths: 均值 21.9，最小 3，最大 55，达到上限（被截断）的比例 1.5%