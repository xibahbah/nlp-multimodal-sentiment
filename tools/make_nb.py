import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# CH-SIMS 从零上手

这本 notebook 带你从“什么都不知道”走到“跑出第一个能和论文对比的结果”。一共 9 步，每一步先讲**为什么**，再给代码，最后解释**输出说明了什么**。

| 步骤 | 做什么 | 学到什么 |
|---|---|---|
| 0 | 搞清楚任务和文件 | 输入、输出分别是什么 |
| 1 | 读 `label.csv` | 一行数据长什么样 |
| 2 | 看标签 | 分数怎么来的，分布偏不偏 |
| 3 | 读特征文件 `unaligned_39.pkl` | 三维数组每一维的意思 |
| 4 | 细看一个样本 | 补齐（padding）和有效长度 |
| 5 | 清洗与标准化 | 为什么只能用训练集算统计量 |
| 6 | 把序列压成一个向量 | 最简单的“池化” |
| 7 | 写评价函数 | MAE、Corr、Acc-2/3/5、F1 |
| 8 | 跑第一个模型 | 单模态与多模态谁更强 |
| 9 | 下一步 | 怎么接上真正的 MSA 模型 |

**运行前提**：本 notebook 放在数据目录里，旁边有 `label.csv` 和 `Processed/unaligned_39.pkl`。需要 `pandas numpy matplotlib scikit-learn`。""")

md("""## 第 0 步：任务是什么

- **输入**：一个视频片段的三种信号：说了什么（文本）、怎么说的（声音）、什么表情（画面）。
- **输出**：一个情感分数，范围 −1（很负面）到 +1（很正面）。
- **训练 / 验证 / 测试**：模型只能在训练集上学；验证集用来挑参数；测试集只在最后看一次。**这是整个流程里最重要的纪律。**

两个文件：

- `label.csv`：每个片段一行，有台词文本、各种标签、属于哪个切分。**这是人能看懂的部分。**
- `Processed/unaligned_39.pkl`：清华团队已经把文本、声音、画面转成了数字（特征），**这是喂给模型的部分**。

先把要用的库和路径准备好：""")

code("""import pickle, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
from pathlib import Path
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'PingFang SC', 'Heiti SC', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
ROOT = Path('.')          # 数据目录；如果 notebook 不在数据目录里，改成实际路径
np.set_printoptions(suppress=True, precision=3)""")

md("""## 第 1 步：读 `label.csv`

**坑 1**：这个文件**没有表头**，第一行就是数据。直接 `pd.read_csv` 会把第一条数据当成列名。所以要加 `header=None`，自己给列名。

**坑 2**：`clip_id` 是 `0001` 这种带前导零的编号。不指定 `dtype=str` 的话，会被读成整数 1，之后就和特征文件里的 id 对不上了。""")

code("""cols = ['video_id', 'clip_id', 'text', 'label', 'label_T', 'label_A', 'label_V', 'annotation', 'mode']
df = pd.read_csv(ROOT / 'label.csv', header=None, names=cols,
                 dtype={'video_id': str, 'clip_id': str, 'text': str})
print('行数:', len(df), ' 视频数:', df.video_id.nunique())
df.head(8)""")

md("""**怎么读这张表**：每一行是一个片段。

- `label` 是主标签：看完整视频后的情感分数。
- `label_T / label_A / label_V` 是 CH-SIMS 独有的：标注者**只看文字 / 只听声音 / 只看无声画面**时给的分数。
- `annotation` 是按正负号分的三类。
- `mode` 说明它属于训练、验证还是测试。

比如 `video_0001` 的第 13 段：文字给 −0.8，画面给 +0.6，合起来是 0。单看哪一种都会判错，这就是“多模态”的意义。""")

md("""## 第 2 步：看标签

先回答三个问题：分数可能取哪些值？切分是否均衡？类别偏不偏？""")

code("""print('label 的所有取值:', sorted(df.label.unique()))
print()
print(pd.crosstab(df['mode'], df['annotation'], margins=True))""")

md("""**解读**：

- 只有 11 个取值（−1.0, −0.8, …, 1.0）。原因是 5 个人每人给 −1、0 或 1，再取平均。
- **负面占一半以上**（1,238 / 2,281 ≈ 54%）。一个只会输出“负面”的傻模型，三分类准确率也有约 54%。所以评价时**不能只看准确率**。
- 三个切分的类别比例几乎一样，说明是分层抽样。

再画出四种标签的分布：""")

code("""fig, axes = plt.subplots(1, 4, figsize=(15, 3), sharey=True)
bins = np.arange(-1.1, 1.2, 0.2)
for ax, c, name in zip(axes, ['label', 'label_T', 'label_A', 'label_V'], ['multimodal', 'text only', 'audio only', 'vision only']):
    ax.hist(df[c], bins=bins, color='#ff4f00' if c == 'label' else '#666')
    ax.set_title(f'{name} ({c})')
plt.tight_layout(); plt.show()

for m in 'TAV':
    r = df[f'label_{m}'].corr(df.label)
    print(f'label_{m} 与 label 的相关系数: {r:.3f}')""")

md("""**解读**：只看文字时，标注者最常给 0（中性）；而声音、画面的标签和最终标签更接近（相关系数 0.85、0.83，高于文字的 0.72）。在中文影视片段里，**语气和表情承载了很多文字没说出来的情感**。这和英文数据集 MOSI 上“文字说了算”的情况不一样。""")

md("""## 第 3 步：读特征文件

`pkl` 是 Python 的“对象存档”。⚠️ 加载它会执行文件里的代码，所以只加载官方来源、且校验过的文件（我们之前已经核对过 SHA-256）。""")

code("""with open(ROOT / 'Processed' / 'unaligned_39.pkl', 'rb') as f:
    data = pickle.load(f)

print('顶层键:', list(data.keys()))
for k, v in data['train'].items():
    shape = np.shape(v)
    print(f'  {k:28s} shape={shape}')""")

md("""**这三个最重要的数组，每一维是什么意思**：

| 键 | 形状 | 第 1 维 | 第 2 维 | 第 3 维 |
|---|---|---|---|---|
| `text` | (1368, 39, 768) | 1368 个样本 | 最多 39 个字 | 每个字 768 个数（BERT 给的） |
| `audio` | (1368, 400, 33) | 1368 个样本 | 最多 400 个时间帧 | 每帧 33 个声学数值（音高、MFCC 等） |
| `vision` | (1368, 55, 709) | 1368 个样本 | 最多 55 帧画面 | 每帧 709 个表情数值（关键点、AU 等） |

注意第 2 维**长度各不相同**（39 / 400 / 55）。这就是文件名里 “unaligned”（未对齐）的意思：三种信号没有一一对应到每个字。

标签在 `regression_labels`（主标签）和 `regression_labels_T/A/V`（单模态标签）里。

先把三个切分取出来，转成 float32 省内存：""")

code("""def get(split):
    d = data[split]
    return dict(
        text=np.asarray(d['text'], np.float32),
        text_mask=np.asarray(d['text_bert'])[:, 1, :].astype(np.float32),  # 第 2 行是 attention mask：1=真字，0=补齐
        audio=np.asarray(d['audio'], np.float32),
        vision=np.asarray(d['vision'], np.float32),
        a_len=np.asarray(d['audio_lengths']), v_len=np.asarray(d['vision_lengths']),
        y=np.asarray(d['regression_labels'], np.float32),
        id=np.asarray(d['id']), raw_text=np.asarray(d['raw_text']))

S = {s: get(s) for s in ['train', 'valid', 'test']}
del data   # 释放内存
{s: len(S[s]['y']) for s in S}""")

md("""## 第 4 步：细看一个样本，理解“补齐”

神经网络要求一批数据形状相同，但每句话长短不一。所以短的序列在后面**补 0** 补到最大长度，这叫 padding。同时记下**有效长度**，以后计算时把补的 0 排除掉。

- 文本的有效长度：`text_bert` 第 2 行的 mask 里 1 的个数（含开头的 [CLS] 和结尾的 [SEP]）。
- 声音、画面的有效长度：`audio_lengths`、`vision_lengths`。""")

code("""i = 0
tr = S['train']
print('id      :', tr['id'][i])
print('原文    :', tr['raw_text'][i], f'（{len(tr["raw_text"][i])} 个字）')
print('标签    :', tr['y'][i])
print('文本有效长度 :', int(tr['text_mask'][i].sum()), '/ 39')
print('声音有效帧数 :', tr['a_len'][i], '/ 400')
print('画面有效帧数 :', tr['v_len'][i], '/ 55')
print('补齐部分是否全为 0：', np.abs(tr['audio'][i, tr['a_len'][i]:]).max() == 0)

fig, axes = plt.subplots(1, 2, figsize=(13, 3))
axes[0].imshow(tr['audio'][i].T, aspect='auto', cmap='magma'); axes[0].axvline(tr['a_len'][i], color='w', ls='--')
axes[0].set_title('audio features (x: frame, y: 33 dims); padding after dashed line'); axes[0].set_xlabel('frame')
axes[1].plot(tr['audio'][i, :tr['a_len'][i], 0]); axes[1].set_title('dim 0 over time (valid frames only)')
plt.tight_layout(); plt.show()""")

md("""## 第 5 步：清洗与标准化

**问题 1：画面特征有异常值。**我们之前发现第 288–290 维有极端大的数（上千万），而正常值都在几百以内。先确认一下：""")

code("""v = S['train']['vision']
big = np.abs(v) > 1e3
print('有极端值的维度:', np.where(big.any(axis=(0, 1)))[0])
print('有极端值的训练样本数:', big.any(axis=(1, 2)).sum())
print('全部绝对值的最大值:', np.abs(v).max())""")

md("""**问题 2：各维尺度不同。**有的维度在几百，有的在 0.1 左右。大尺度的维度会“淹没”小尺度的维度。

**处理方法**（每个模态分别做）：

1. **截断**：用训练集每一维的 0.5% 和 99.5% 分位数，把超出范围的值压回边界，去掉极端值。
2. **标准化**：每一维减去训练集均值、除以训练集标准差，变成均值 0、标准差 1。

**关键纪律**：分位数、均值、标准差**只能用训练集算**，再原样应用到验证集和测试集。用测试集的统计量叫“数据泄漏”，结果会偏高。另外，补齐的 0 不能参与统计，所以只取有效帧。""")

code("""def valid_frames(x, lens):
    \"\"\"把一个 (N, T, D) 的序列里所有有效帧拼起来，得到 (帧总数, D)\"\"\"
    return np.concatenate([x[n, :lens[n]] for n in range(len(x))])

def fit_scaler(x, lens):
    f = valid_frames(x, lens)
    lo, hi = np.percentile(f, [0.5, 99.5], axis=0)
    f = np.clip(f, lo, hi)
    return dict(lo=lo, hi=hi, mu=f.mean(0), sd=f.std(0) + 1e-6)

def apply_scaler(x, lens, sc):
    out = (np.clip(x, sc['lo'], sc['hi']) - sc['mu']) / sc['sd']
    mask = np.arange(x.shape[1])[None, :] < np.asarray(lens)[:, None]   # (N, T)：有效帧为 True
    return out * mask[..., None]                                       # 补齐处重新置 0

sc_a = fit_scaler(S['train']['audio'],  S['train']['a_len'])    # 只用训练集！
sc_v = fit_scaler(S['train']['vision'], S['train']['v_len'])
for s in S:
    S[s]['audio']  = apply_scaler(S[s]['audio'],  S[s]['a_len'], sc_a)
    S[s]['vision'] = apply_scaler(S[s]['vision'], S[s]['v_len'], sc_v)
print('处理后画面最大绝对值（训练集）:', np.abs(S['train']['vision']).max().round(2))""")

md("""文本特征来自 BERT，尺度本来就比较统一，这里不做处理。

## 第 6 步：把一串帧压成一个向量

最简单的模型要求每个样本是**一个固定长度的向量**，但我们手里是一串帧。最简单的办法是**对有效帧取平均**（mean pooling）：

$$\\bar{x} = \\frac{1}{L}\\sum_{t=1}^{L} x_t \\qquad (L=\\text{有效长度})$$

注意只对有效部分求平均，补齐的 0 不能算进去，否则短句子的平均值会被拉向 0。

这会丢掉时间信息，比如“说到哪个字时笑了”。TFN、LMF 就是这么做的，MFN、MulT 之所以更复杂，正是想保留时间信息。""")

code("""def pool(x, lens_or_mask):
    if np.ndim(lens_or_mask) == 1:                       # 给的是长度
        m = (np.arange(x.shape[1])[None, :] < np.asarray(lens_or_mask)[:, None]).astype(np.float32)
    else:                                                # 给的是 mask
        m = lens_or_mask
    return (x * m[..., None]).sum(1) / np.maximum(m.sum(1, keepdims=True), 1)

X = {s: dict(T=pool(S[s]['text'], S[s]['text_mask']),
             A=pool(S[s]['audio'], S[s]['a_len']),
             V=pool(S[s]['vision'], S[s]['v_len'])) for s in S}
Y = {s: S[s]['y'] for s in S}
{m: X['train'][m].shape for m in 'TAV'}""")

md("""现在每个样本变成了三个向量：文本 768 维、声音 33 维、画面 709 维。

## 第 7 步：写评价函数

CH-SIMS 常用的指标（与 MMSA 框架一致）：

| 指标 | 含义 | 越？越好 |
|---|---|---|
| MAE | 平均每条猜差了多少 | 小 |
| Corr | 预测和真实值的相关系数 | 大 |
| Acc-2 | 正负判对的比例，**剔除**真实标签为 0 的样本 | 大 |
| Acc-3 | 负 / 中 / 正三类准确率 | 大 |
| Acc-5 | 按论文的五类（负、弱负、中、弱正、正）准确率 | 大 |
| F1 | 二分类的加权 F1，对类别不平衡更公平 | 大 |

预测是连续值，要先按阈值切成类别。Acc-3 用 ±0.1 作阈值，Acc-5 用 ±0.1 和 ±0.7，对应论文中 0、±0.2…0.6、±0.8…1.0 的分组。""")

code("""from sklearn.metrics import f1_score

def cut(y, edges):
    return np.digitize(y, edges)

def evaluate(pred, y):
    pred = np.clip(pred, -1, 1)
    nz = y != 0
    return {
        'MAE':   np.abs(pred - y).mean(),
        'Corr':  np.corrcoef(pred, y)[0, 1],
        'Acc-2': ((pred[nz] > 0) == (y[nz] > 0)).mean(),
        'Acc-3': (cut(pred, [-0.1, 0.1]) == cut(y, [-0.1, 0.1])).mean(),
        'Acc-5': (cut(pred, [-0.7, -0.1, 0.1, 0.7]) == cut(y, [-0.7, -0.1, 0.1, 0.7])).mean(),
        'F1':    f1_score(y[nz] > 0, pred[nz] > 0, average='weighted'),
    }

# 先算两个“傻瓜基线”，作为最低参照：
base = pd.DataFrame({
    '全猜 0（中性）':      evaluate(np.zeros_like(Y['test']), Y['test']),
    '全猜训练集平均值':     evaluate(np.full_like(Y['test'], Y['train'].mean()), Y['test']),
}).T.round(3)
base""")

md("""**解读**：常数预测无法计算相关系数，所以 Corr 显示 NaN。任何模型都必须明显好于这两行，才说明它真的学到了东西。比如“全猜平均值”是负数，所以 Acc-2 已经能达到 60% 以上（正好等于负样本在非零样本里的比例）。

## 第 8 步：第一个模型——岭回归

用最简单的线性模型 **Ridge 回归**（带正则的线性回归），分别试：

1. 只用文本、只用声音、只用画面（单模态）
2. 三个向量拼起来再回归（早期融合）
3. 三个单模态模型的预测取平均（晚期融合）

正则强度 `alpha` **只在验证集上挑**，挑好后在测试集上**只评一次**。""")

code("""from sklearn.linear_model import Ridge

ALPHAS = [0.1, 1, 10, 100, 1000]

def fit_best(Xtr, ytr, Xva, yva):
    best = None
    for a in ALPHAS:
        m = Ridge(alpha=a).fit(Xtr, ytr)
        mae = np.abs(np.clip(m.predict(Xva), -1, 1) - yva).mean()
        if best is None or mae < best[0]:
            best = (mae, a, m)
    return best[2], best[1]

rows, preds = {}, {}
for name, mods in [('只用文本 T', 'T'), ('只用声音 A', 'A'), ('只用画面 V', 'V'), ('早期融合 T+A+V', 'TAV')]:
    cat = lambda s: np.concatenate([X[s][m] for m in mods], axis=1)
    model, a = fit_best(cat('train'), Y['train'], cat('valid'), Y['valid'])
    preds[name] = model.predict(cat('test'))
    rows[f'{name} (alpha={a})'] = evaluate(preds[name], Y['test'])

preds['晚期融合'] = (preds['只用文本 T'] + preds['只用声音 A'] + preds['只用画面 V']) / 3
rows['晚期融合（三者平均）'] = evaluate(preds['晚期融合'], Y['test'])

res = pd.concat([base, pd.DataFrame(rows).T.round(3)])
res""")

md("""**怎么读这张表**（以下数字来自在本数据上的实际运行）：

1. **所有模型都明显好于傻瓜基线**，确实学到了东西。
2. **单模态里文本最强**（Acc-2 0.794），**画面第二**（0.742），**声音几乎没学到东西**（0.637，和全猜负面一样）。有意思的是，第 2 步里人只听声音给的标签和最终标签最接近。这说明人听声音时也听懂了说的话，而这 33 维声学特征（音高、MFCC）里并没有“说了什么”。
3. **三模态拼接最好**：Acc-2 0.845、MAE 0.400、Corr 0.681，比只用文本高 5 个百分点。在 CH-SIMS 上，画面确实提供了文本没有的信息。
4. **晚期融合不如早期融合**：直接平均会把很弱的声音预测也平均进来，拖累结果。

**和论文怎么比**：CH-SIMS 原论文中 TFN 的 Acc-2 是 80.66 ± 1.4；MMSA 统一复现中 TFN 为 78.38，最好的多任务模型 MTFN 为 81.09。**这个线性基线反而更高。**可能的原因有两个：一是我们对特征做了截断和标准化（论文的流程里没有提到这一步）；二是测试视频都在训练集里出现过，线性模型容易“记住”同一部剧的风格。**在说“简单模型更好”之前，应该先按视频重新划分测试集再验证。**

> ⚠️ 这里只有一次运行、没有随机性，所以没有方差。但测试集只有 457 条，±3 个百分点以内的差别都可能是运气。另外，测试集的 59 个视频都在训练集里出现过，分数会偏乐观。""")

md("""## 第 9 步：下一步怎么走

你现在已经走完了 MSA 的完整流水线：**读数据 → 理解结构 → 清洗 → 池化 → 建模 → 评价**。后面每一步升级，都只是替换其中一环：

| 想做什么 | 改哪一环 | 怎么做 |
|---|---|---|
| 保留时间信息 | 第 6 步的池化 | 换成 LSTM 或 Transformer 读整个序列（需要 PyTorch） |
| 跑论文里的模型 | 整个第 6–8 步 | 用 MMSA 框架：`pip install MMSA`，把 `unaligned_39.pkl` 放到它要求的位置，`MMSA.MMSA_run('tfn', 'sims')` |
| 利用单模态标签 | 第 8 步的损失 | 多任务学习：同时预测 `label` 和 `label_T/A/V`（CH-SIMS 论文的做法） |
| 更公平的评价 | 第 8 步 | 多换几个随机种子，报“均值 ± 标准差” |
| 更可信的泛化 | 切分 | 按视频重新划分，让测试视频不在训练集中出现，或改用 CH-SIMS v2 |

**给导师汇报时可以说的三句话**：

1. 数据已下载并校验，共 2,281 条，结构与标签都已核对。
2. 实测发现三个需要处理的问题：画面特征有异常值，各维尺度不一，测试集视频与训练集重叠。
3. 做完清洗后，一个三模态线性基线就达到 Acc-2 84.5、MAE 0.400，高于论文报告的 TFN（80.66）。下一步打算按视频重新切分来检验这个结果。""")

nb['cells'] = C
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'CH-SIMS_从零上手.ipynb')
print('ok')
