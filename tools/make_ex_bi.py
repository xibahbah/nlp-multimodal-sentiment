"""生成练习版 notebook；--solution 时把答案填进去（用于自测）。"""
import sys
import nbformat as nbf

SOL = '--solution' in sys.argv
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))
ex = lambda todo, sol: code(sol if SOL else todo)

md("""# CH-SIMS 练习：自己写代码 / CH-SIMS Exercises: Write the Code Yourself

**玩法**：每一步先读说明，然后在 `# TODO` 的格子里写代码，接着运行下面的 `check_x(...)` 格子。✅ 说明写对了；❌ 会告诉你哪里不对，并给出提示。

**How it works**: read each step, write code in the `# TODO` cell, then run the `check_x(...)` cell below it. ✅ means correct; ❌ tells you what is wrong and gives a hint.

卡住超过 10 分钟，就去 `CH-SIMS_从零上手.ipynb` 看答案，看懂后**关掉答案，自己重写一遍**。
Stuck for more than 10 minutes? Look at the matching step in `CH-SIMS_从零上手.ipynb`, then **close it and rewrite the code yourself**.

**准备 / Setup**：本 notebook 要和 `label.csv`、`Processed/`、`chsims_checks.py` 放在同一文件夹。This notebook must sit in the same folder as `label.csv`, `Processed/` and `chsims_checks.py`. 依赖 / Requires: `pip install pandas numpy matplotlib scikit-learn`""")

code("""import pickle, warnings, numpy as np, pandas as pd
from pathlib import Path
from chsims_checks import *
warnings.filterwarnings('ignore')
ROOT = Path('.')""")

# ---------- 1
md("""## 练习 1：读 `label.csv` / Exercise 1: Load `label.csv`

**目标**：得到 DataFrame `df`，2281 行、9 列。
**Goal**: a DataFrame `df` with 2,281 rows and 9 columns.

两个坑 / Two traps:
1. **没有表头**，第一行就是数据。/ **No header row**: the first line is already data.
2. `clip_id` 是 `0001` 这样的编号，要保留前导零。/ `clip_id` looks like `0001`; keep the leading zeros.

列名（按顺序）/ Column names, in order: `video_id, clip_id, text, label, label_T, label_A, label_V, annotation, mode`

**会用到 / You will need**: `pd.read_csv(path, header=..., names=..., dtype=...)`""")
ex("""cols = ['video_id', 'clip_id', 'text', 'label', 'label_T', 'label_A', 'label_V', 'annotation', 'mode']
df = None   # TODO：把 ROOT / 'label.csv' 读进来 / load ROOT / 'label.csv'
""", """cols = ['video_id', 'clip_id', 'text', 'label', 'label_T', 'label_A', 'label_V', 'annotation', 'mode']
df = pd.read_csv(ROOT / 'label.csv', header=None, names=cols, dtype={'video_id': str, 'clip_id': str, 'text': str})
""")
code("check_1(df)\ndf.head()")

# ---------- 2
md("""## 练习 2：看标签分布 / Exercise 2: Label Distribution

**目标 / Goal**:
- `counts`：行是切分（train/valid/test），列是三分类（Negative/Neutral/Positive），格子里是个数。/ A table with splits as rows, 3-class labels as columns, counts in cells.
- `neg_ratio`：全部数据中 `label < 0` 的比例。/ The share of all samples with `label < 0`.

**会用到 / You will need**: `pd.crosstab(rows, cols)`；布尔数组的 `.mean()` 就是 True 的比例 / the `.mean()` of a boolean array is the share of True.

**想一想 / Think**：一个永远输出“负面”的模型，三分类准确率大概多少？/ What 3-class accuracy would a model that always says "negative" get?""")
ex("""counts = None     # TODO
neg_ratio = None  # TODO
""", """counts = pd.crosstab(df['mode'], df['annotation'])
neg_ratio = (df['label'] < 0).mean()
""")
code("check_2(counts, neg_ratio)\ncounts")

# ---------- 3
md("""## 练习 3：读特征文件 / Exercise 3: Load the Feature File

`unaligned_39.pkl` 读进来是一个字典：`data['train']`、`data['valid']`、`data['test']`，每个下面有 `text`、`audio`、`vision`、`regression_labels` 等键。
Loaded with `pickle.load`, it is a dict with `train` / `valid` / `test`, each holding keys such as `text`, `audio`, `vision`, `regression_labels`.

**目标 / Goal**：取出训练集 `text`、`audio`、`vision` 的形状。/ Get the shapes of the train `text`, `audio` and `vision` arrays.

**会用到 / You will need**: `with open(path, 'rb') as f: data = pickle.load(f)`；`np.shape(x)`

读完先想清楚每个形状里三个数各代表什么。/ Before moving on, say what each of the three numbers in a shape means.""")
ex("""data = None          # TODO：读 / load ROOT / 'Processed' / 'unaligned_39.pkl'
text_shape = None    # TODO
audio_shape = None   # TODO
vision_shape = None  # TODO
""", """with open(ROOT / 'Processed' / 'unaligned_39.pkl', 'rb') as f:
    data = pickle.load(f)
text_shape = np.shape(data['train']['text'])
audio_shape = np.shape(data['train']['audio'])
vision_shape = np.shape(data['train']['vision'])
""")
code("check_3(text_shape, audio_shape, vision_shape)")

md("""把三个切分整理成好用的格式（不用改，直接运行）。/ Reshape the three splits into a handy format (no edits needed, just run).""")
code("""def get(split):
    d = data[split]
    return dict(text=np.asarray(d['text'], np.float32), text_bert=np.asarray(d['text_bert']),
                audio=np.asarray(d['audio'], np.float32), vision=np.asarray(d['vision'], np.float32),
                a_len=np.asarray(d['audio_lengths']), v_len=np.asarray(d['vision_lengths']),
                y=np.asarray(d['regression_labels'], np.float32), raw_text=np.asarray(d['raw_text']))
S = {s: get(s) for s in ['train', 'valid', 'test']}
print(S['train']['raw_text'][0])""")

# ---------- 4
md("""## 练习 4：理解“补齐” / Exercise 4: Understand Padding

句子长短不一，短的在后面补 0 凑齐长度，所以要知道每个样本的**有效长度**。
Sequences differ in length, so shorter ones are **zero-padded** at the end. You must track each sample's **valid length**.

- 文本 / Text: `text_bert` 形状 `(N, 3, 39)`，三行是 token id、**mask（1=真 token / real, 0=补齐 / padding）**、segment id。
- 声音 / Audio: 有效帧数在 `audio_lengths` 里。/ Valid frame counts are stored in `audio_lengths`.

**目标 / Goal**:
- `text_len`：训练集每个样本的文本有效长度（长度 1368）。/ Valid text length of each training sample (length 1,368).
- `pad_is_zero`：训练集第 0 个样本的声音，从第 `a_len[0]` 帧往后是否**全为 0**。/ Whether train sample 0's audio is **all zeros** from frame `a_len[0]` onward.

**会用到 / You will need**: `x[:, 1, :]`、`.sum(axis=...)`、`np.all(...)`""")
ex("""tr = S['train']
text_len = None     # TODO
pad_is_zero = None  # TODO
""", """tr = S['train']
text_len = tr['text_bert'][:, 1, :].sum(axis=1)
pad_is_zero = bool(np.all(tr['audio'][0, tr['a_len'][0]:] == 0))
""")
code("check_4(text_len, pad_is_zero)")

# ---------- 5
md("""## 练习 5：找异常值 / Exercise 5: Find Outliers

画面特征里有些维度出现了极大的数。/ Some vision dimensions contain extremely large values.

**目标 / Goal**：`bad_dims` = 训练集 `vision` 中，在**任何样本、任何帧**出现过绝对值 > 1000 的维度下标。/ Indices of vision feature dims where |x| > 1000 in **any sample and any frame** of the training set.

**会用到 / You will need**: `np.abs(x) > 1000`；`.any(axis=(0, 1))` 压掉前两维 / collapses the first two axes；`np.where(...)[0]`""")
ex("""bad_dims = None  # TODO
""", """bad_dims = np.where((np.abs(S['train']['vision']) > 1000).any(axis=(0, 1)))[0]
""")
code("check_5(bad_dims)\nprint(bad_dims)")

# ---------- 6
md("""## 练习 6：截断 + 标准化（最容易错）/ Exercise 6: Clip + Standardize (the trickiest step)

对声音、画面各做两件事 / For audio and vision, do two things:
1. **截断 / Clip**：每维压到训练集该维的 [0.5%, 99.5%] 分位数之间。/ Clip each dim to its training-set [0.5%, 99.5%] percentiles.
2. **标准化 / Standardize**：减去训练集均值、除以标准差。/ Subtract the training mean and divide by the training std.

**三条规则 / Three rules**:
- 统计量**只用训练集**算，再原样用到 valid、test。用测试集自己的统计量叫**数据泄漏**。/ Compute statistics on **train only**, then apply them unchanged to valid and test. Using test statistics is **data leakage**.
- 只用**有效帧**统计，补齐的 0 不算。/ Use **valid frames only**; padding zeros must not count.
- 处理完后补齐位置要**变回 0**。/ After scaling, padding positions must be **reset to 0**.

补全下面骨架里的 `TODO`。`valid_frames` 已写好：把所有有效帧拼成 `(帧数, 维度)`。/ Fill in the `TODO`s. `valid_frames` is given: it stacks all valid frames into a `(frames, dims)` array.""")
code("""def valid_frames(x, lens):
    return np.concatenate([x[n, :lens[n]] for n in range(len(x))])

def make_mask(lens, T):
    \"\"\"(N,) 长度 → (N, T) 布尔，有效帧为 True / (N,) lengths → (N, T) boolean mask, True on valid frames\"\"\"
    return np.arange(T)[None, :] < np.asarray(lens)[:, None]""")
ex("""def fit_scaler(x, lens):
    f = valid_frames(x, lens)
    lo, hi = None, None     # TODO：每维 0.5% / 99.5% 分位数 / per-dim 0.5% and 99.5% percentiles (np.percentile, axis=0)
    f = None                # TODO：截断到 / clip to [lo, hi] (np.clip)
    mu, sd = None, None     # TODO：截断后每维均值、标准差（标准差 +1e-6）/ per-dim mean and std after clipping (add 1e-6 to std)
    return dict(lo=lo, hi=hi, mu=mu, sd=sd)

def apply_scaler(x, lens, sc):
    out = None              # TODO：先截断，再 / clip first, then (x - mu) / sd
    mask = make_mask(lens, x.shape[1])
    return None             # TODO：补齐位置置 0 / zero out padding (hint: multiply by mask[..., None])

# TODO：用训练集 fit 出 sc_a（声音）、sc_v（画面），再对 train/valid/test 都 apply
# TODO: fit sc_a (audio) and sc_v (vision) on train, then apply to train / valid / test
""", """def fit_scaler(x, lens):
    f = valid_frames(x, lens)
    lo, hi = np.percentile(f, [0.5, 99.5], axis=0)
    f = np.clip(f, lo, hi)
    mu, sd = f.mean(0), f.std(0) + 1e-6
    return dict(lo=lo, hi=hi, mu=mu, sd=sd)

def apply_scaler(x, lens, sc):
    out = (np.clip(x, sc['lo'], sc['hi']) - sc['mu']) / sc['sd']
    mask = make_mask(lens, x.shape[1])
    return out * mask[..., None]

sc_a = fit_scaler(S['train']['audio'], S['train']['a_len'])
sc_v = fit_scaler(S['train']['vision'], S['train']['v_len'])
for s in S:
    S[s]['audio'] = apply_scaler(S[s]['audio'], S[s]['a_len'], sc_a)
    S[s]['vision'] = apply_scaler(S[s]['vision'], S[s]['v_len'], sc_v)
""")
code("check_6(S['train']['vision'], S['train']['v_len'], S['test']['vision'], S['test']['v_len'])")

# ---------- 7
md("""## 练习 7：池化 / Exercise 7: Pooling

简单模型要求每个样本是一个固定长度的向量。最简单的办法：**对有效帧取平均**。
A simple model needs one fixed-length vector per sample. The simplest way: **average over valid frames**.

$$\\bar x = \\frac{\\sum_t m_t\\,x_t}{\\sum_t m_t}\\qquad m_t=1 \\text{: frame } t \\text{ is valid}$$

**目标 / Goal**：写 `pool(x, mask)`，`x` 为 `(N, T, D)`，`mask` 为 `(N, T)`，输出 `(N, D)`。/ Write `pool(x, mask)` mapping `(N, T, D)` and `(N, T)` to `(N, D)`.

**想一想 / Think**：直接 `x.mean(axis=1)`，短句子会怎样？/ What goes wrong for short sequences if you just use `x.mean(axis=1)`?""")
ex("""def pool(x, mask):
    # TODO
    pass
""", """def pool(x, mask):
    mask = np.asarray(mask, dtype=np.float32)
    return (x * mask[..., None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1)
""")
code("check_7(pool)")
md("""通过后运行这一格（不用改），每个样本变成三个向量。/ Once it passes, run this cell (no edits): each sample becomes three vectors.""")
code("""X = {s: dict(T=pool(S[s]['text'], S[s]['text_bert'][:, 1, :]),
             A=pool(S[s]['audio'], make_mask(S[s]['a_len'], 400)),
             V=pool(S[s]['vision'], make_mask(S[s]['v_len'], 55))) for s in S}
Y = {s: S[s]['y'] for s in S}
{m: X['train'][m].shape for m in 'TAV'}""")

# ---------- 8
md("""## 练习 8：写评价函数 / Exercise 8: Write the Evaluation Function

**目标 / Goal**：`evaluate(pred, y)` 返回字典 / returns a dict with:

| 键 Key | 怎么算 | How |
|---|---|---|
| `MAE` | 先把 pred 截断到 [-1, 1]，再算平均绝对误差 | clip pred to [-1, 1], then mean absolute error |
| `Corr` | 截断后 pred 与 y 的 Pearson 相关 | Pearson r of clipped pred and y (`np.corrcoef(a, b)[0, 1]`) |
| `Acc-2` | **只看 y ≠ 0**，比较 `pred > 0` 与 `y > 0` | **only y ≠ 0**; compare `pred > 0` with `y > 0` |
| `Acc-3` | 阈值 ±0.1 切成负/中/正再比较 | cut at ±0.1 into neg/neu/pos (`np.digitize(v, [-0.1, 0.1])` gives 0/1/2) |
| `F1` | y ≠ 0 上的二分类加权 F1 | weighted binary F1 on y ≠ 0 (`f1_score(..., average='weighted')`) |
""")
ex("""from sklearn.metrics import f1_score

def evaluate(pred, y):
    pred = np.clip(pred, -1, 1)
    nz = y != 0
    return {
        'MAE':   None,  # TODO
        'Corr':  None,  # TODO
        'Acc-2': None,  # TODO
        'Acc-3': None,  # TODO
        'F1':    None,  # TODO
    }
""", """from sklearn.metrics import f1_score

def evaluate(pred, y):
    pred = np.clip(pred, -1, 1)
    nz = y != 0
    return {
        'MAE':   np.abs(pred - y).mean(),
        'Corr':  np.corrcoef(pred, y)[0, 1],
        'Acc-2': ((pred[nz] > 0) == (y[nz] > 0)).mean(),
        'Acc-3': (np.digitize(pred, [-0.1, 0.1]) == np.digitize(y, [-0.1, 0.1])).mean(),
        'F1':    f1_score(y[nz] > 0, pred[nz] > 0, average='weighted'),
    }
""")
code("check_8(evaluate)")

# ---------- 9
md("""## 练习 9：训练第一个模型 / Exercise 9: Train Your First Model

用 `sklearn.linear_model.Ridge` 做回归。/ Use `sklearn.linear_model.Ridge` for regression.

**目标 / Goal**:
1. 只用文本 `X[s]['T']`，得到测试集结果 `res_text`。/ Text only → test results `res_text`.
2. 把 T、A、V 拼起来（`np.concatenate(..., axis=1)`），得到 `res_fusion`。/ Concatenate T, A, V → `res_fusion`.

**纪律 / Rule**：`alpha` 从 `[0.1, 1, 10, 100, 1000]` 中按**验证集 MAE** 选；选定后测试集只评一次。/ Pick `alpha` by **validation MAE**; evaluate on test only once.

先补全挑 alpha 的函数，再完成两个实验。/ Complete the alpha-picking helper, then run both experiments.""")
ex("""from sklearn.linear_model import Ridge

def fit_best(Xtr, ytr, Xva, yva):
    best_mae, best_model = 1e9, None
    for a in [0.1, 1, 10, 100, 1000]:
        model = None   # TODO：Ridge(alpha=a) 在训练集上 fit / fit on train
        mae = None     # TODO：验证集 MAE（截断到 [-1, 1]）/ validation MAE (clip to [-1, 1])
        if mae < best_mae:
            best_mae, best_model = mae, model
    return best_model

res_text = None    # TODO
res_fusion = None  # TODO
""", """from sklearn.linear_model import Ridge

def fit_best(Xtr, ytr, Xva, yva):
    best_mae, best_model = 1e9, None
    for a in [0.1, 1, 10, 100, 1000]:
        model = Ridge(alpha=a).fit(Xtr, ytr)
        mae = np.abs(np.clip(model.predict(Xva), -1, 1) - yva).mean()
        if mae < best_mae:
            best_mae, best_model = mae, model
    return best_model

m = fit_best(X['train']['T'], Y['train'], X['valid']['T'], Y['valid'])
res_text = evaluate(m.predict(X['test']['T']), Y['test'])

cat = lambda s: np.concatenate([X[s]['T'], X[s]['A'], X[s]['V']], axis=1)
m = fit_best(cat('train'), Y['train'], cat('valid'), Y['valid'])
res_fusion = evaluate(m.predict(cat('test')), Y['test'])
""")
code("check_9(res_text, res_fusion)\npd.DataFrame({'只用文本': res_text, '三模态拼接': res_fusion}).T.round(3)")

# ---------- 10
md("""## 挑战题（没有检查）/ Challenges (no auto-check)

做完 9 题，你已亲手走完 MSA 的整条流水线。下面没有标准答案，结果可以直接和导师讨论。
After the 9 exercises you have built the whole MSA pipeline yourself. These have no fixed answer; bring your results to your advisor.

1. **只用声音、只用画面**各训练一次，谁更强？这和“人只听声音时的标签最接近最终标签”矛盾吗？/ Train **audio-only** and **vision-only**. Which is stronger? Does this contradict the fact that human audio-only labels are closest to the final label? Why?
2. **按视频重新切分**：现在测试视频都在训练集里出现过。用 `data[s]['id']`（格式 `video_xxxx$_$clip`）把 60 个视频按 42 / 9 / 9 重新划分，再跑练习 9，分数掉多少？/ **Re-split by video**: every test video also appears in train. Use `data[s]['id']` to split the 60 videos 42 / 9 / 9 and rerun Exercise 9. How much does the score drop?
3. **跳过练习 6 的清洗**，直接用原始特征跑三模态拼接，差多少？/ **Skip the cleaning in Exercise 6** and rerun fusion on raw features. How much worse is it?
4. **利用单模态标签**：用 `regression_labels_V` 训练一个“画面专家”，看它预测多模态标签 `y` 的效果。/ **Use unimodal labels**: train a "vision expert" on `regression_labels_V` and test how well it predicts the multimodal label `y`.""")
code("# 在这里写挑战题的代码 / Write your challenge code here\n")

nb['cells'] = C
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
out = 'CH-SIMS_练习_中英对照.ipynb' if not SOL else '_selftest_solution.ipynb'
nbf.write(nb, out)
print('wrote', out)
