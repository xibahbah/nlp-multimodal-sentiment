"""PyTorch 全套练习本：Part A 通用题 + Part B CH-SIMS 应用。--solution 生成答案版。"""
import sys
import nbformat as nbf

SOL = '--solution' in sys.argv
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))


def D(i, title, explain, todo, sol, check):
    md(f"### {i} {title}\n\n{explain.strip()}")
    code((sol if SOL else todo).strip() + '\n\n' + check.strip())


def sec(s):
    md(s)


# ============================ 封面 ============================
md("""
# PyTorch 从零到应用 / PyTorch from Zero to Application

| 部分 Part | 内容 Content | 题数 |
|---|---|---|
| **A 通用练习 / General drills** | 每题一个知识点，**不管后面用不用得上**。/ One concept per drill, whether or not Part B needs it. | ~85 |
| **B 应用到 CH-SIMS / Apply to CH-SIMS** | **只给需求和验收标准，没有代码骨架。** 自己回 Part A 挑工具。/ Requirements and acceptance tests only; pick your own tools from Part A. | 7 |

**做法 / How**：
1. 写 `# TODO` 的地方 → 运行这个格子 → 最后一行 `chk(...)` 自动判分。✅ 过，❌ 看提示。/ Fill the TODOs, run the cell, `chk(...)` grades it.
2. 随时运行 `progress()` 看进度。/ Run `progress()` any time.
3. 卡住超过 10 分钟就看 `PyTorch_全套_答案.ipynb`，**看完关掉自己重写**。/ Stuck > 10 min? Peek at the solution, close it, rewrite from memory.
4. 官方文档是你最好的朋友：`help(torch.xxx)` 或 https://pytorch.org/docs 。/ The docs are your best friend.

**需要的文件 / Files needed**（同一个文件夹 / same folder）：`torch_drills_checks.py`；Part B 另需 `chsims_prep.py`、`label.csv`、`Processed/unaligned_39.pkl`。

**安装 / Install**：`pip install torch numpy pandas`
""")

code("""
import copy, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch_drills_checks import chk, progress
print(torch.__version__)
""")

# ============================ A1 ============================
sec("""
---
# Part A — 通用练习 / General Drills

## A1 创建张量 / Creating Tensors

张量就是多维数组。和 numpy 的区别：能放 GPU、能自动求导。
A tensor is a multi-dimensional array that can live on a GPU and track gradients.

常用 / Common：`torch.tensor`、`zeros`、`ones`、`*_like`、`arange`、`linspace`、`eye`、`full`、`rand`、`randn`、`from_numpy`。
""")

D('A1.1', '从 list 创建 / From a list',
  "创建 `a = [1, 2, 3]`，**dtype 必须是 float32**（深度学习默认用 float32）。\nCreate `a` with dtype float32.",
  "a = None  # TODO", "a = torch.tensor([1., 2., 3.])", "chk('A1.1', a)")
D('A1.2', '全 0 / 全 1',
  "`z`：2×3 全 0。`o`：和 `z` 同形状的全 1，用 `ones_like`。\n`z`: 2×3 zeros. `o`: ones with the same shape (use `ones_like`).",
  "z = None  # TODO\no = None  # TODO", "z = torch.zeros(2, 3)\no = torch.ones_like(z)", "chk('A1.2', z, o)")
D('A1.3', '等差序列 / Ranges',
  "`r`：0 到 10（不含）步长 2。`l`：0 到 1 均匀取 5 个点。\n`r`: 0..10 step 2 (exclusive). `l`: 5 evenly spaced points in [0,1].",
  "r = None  # TODO\nl = None  # TODO", "r = torch.arange(0, 10, 2)\nl = torch.linspace(0, 1, 5)", "chk('A1.3', r, l)")
D('A1.4', '单位阵和常数阵 / Identity & constant',
  "`e`：3×3 单位阵。`f`：2×2 全是 7.0。\n`e`: 3×3 identity. `f`: 2×2 filled with 7.0.",
  "e = None  # TODO\nf = None  # TODO", "e = torch.eye(3)\nf = torch.full((2, 2), 7.)", "chk('A1.4', e, f)")
D('A1.5', '随机数 / Random',
  "先 `torch.manual_seed(0)`。`u`：3×4 均匀分布 [0,1)。`n`：1000 个标准正态。\nSeed first. `u`: uniform (3,4). `n`: 1000 standard normals.",
  "torch.manual_seed(0)\nu = None  # TODO\nn = None  # TODO", "torch.manual_seed(0)\nu = torch.rand(3, 4)\nn = torch.randn(1000)", "chk('A1.5', u, n)")
D('A1.6', 'numpy ↔ torch：共享内存 / Shared memory',
  "`from_numpy` **不复制**，和原数组共享内存；`torch.tensor(arr)` 会复制。用 `from_numpy` 建 `t`，然后改 `arr`，看 `t` 有没有跟着变。\n`from_numpy` shares memory; `torch.tensor` copies.",
  "arr = np.arange(6).reshape(2, 3)\nt = None  # TODO：from_numpy\narr[0, 0] = 100\nprint(t)",
  "arr = np.arange(6).reshape(2, 3)\nt = torch.from_numpy(arr)\narr[0, 0] = 100\nprint(t)", "chk('A1.6', t)")
D('A1.7', '类型转换 / dtype conversion',
  "`i = torch.tensor([1, 2, 3])` 默认是 int64。`f`：转成 float32。`b`：`i > 1` 得到布尔张量。\n**常见报错**：`expected Float but found Long`，就是忘了 `.float()`。",
  "i = torch.tensor([1, 2, 3])\nf = None  # TODO\nb = None  # TODO", "i = torch.tensor([1, 2, 3])\nf = i.float()\nb = i > 1", "chk('A1.7', i, f, b)")
D('A1.8', '取出 Python 数值 / Back to Python',
  "`s`：把 `torch.tensor(3.5)` 变成 Python float（`.item()`，算 loss 打印时天天用）。`lst`：把 2×2 张量变成嵌套 list。",
  "s = None    # TODO\nlst = None  # TODO", "s = torch.tensor(3.5).item()\nlst = torch.tensor([[1, 2], [3, 4]]).tolist()", "chk('A1.8', s, lst)")

# ============================ A2 ============================
sec("""
## A2 形状操作 / Shape Manipulation

80% 的 PyTorch bug 是形状不对。**养成习惯：每一步都 `print(x.shape)`。**
80% of PyTorch bugs are shape bugs. Print shapes constantly.
""")
D('A2.1', 'view / reshape',
  "`x = torch.arange(24)`。`a`：变成 (2,3,4)。`b`：变成 4 行，列数用 `-1` 让它自己算。",
  "x = torch.arange(24)\na = None  # TODO\nb = None  # TODO", "x = torch.arange(24)\na = x.view(2, 3, 4)\nb = x.reshape(4, -1)", "chk('A2.1', a, b)")
D('A2.2', 'unsqueeze / squeeze',
  "加一个长度为 1 的维 / 去掉长度为 1 的维。`v` 形状 (5,)。`col`：(5,1)。`row`：(1,5)。`back`：把 `col` 变回 (5,)。\n广播时经常需要 `x[:, None]`，它等价于 `unsqueeze(1)`。",
  "v = torch.randn(5)\ncol = None   # TODO\nrow = None   # TODO\nback = None  # TODO",
  "v = torch.randn(5)\ncol = v.unsqueeze(1)\nrow = v.unsqueeze(0)\nback = col.squeeze(1)", "chk('A2.2', col, row, back)")
D('A2.3', 'transpose / permute',
  "`x` 是 (B=2, T=3, D=4)。`y`：交换第 1、2 维 → (2,4,3)（Conv1d 需要这样）。`p`：把维度顺序变成 (D, B, T)。",
  "x = torch.arange(24).view(2, 3, 4)\ny = None  # TODO\np = None  # TODO",
  "x = torch.arange(24).view(2, 3, 4)\ny = x.transpose(1, 2)\np = x.permute(2, 0, 1)", "chk('A2.3', x, y, p)")
D('A2.4', 'cat vs stack',
  "`cat` 沿已有维拼接；`stack` 新建一维再叠。`a` 全 1、`b` 全 0，都是 (2,3)。`c0`：按行拼 (4,3)。`c1`：按列拼 (2,6)。`s`：stack (2,2,3)。\n**多模态融合里的“拼接”就是 `cat(dim=-1)`。**",
  "a, b = torch.ones(2, 3), torch.zeros(2, 3)\nc0 = None  # TODO\nc1 = None  # TODO\ns = None   # TODO",
  "a, b = torch.ones(2, 3), torch.zeros(2, 3)\nc0 = torch.cat([a, b], dim=0)\nc1 = torch.cat([a, b], dim=1)\ns = torch.stack([a, b])", "chk('A2.4', c0, c1, s)")
D('A2.5', 'flatten',
  "`x` (2,3,4) → `f` (2,12)，保留第 0 维（batch），后面压平。",
  "x = torch.randn(2, 3, 4)\nf = None  # TODO", "x = torch.randn(2, 3, 4)\nf = x.flatten(1)", "chk('A2.5', f)")
D('A2.6', 'expand / repeat',
  "`v = [1,2,3]`。`e`：不复制内存地扩成 (4,3)。`r`：真的复制成 `[1,2,3,1,2,3]`。",
  "v = torch.tensor([1, 2, 3])\ne = None  # TODO\nr = None  # TODO", "v = torch.tensor([1, 2, 3])\ne = v.expand(4, 3)\nr = v.repeat(2)", "chk('A2.6', e, r)")
D('A2.7', 'split / chunk',
  "`x = arange(10)`。`parts`：每块 3 个。`ch`：平均分成 2 块。",
  "x = torch.arange(10)\nparts = None  # TODO\nch = None     # TODO", "x = torch.arange(10)\nparts = x.split(3)\nch = x.chunk(2)", "chk('A2.7', parts, ch)")
D('A2.8', 'contiguous（一个经典报错）/ A classic error',
  "转置后的张量内存不连续，直接 `.view` 会报错。`flag`：`t.is_contiguous()` 的结果。`fix`：把 `t` 变成一维（先 `.contiguous()`，或者直接用 `.reshape`）。",
  "t = torch.randn(3, 4).t()\nflag = None  # TODO\n# t.view(-1)  # 取消注释看报错 / uncomment to see the error\nfix = None   # TODO",
  "t = torch.randn(3, 4).t()\nflag = t.is_contiguous()\nfix = t.contiguous().view(-1)", "chk('A2.8', flag, fix)")

# ============================ A3 ============================
sec("""
## A3 索引与 mask / Indexing & Masks

变长序列处理的核心就是 mask。CH-SIMS 每条视频的帧数不同，全靠 mask 区分真数据和补齐。
Masks are how you handle variable-length data.
""")
D('A3.1', '切片 / Slicing',
  "`x = arange(20).view(4,5)`。`row2`：第 2 行。`col_last`：最后一列。`sub`：第 1–2 行、每隔一列。",
  "x = torch.arange(20).view(4, 5)\nrow2 = None      # TODO\ncol_last = None  # TODO\nsub = None       # TODO",
  "x = torch.arange(20).view(4, 5)\nrow2 = x[2]\ncol_last = x[:, -1]\nsub = x[1:3, ::2]", "chk('A3.1', row2, col_last, sub)")
D('A3.2', '布尔索引 / Boolean indexing',
  "`pos`：`v` 中所有正数。`v2`：复制 `v`（`.clone()`），把负数改成 0。\n**不 clone 会改到原张量。**",
  "v = torch.tensor([-2., -1, 0, 1, 2])\npos = None  # TODO\nv2 = None   # TODO",
  "v = torch.tensor([-2., -1, 0, 1, 2])\npos = v[v > 0]\nv2 = v.clone()\nv2[v2 < 0] = 0", "chk('A3.2', pos, v2)")
D('A3.3', 'torch.where',
  "`w`：用 `where` 实现 ReLU。`sgn`：正数 → 1，负数 → -1，0 → 0（整数）。",
  "v = torch.tensor([-2., -1, 0, 1, 2])\nw = None    # TODO\nsgn = None  # TODO",
  "v = torch.tensor([-2., -1, 0, 1, 2])\nw = torch.where(v > 0, v, 0.)\nsgn = torch.where(v > 0, 1, torch.where(v < 0, -1, 0))", "chk('A3.3', w, sgn)")
D('A3.4', 'masked_fill + softmax（attention 的核心一步）',
  "`scores` 是注意力分数，`pad` 为 True 的位置是补齐。把补齐位置填成 `-inf` 再 softmax，补齐的权重就变成 0。",
  "torch.manual_seed(0)\nscores = torch.randn(2, 4)\npad = torch.tensor([[False, False, True, True], [False, False, False, True]])\nattn = None  # TODO",
  "torch.manual_seed(0)\nscores = torch.randn(2, 4)\npad = torch.tensor([[False, False, True, True], [False, False, False, True]])\nattn = scores.masked_fill(pad, float('-inf')).softmax(-1)", "chk('A3.4', pad, attn)")
D('A3.5', 'argmax / topk',
  "`pred`：每行最大值的下标（分类预测）。`vals, idx`：每行前 2 大的值和下标。",
  "torch.manual_seed(0)\nlogits = torch.randn(3, 5)\npred = None        # TODO\nvals, idx = None, None  # TODO",
  "torch.manual_seed(0)\nlogits = torch.randn(3, 5)\npred = logits.argmax(dim=1)\nvals, idx = logits.topk(2, dim=1)", "chk('A3.5', logits, pred, vals, idx)")
D('A3.6', '用下标列表取 / Fancy indexing',
  "`picked`：取 `x` 的第 0、3、7 个。",
  "x = torch.arange(10) * 10\npicked = None  # TODO", "x = torch.arange(10) * 10\npicked = x[[0, 3, 7]]", "chk('A3.6', picked)")
D('A3.7', 'gather',
  "每行按 `idx` 取一个元素：第 0 行取第 1 列，第 1 行取第 0 列，第 2 行取第 3 列。",
  "x = torch.arange(12).view(3, 4)\nidx = torch.tensor([[1], [0], [3]])\ng = None  # TODO",
  "x = torch.arange(12).view(3, 4)\nidx = torch.tensor([[1], [0], [3]])\ng = x.gather(1, idx)", "chk('A3.7', x, g)")
D('A3.8', '由长度生成 mask（必会）/ Lengths → mask (must know)',
  "三条序列的有效长度是 `[3,1,4]`，补齐到 `T=5`。生成 (3,5) 的 mask，有效位置为 1。\n提示：`arange(T)` 是 (T,)，`lengths` 是 (B,)，用广播比较。",
  "lengths = torch.tensor([3, 1, 4])\nT = 5\nmask = None  # TODO",
  "lengths = torch.tensor([3, 1, 4])\nT = 5\nmask = torch.arange(T)[None, :] < lengths[:, None]", "chk('A3.8', mask)")

# ============================ A4 ============================
sec("""
## A4 运算与广播 / Math & Broadcasting

**广播规则**：从最后一维往前对齐，维度相等或其中一个是 1 就能运算。
**Broadcasting**: align shapes from the right; sizes must match or be 1.
""")
D('A4.1', '逐元素 vs 点积 / Elementwise vs dot',
  "`s = a+b`，`p = a*b`（逐元素），`d = a@b`（点积）。",
  "a, b = torch.tensor([1., 2, 3]), torch.tensor([4., 5, 6])\ns, p, d = None, None, None  # TODO",
  "a, b = torch.tensor([1., 2, 3]), torch.tensor([4., 5, 6])\ns, p, d = a + b, a * b, a @ b", "chk('A4.1', s, p, d)")
D('A4.2', '矩阵乘法 / matmul',
  "`C = A @ B`：(2,3)@(3,4)。`Y`：`X` 是 (5,2,3)，每个都乘 `B` → (5,2,4)。**`nn.Linear` 内部就是这个。**",
  "A, B, X = torch.randn(2, 3), torch.randn(3, 4), torch.randn(5, 2, 3)\nC = None  # TODO\nY = None  # TODO",
  "A, B, X = torch.randn(2, 3), torch.randn(3, 4), torch.randn(5, 2, 3)\nC = A @ B\nY = X @ B", "chk('A4.2', A, B, X, C, Y)")
D('A4.3', '广播：每列减均值 / Center columns',
  "`xc`：每列减去该列均值。`mean(0, keepdim=True)` 是 (1,3)，会自动广播到 (4,3)。",
  "x = torch.randn(4, 3)\nxc = None  # TODO", "x = torch.randn(4, 3)\nxc = x - x.mean(0, keepdim=True)", "chk('A4.3', xc)")
D('A4.4', '沿某一维求和 / Reductions',
  "`x` (2,3,4)。`s1`：沿 dim=1 求和 → (2,4)。`m`：沿最后一维求均值并保留维度 → (2,3,1)。`mx`：沿 dim=2 求最大值 → (2,3)。\n**`dim=k` 就是把第 k 维消掉。**",
  "x = torch.randn(2, 3, 4)\ns1 = None  # TODO\nm = None   # TODO\nmx = None  # TODO",
  "x = torch.randn(2, 3, 4)\ns1 = x.sum(dim=1)\nm = x.mean(dim=-1, keepdim=True)\nmx = x.max(dim=2).values", "chk('A4.4', x, s1, m, mx)")
D('A4.5', '标准化 / Standardize',
  "`X` (100,5)，每列减均值再除以标准差（用 `unbiased=False`，或者在分母加 1e-8）。这就是练习 1 里清洗的那一步。",
  "torch.manual_seed(0)\nX = torch.randn(100, 5) * 3 + 7\nZ = None  # TODO",
  "torch.manual_seed(0)\nX = torch.randn(100, 5) * 3 + 7\nZ = (X - X.mean(0)) / X.std(0, unbiased=False)", "chk('A4.5', Z)")
D('A4.6', 'softmax / log_softmax',
  "`p`：每行 softmax。`lp`：每行 log_softmax（数值更稳定，算 loss 时用它）。",
  "logits = torch.randn(4, 3)\np = None   # TODO\nlp = None  # TODO",
  "logits = torch.randn(4, 3)\np = logits.softmax(dim=-1)\nlp = logits.log_softmax(dim=-1)", "chk('A4.6', p, lp)")
D('A4.7', 'einsum：外积（TFN 的核心）/ Outer product',
  "对 batch 里每个样本，`a[b]` (3,) 和 `b[b]` (4,) 做外积 → `o` (B,3,4)。用 `torch.einsum('bi,bj->bij', ...)`。",
  "a, b = torch.randn(2, 3), torch.randn(2, 4)\no = None  # TODO",
  "a, b = torch.randn(2, 3), torch.randn(2, 4)\no = torch.einsum('bi,bj->bij', a, b)", "chk('A4.7', a, b, o)")
D('A4.8', '范数和余弦相似度 / Norm & cosine',
  "`cos`：`u` 和 `v` 每行的余弦相似度。`n`：`u` 每行的 L2 范数。",
  "u, v = torch.randn(5, 8), torch.randn(5, 8)\ncos = None  # TODO\nn = None    # TODO",
  "u, v = torch.randn(5, 8), torch.randn(5, 8)\ncos = F.cosine_similarity(u, v, dim=-1)\nn = u.norm(dim=-1)", "chk('A4.8', u, v, cos, n)")

# ============================ A5 ============================
sec("""
## A5 自动求导 / Autograd

`requires_grad=True` 的张量会被追踪；对一个标量调用 `.backward()`，梯度就存进 `.grad`。
Tensors with `requires_grad=True` are tracked; calling `.backward()` on a scalar fills `.grad`.
""")
D('A5.1', '第一个梯度 / First gradient',
  "$y = x^2 + 2x$，在 $x=3$ 处求 $dy/dx$。答案应该是 8。",
  "x = torch.tensor(3., requires_grad=True)\ny = None  # TODO\n# TODO：backward\ng = x.grad",
  "x = torch.tensor(3., requires_grad=True)\ny = x ** 2 + 2 * x\ny.backward()\ng = x.grad", "chk('A5.1', g)")
D('A5.2', '向量参数 / Vector params',
  "$L = \\sum w_i^2$，求 $\\partial L/\\partial w$。",
  "w = torch.tensor([1., 2, 3], requires_grad=True)\n# TODO：算 loss 并 backward", "w = torch.tensor([1., 2, 3], requires_grad=True)\n(w ** 2).sum().backward()", "chk('A5.2', w)")
D('A5.3', '梯度会累加！/ Gradients accumulate!',
  "把 A5.2 的 loss 算两次、backward 两次，记下 `g_twice = w.grad.clone()`，再用 `w.grad.zero_()` 清零。\n**这就是训练循环里必须 `optimizer.zero_grad()` 的原因。**",
  "w = torch.tensor([1., 2, 3], requires_grad=True)\n# TODO：backward 两次 / twice\ng_twice = None  # TODO\n# TODO：清零 / zero",
  "w = torch.tensor([1., 2, 3], requires_grad=True)\nfor _ in range(2):\n    (w ** 2).sum().backward()\ng_twice = w.grad.clone()\nw.grad.zero_()", "chk('A5.3', w, g_twice)")
D('A5.4', 'no_grad / detach',
  "`z`：在 `with torch.no_grad():` 里算 `w * 2`。`d`：`w.detach()`，得到一个不带梯度的副本（共享数据）。**预测和评价时都用 no_grad。**",
  "w = torch.randn(3, requires_grad=True)\nz = None  # TODO\nd = None  # TODO",
  "w = torch.randn(3, requires_grad=True)\nwith torch.no_grad():\n    z = w * 2\nd = w.detach()", "chk('A5.4', w, z, d)")
D('A5.5', '手写梯度下降 / Manual gradient descent',
  "最小化 $f(x)=(x-5)^2$，从 $x=0$ 开始，学习率 0.1，走 100 步。每一步：算 f → backward → **在 no_grad 里** `x -= lr * x.grad` → 清零梯度。",
  "x = torch.tensor(0., requires_grad=True)\nfor step in range(100):\n    pass  # TODO\nprint(x)",
  "x = torch.tensor(0., requires_grad=True)\nfor step in range(100):\n    f = (x - 5) ** 2\n    f.backward()\n    with torch.no_grad():\n        x -= 0.1 * x.grad\n    x.grad.zero_()\nprint(x)", "chk('A5.5', x)")
D('A5.6', '手写线性回归 / Linear regression by hand',
  "数据来自 $y = 3x + 2 +$ 噪声。参数 `w, b` 从 0 开始，loss 用 MSE，学习率 0.1，训练 1000 步。",
  "torch.manual_seed(0)\nX = torch.rand(100) * 2\nY = 3 * X + 2 + 0.1 * torch.randn(100)\nw = torch.zeros((), requires_grad=True)\nb = torch.zeros((), requires_grad=True)\nfor step in range(1000):\n    pass  # TODO\nprint(w.item(), b.item())",
  "torch.manual_seed(0)\nX = torch.rand(100) * 2\nY = 3 * X + 2 + 0.1 * torch.randn(100)\nw = torch.zeros((), requires_grad=True)\nb = torch.zeros((), requires_grad=True)\nfor step in range(1000):\n    loss = ((w * X + b - Y) ** 2).mean()\n    loss.backward()\n    with torch.no_grad():\n        w -= 0.1 * w.grad\n        b -= 0.1 * b.grad\n    w.grad.zero_(); b.grad.zero_()\nprint(w.item(), b.item())",
  "chk('A5.6', w, b)")

# ============================ A6 ============================
sec("""
## A6 网络层与 `nn.Module` / Layers & Modules

`nn.Module` = 参数 + `forward`。层也是 Module，可以一层套一层。
A Module = parameters + `forward`. Modules nest.
""")
D('A6.1', 'nn.Linear',
  "`lin = nn.Linear(4, 2)`，输入 (10,4) 得到 `out`。`n_params`：数一下参数总量（`sum(p.numel() for p in lin.parameters())`）。",
  "lin = nn.Linear(4, 2)\nout = None       # TODO\nn_params = None  # TODO",
  "lin = nn.Linear(4, 2)\nout = lin(torch.randn(10, 4))\nn_params = sum(p.numel() for p in lin.parameters())", "chk('A6.1', out, n_params)")
D('A6.2', '激活函数 / Activations',
  "对 `x = [-1, 0, 1]` 分别算 ReLU、Sigmoid、Tanh（`F.relu`、`torch.sigmoid`、`torch.tanh`，或者用 `nn.ReLU()` 这类层）。",
  "x = torch.tensor([-1., 0, 1])\nr, s, t = None, None, None  # TODO",
  "x = torch.tensor([-1., 0, 1])\nr, s, t = F.relu(x), torch.sigmoid(x), torch.tanh(x)", "chk('A6.2', r, s, t)")
D('A6.3', 'Dropout：train vs eval',
  "`d = nn.Dropout(0.5)`，输入全 1。`d.train()` 下得到 `out_train`，`d.eval()` 下得到 `out_eval`。观察两者的区别。\n**忘记 `model.eval()` 是最常见的评价 bug。**",
  "torch.manual_seed(0)\nd = nn.Dropout(0.5)\nx = torch.ones(1000)\nout_train = None  # TODO\nout_eval = None   # TODO",
  "torch.manual_seed(0)\nd = nn.Dropout(0.5)\nx = torch.ones(1000)\nd.train(); out_train = d(x)\nd.eval(); out_eval = d(x)", "chk('A6.3', out_train, out_eval)")
D('A6.4', 'LayerNorm',
  "对每个样本的 8 个特征做归一化。`y = nn.LayerNorm(8)(x)`。（BatchNorm 是对每个特征跨 batch 归一化，变长序列里一般用 LayerNorm。）",
  "x = torch.randn(4, 8) * 5 + 3\ny = None  # TODO", "x = torch.randn(4, 8) * 5 + 3\ny = nn.LayerNorm(8)(x)", "chk('A6.4', y)")
D('A6.5', 'Embedding',
  "`emb = nn.Embedding(10, 3)`：10 个 id，每个对应一个 3 维向量。查 `ids = [1, 5, 5]`。（文本模型的第一层就是它。）",
  "emb = nn.Embedding(10, 3)\nids = torch.tensor([1, 5, 5])\nout = None  # TODO", "emb = nn.Embedding(10, 3)\nids = torch.tensor([1, 5, 5])\nout = emb(ids)", "chk('A6.5', emb, out)")
D('A6.6', 'nn.Sequential',
  "`mlp`：Linear(4,16) → ReLU → Linear(16,1)。输入 (7,4) 得到 `y`。",
  "mlp = None  # TODO\ny = None    # TODO",
  "mlp = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))\ny = mlp(torch.randn(7, 4))", "chk('A6.6', mlp, y)")
D('A6.7', '自定义 Module：双塔 / Custom: two towers',
  "`TwoTower(d1, d2, h)`：两个输入各过一个 `Linear(·, h)`，再拼接 → (B, 2h)。**这就是最简单的多模态融合。**",
  "class TwoTower(nn.Module):\n    def __init__(self, d1, d2, h):\n        super().__init__()\n        # TODO\n\n    def forward(self, x1, x2):\n        pass  # TODO",
  "class TwoTower(nn.Module):\n    def __init__(self, d1, d2, h):\n        super().__init__()\n        self.f1, self.f2 = nn.Linear(d1, h), nn.Linear(d2, h)\n\n    def forward(self, x1, x2):\n        return torch.cat([self.f1(x1), self.f2(x2)], dim=-1)",
  "chk('A6.7', TwoTower)")
D('A6.8', 'ModuleList + 残差 / ModuleList + residual',
  "`ResStack(d, n)`：n 个 `Linear(d,d)`，放进 `nn.ModuleList`；forward 里循环：`x = x + relu(layer(x))`。\n**坑：用普通 Python list 存层，参数不会被注册，optimizer 看不到它们。**",
  "class ResStack(nn.Module):\n    def __init__(self, d, n):\n        super().__init__()\n        self.layers = None  # TODO\n\n    def forward(self, x):\n        pass  # TODO",
  "class ResStack(nn.Module):\n    def __init__(self, d, n):\n        super().__init__()\n        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(n)])\n\n    def forward(self, x):\n        for layer in self.layers:\n            x = x + F.relu(layer(x))\n        return x",
  "chk('A6.8', ResStack)")
D('A6.9', '查看与冻结参数 / Inspect & freeze',
  "对 A6.6 的 `mlp`：`names` 是所有参数名。然后冻结第一层（`requires_grad_(False)`），`n_trainable` 是剩下可训练的参数数量。",
  "names = None        # TODO\n# TODO：冻结 mlp[0]\nn_trainable = None  # TODO",
  "names = [n for n, _ in mlp.named_parameters()]\nmlp[0].requires_grad_(False)\nn_trainable = sum(p.numel() for p in mlp.parameters() if p.requires_grad)", "chk('A6.9', names, n_trainable)")

# ============================ A7 ============================
sec("""
## A7 损失函数 / Loss Functions

回归：MSE、L1、Huber。分类：CrossEntropy（多类）、BCEWithLogits（二类）。**后两个都直接吃 logits，不要先 softmax/sigmoid。**
Regression: MSE/L1/Huber. Classification: CrossEntropy / BCEWithLogits, which take raw logits.
""")
D('A7.1', 'MSE 与 L1（手写）/ by hand',
  "不用 `nn`，手写 `mse` 和 `l1`。",
  "pred, target = torch.randn(10), torch.randn(10)\nmse = None  # TODO\nl1 = None   # TODO",
  "pred, target = torch.randn(10), torch.randn(10)\nmse = ((pred - target) ** 2).mean()\nl1 = (pred - target).abs().mean()", "chk('A7.1', pred, target, mse, l1)")
D('A7.2', 'CrossEntropy',
  "3 个样本、4 个类别。`labels` 必须是 long 类型的类别下标。",
  "logits = torch.randn(3, 4)\nlabels = torch.tensor([0, 3, 1])\nce = None  # TODO",
  "logits = torch.randn(3, 4)\nlabels = torch.tensor([0, 3, 1])\nce = nn.CrossEntropyLoss()(logits, labels)", "chk('A7.2', logits, labels, ce)")
D('A7.3', 'BCEWithLogits',
  "二分类：`z` 是 logits，`yb` 是 0/1 的 float 标签。",
  "z = torch.randn(6)\nyb = torch.tensor([0., 1, 1, 0, 1, 0])\nbce = None  # TODO",
  "z = torch.randn(6)\nyb = torch.tensor([0., 1, 1, 0, 1, 0])\nbce = nn.BCEWithLogitsLoss()(z, yb)", "chk('A7.3', z, yb, bce)")
D('A7.4', "逐样本 loss + mask / `reduction='none'`",
  "`per`：每个元素的 L1 损失（不求平均）。`masked`：只对 `m == 1` 的位置求平均。（序列模型里很常用。）",
  "pred, target = torch.randn(8), torch.randn(8)\nm = torch.tensor([1., 1, 1, 0, 0, 1, 0, 1])\nper = None     # TODO\nmasked = None  # TODO",
  "pred, target = torch.randn(8), torch.randn(8)\nm = torch.tensor([1., 1, 1, 0, 0, 1, 0, 1])\nper = F.l1_loss(pred, target, reduction='none')\nmasked = (per * m).sum() / m.sum()", "chk('A7.4', pred, target, m, per, masked)")
D('A7.5', 'Huber',
  "误差小时像 MSE，误差大时像 L1，对离群点更稳。`delta=1.0`。",
  "pred, target = torch.randn(10) * 3, torch.randn(10)\nh = None  # TODO",
  "pred, target = torch.randn(10) * 3, torch.randn(10)\nh = nn.HuberLoss(delta=1.0)(pred, target)", "chk('A7.5', pred, target, h)")

# ============================ A8 ============================
sec("""
## A8 优化器 / Optimizers

训练一步的固定五步 / The 5 steps：`opt.zero_grad()` → `pred = model(x)` → `loss = loss_fn(pred, y)` → `loss.backward()` → `opt.step()`。
""")
D('A8.1', '用 optim.SGD 重写 A5.6 / Redo A5.6 with SGD',
  "同样的数据，这次用 `torch.optim.SGD([w, b], lr=0.1)`，套上面的五步。",
  "torch.manual_seed(0)\nX = torch.rand(100) * 2\nY = 3 * X + 2 + 0.1 * torch.randn(100)\nw = torch.zeros((), requires_grad=True)\nb = torch.zeros((), requires_grad=True)\nopt = None  # TODO\nfor step in range(1000):\n    pass  # TODO",
  "torch.manual_seed(0)\nX = torch.rand(100) * 2\nY = 3 * X + 2 + 0.1 * torch.randn(100)\nw = torch.zeros((), requires_grad=True)\nb = torch.zeros((), requires_grad=True)\nopt = torch.optim.SGD([w, b], lr=0.1)\nfor step in range(1000):\n    opt.zero_grad()\n    loss = ((w * X + b - Y) ** 2).mean()\n    loss.backward()\n    opt.step()",
  "chk('A8.1', w, b)")
D('A8.2', 'Adam 训练一个 MLP / Adam on an MLP',
  "用 `nn.Linear(4,1)` 生成目标，训练一个新的 `Sequential(Linear(4,16), ReLU, Linear(16,1))`，Adam lr=1e-2，200 步。每步把 loss 存进 `losses`。",
  "torch.manual_seed(0)\nXa = torch.randn(256, 4)\nYa = nn.Linear(4, 1)(Xa).detach()\nmodel = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))\nopt = None  # TODO\nlosses = []\n# TODO：200 步",
  "torch.manual_seed(0)\nXa = torch.randn(256, 4)\nYa = nn.Linear(4, 1)(Xa).detach()\nmodel = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))\nopt = torch.optim.Adam(model.parameters(), lr=1e-2)\nlosses = []\nfor step in range(200):\n    opt.zero_grad()\n    loss = F.mse_loss(model(Xa), Ya)\n    loss.backward()\n    opt.step()\n    losses.append(loss.item())",
  "chk('A8.2', losses)")
D('A8.3', 'weight decay（L2 正则）',
  "写一个函数 `train_norm(wd)`：同样的数据和模型，`Adam(lr=1e-2, weight_decay=wd)` 训练 300 步，返回第一层权重的范数。`norm0 = train_norm(0)`，`norm1 = train_norm(0.1)`。",
  "def train_norm(wd):\n    torch.manual_seed(1)\n    m = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))\n    pass  # TODO\n\nnorm0, norm1 = None, None  # TODO",
  "def train_norm(wd):\n    torch.manual_seed(1)\n    m = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))\n    o = torch.optim.Adam(m.parameters(), lr=1e-2, weight_decay=wd)\n    for _ in range(300):\n        o.zero_grad(); F.mse_loss(m(Xa), Ya).backward(); o.step()\n    return m[0].weight.norm().item()\n\nnorm0, norm1 = train_norm(0), train_norm(0.1)\nprint(norm0, norm1)",
  "chk('A8.3', norm0, norm1)")
D('A8.4', '学习率调度 / LR scheduler',
  "`SGD(lr=0.1)` + `StepLR(step_size=10, gamma=0.5)`。模拟 25 个 epoch：每个 epoch 先记录当前 lr（`opt.param_groups[0]['lr']`），再 `opt.step()` 和 `sched.step()`。",
  "p = nn.Parameter(torch.zeros(1))\nopt = torch.optim.SGD([p], lr=0.1)\nsched = None  # TODO\nlrs = []\n# TODO",
  "p = nn.Parameter(torch.zeros(1))\nopt = torch.optim.SGD([p], lr=0.1)\nsched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)\nlrs = []\nfor ep in range(25):\n    lrs.append(opt.param_groups[0]['lr'])\n    opt.step()\n    sched.step()",
  "chk('A8.4', lrs)")
D('A8.5', '梯度裁剪 / Gradient clipping',
  "loss 乘了 1000，梯度会很大。backward 之后用 `nn.utils.clip_grad_norm_(model.parameters(), 1.0)` 把总范数裁到 1。（RNN 训练常用。）",
  "model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))\nloss = F.mse_loss(model(Xa), Ya) * 1000\nloss.backward()\n# TODO",
  "model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))\nloss = F.mse_loss(model(Xa), Ya) * 1000\nloss.backward()\nnn.utils.clip_grad_norm_(model.parameters(), 1.0)",
  "chk('A8.5', model)")
D('A8.6', '参数组：不同部分不同学习率 / Param groups',
  "`model[0]` 用 lr=1e-3（比如预训练的部分），`model[2]` 用 lr=1e-2（新加的头）。",
  "model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))\nopt = None  # TODO：Adam([{'params': ..., 'lr': ...}, {...}])",
  "model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))\nopt = torch.optim.Adam([{'params': model[0].parameters(), 'lr': 1e-3},\n                        {'params': model[2].parameters(), 'lr': 1e-2}])",
  "chk('A8.6', opt)")

# ============================ A9 ============================
sec("""
## A9 数据管道 / Data Pipeline

- `Dataset`：第 i 个样本是什么。/ What is sample i.
- `DataLoader`：怎么把样本组成 batch（`collate_fn`）、要不要打乱。/ How samples become batches.
""")
D('A9.1', 'TensorDataset + DataLoader',
  "10 个样本，batch_size=4。`n_batches`：有几个 batch。`last_size`：最后一个 batch 有几个样本。`n_drop`：加 `drop_last=True` 后有几个 batch。",
  "ds = TensorDataset(torch.randn(10, 3), torch.randn(10))\nn_batches = None  # TODO\nlast_size = None  # TODO\nn_drop = None     # TODO",
  "ds = TensorDataset(torch.randn(10, 3), torch.randn(10))\nbatches = list(DataLoader(ds, batch_size=4))\nn_batches, last_size = len(batches), len(batches[-1][0])\nn_drop = len(DataLoader(ds, batch_size=4, drop_last=True))",
  "chk('A9.1', n_batches, last_size, n_drop)")
D('A9.2', '自定义 Dataset / Custom Dataset',
  "`SquareDS(n)`：第 i 个样本是 `(tensor(float(i)), tensor(float(i**2)))`。",
  "class SquareDS(Dataset):\n    def __init__(self, n):\n        pass  # TODO\n    def __len__(self):\n        pass  # TODO\n    def __getitem__(self, i):\n        pass  # TODO",
  "class SquareDS(Dataset):\n    def __init__(self, n):\n        self.n = n\n    def __len__(self):\n        return self.n\n    def __getitem__(self, i):\n        return torch.tensor(float(i)), torch.tensor(float(i ** 2))",
  "chk('A9.2', SquareDS)")
D('A9.3', '返回字典的 Dataset / Dict samples',
  "写一个 Dataset，每个样本返回 `{'x': (2,) 的张量, 'y': 标量张量}`，用 DataLoader(batch_size=4) 取出第一个 `batch`。默认的 collate 会逐键叠起来。**样本字段多时用字典最清楚，CH-SIMS 就是这样。**",
  "class DictDS(Dataset):\n    pass  # TODO\n\nbatch = None  # TODO",
  "class DictDS(Dataset):\n    def __init__(self):\n        self.x, self.y = torch.randn(10, 2), torch.randn(10)\n    def __len__(self):\n        return 10\n    def __getitem__(self, i):\n        return {'x': self.x[i], 'y': self.y[i]}\n\nbatch = next(iter(DataLoader(DictDS(), batch_size=4)))",
  "chk('A9.3', batch)")
D('A9.4', 'pad_sequence：变长序列补齐 / Padding',
  "三条序列长度分别为 3、5、2，每帧 4 维。用 `pad_sequence(..., batch_first=True)` 补齐成 (3,5,4)，`lengths` 记录原长。",
  "seqs = [torch.randn(3, 4), torch.randn(5, 4), torch.randn(2, 4)]\npadded = None   # TODO\nlengths = None  # TODO",
  "seqs = [torch.randn(3, 4), torch.randn(5, 4), torch.randn(2, 4)]\npadded = pad_sequence(seqs, batch_first=True)\nlengths = torch.tensor([len(s) for s in seqs])", "chk('A9.4', padded, lengths)")
D('A9.5', '自定义 collate_fn / Custom collate_fn',
  "样本是 `(序列 (Tᵢ, D), 标签)` 且 Tᵢ 不同，默认 collate 会报错。写 `collate(samples)` → 返回 `(x 补齐后, lengths, mask, y)`。用到 A9.4 和 A3.8。",
  "def collate(samples):\n    pass  # TODO",
  "def collate(samples):\n    xs, ys = zip(*samples)\n    x = pad_sequence(xs, batch_first=True)\n    lengths = torch.tensor([len(s) for s in xs])\n    mask = torch.arange(x.shape[1])[None] < lengths[:, None]\n    return x, lengths, mask, torch.stack(ys)",
  "chk('A9.5', collate)")
D('A9.6', 'random_split',
  "100 个样本按 80/20 随机切分，用 `generator=torch.Generator().manual_seed(0)` 保证可复现。",
  "ds = TensorDataset(torch.randn(100, 3))\ntr, va = None, None  # TODO",
  "ds = TensorDataset(torch.randn(100, 3))\ntr, va = random_split(ds, [80, 20], generator=torch.Generator().manual_seed(0))", "chk('A9.6', tr, va)")

# ============================ A10 ============================
sec("""
## A10 完整的小训练 / Complete Mini Trainings

把 A5–A9 串起来。三个小问题：回归、二分类、多分类 + 早停。
Put A5–A9 together.
""")
D('A10.1', '回归：拟合 sin(x) / Fit sin(x)',
  "训练 MLP（1→64→Tanh→64→Tanh→1）拟合 sin。全量 batch，Adam lr=1e-2，2000 步。`test_mse` 是测试集上的 MSE（用 no_grad）。",
  "torch.manual_seed(0)\nx = torch.linspace(-3, 3, 400)[:, None]\ny = torch.sin(x)\nperm = torch.randperm(400)\ntr, te = perm[:300], perm[300:]\nnet = None  # TODO\n# TODO：训练 / train\ntest_mse = None  # TODO",
  "torch.manual_seed(0)\nx = torch.linspace(-3, 3, 400)[:, None]\ny = torch.sin(x)\nperm = torch.randperm(400)\ntr, te = perm[:300], perm[300:]\nnet = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))\nopt = torch.optim.Adam(net.parameters(), lr=1e-2)\nfor step in range(2000):\n    opt.zero_grad(); F.mse_loss(net(x[tr]), y[tr]).backward(); opt.step()\nwith torch.no_grad():\n    test_mse = F.mse_loss(net(x[te]), y[te]).item()\nprint(test_mse)",
  "chk('A10.1', test_mse)")
D('A10.2', '二分类：两团点 / Binary classification',
  "两团二维高斯点，标签 0/1。模型输出 1 个 logit，用 `BCEWithLogitsLoss`。用 DataLoader(batch 32, shuffle) 训练 20 个 epoch。`acc`：测试准确率（logit > 0 判为 1）。",
  "torch.manual_seed(0)\nXb = torch.cat([torch.randn(300, 2) + 2, torch.randn(300, 2) - 2])\nYb = torch.cat([torch.ones(300), torch.zeros(300)])\nperm = torch.randperm(600)\ntrain_ds = TensorDataset(Xb[perm[:500]], Yb[perm[:500]])\nXte, Yte = Xb[perm[500:]], Yb[perm[500:]]\n# TODO\nacc = None",
  "torch.manual_seed(0)\nXb = torch.cat([torch.randn(300, 2) + 2, torch.randn(300, 2) - 2])\nYb = torch.cat([torch.ones(300), torch.zeros(300)])\nperm = torch.randperm(600)\ntrain_ds = TensorDataset(Xb[perm[:500]], Yb[perm[:500]])\nXte, Yte = Xb[perm[500:]], Yb[perm[500:]]\nclf = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))\nopt = torch.optim.Adam(clf.parameters(), lr=1e-2)\nloss_fn = nn.BCEWithLogitsLoss()\nfor ep in range(20):\n    clf.train()\n    for xb, yb in DataLoader(train_ds, batch_size=32, shuffle=True):\n        opt.zero_grad(); loss_fn(clf(xb).squeeze(-1), yb).backward(); opt.step()\nclf.eval()\nwith torch.no_grad():\n    acc = ((clf(Xte).squeeze(-1) > 0).float() == Yte).float().mean().item()\nprint(acc)",
  "chk('A10.2', acc)")
D('A10.3', '多分类 + 早停（写一个通用 fit）/ Multiclass + early stopping',
  "三团点、三个类别，切成 train/valid/test。写 `fit(model, train_loader, valid_loader, epochs=100, patience=10)`：\n- 每个 epoch 训练后算**验证集**准确率；\n- 更好就 `copy.deepcopy(model.state_dict())` 存下来；\n- 连续 `patience` 轮没进步就停；\n- 最后载回最好的参数，返回 `(model, best_epoch)`。\n\n**这个 fit 你在 Part B 会再用到（要改成回归版）。**",
  "torch.manual_seed(0)\ncenters = torch.tensor([[0., 3], [-3, -2], [3, -2]])\nXm = torch.cat([torch.randn(200, 2) * 1.2 + c for c in centers])\nYm = torch.arange(3).repeat_interleave(200)\nperm = torch.randperm(600)\nsplits = perm[:400], perm[400:500], perm[500:]\nmk = lambda idx, sh: DataLoader(TensorDataset(Xm[idx], Ym[idx]), batch_size=32, shuffle=sh)\ntr_l, va_l, te_l = mk(splits[0], True), mk(splits[1], False), mk(splits[2], False)\n\ndef accuracy(model, loader):\n    pass  # TODO\n\ndef fit(model, train_loader, valid_loader, epochs=100, patience=10):\n    pass  # TODO\n\nmodel, best_epoch = None, None  # TODO\nacc = None  # TODO：测试准确率",
  "torch.manual_seed(0)\ncenters = torch.tensor([[0., 3], [-3, -2], [3, -2]])\nXm = torch.cat([torch.randn(200, 2) * 1.2 + c for c in centers])\nYm = torch.arange(3).repeat_interleave(200)\nperm = torch.randperm(600)\nsplits = perm[:400], perm[400:500], perm[500:]\nmk = lambda idx, sh: DataLoader(TensorDataset(Xm[idx], Ym[idx]), batch_size=32, shuffle=sh)\ntr_l, va_l, te_l = mk(splits[0], True), mk(splits[1], False), mk(splits[2], False)\n\ndef accuracy(model, loader):\n    model.eval(); correct = n = 0\n    with torch.no_grad():\n        for xb, yb in loader:\n            correct += (model(xb).argmax(1) == yb).sum().item(); n += len(yb)\n    return correct / n\n\ndef fit(model, train_loader, valid_loader, epochs=100, patience=10):\n    opt = torch.optim.Adam(model.parameters(), lr=1e-2)\n    best, best_state, best_epoch, wait = -1, None, 0, 0\n    for ep in range(1, epochs + 1):\n        model.train()\n        for xb, yb in train_loader:\n            opt.zero_grad(); F.cross_entropy(model(xb), yb).backward(); opt.step()\n        a = accuracy(model, valid_loader)\n        if a > best:\n            best, best_state, best_epoch, wait = a, copy.deepcopy(model.state_dict()), ep, 0\n        else:\n            wait += 1\n            if wait >= patience:\n                break\n    model.load_state_dict(best_state)\n    return model, best_epoch\n\nmodel, best_epoch = fit(nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 3)), tr_l, va_l)\nacc = accuracy(model, te_l)\nprint(best_epoch, acc)",
  "chk('A10.3', acc, best_epoch)")

# ============================ A11 ============================
sec("""
## A11 序列模型 / Sequence Models

处理 (B, T, D) 的几种办法：RNN/LSTM/GRU（按顺序读）、Conv1d（看局部窗口）、Attention（任意两帧直接交互）。
Ways to handle (B, T, D): recurrent, convolutional, attention.
""")
D('A11.1', 'LSTM 的输入输出形状 / LSTM shapes',
  "`nn.LSTM(input_size=3, hidden_size=4, batch_first=True)`，输入 (2,5,3)。返回 `out, (h, c)`。**一定要 `batch_first=True`，否则它默认 (T, B, D)。**",
  "lstm = None  # TODO\nx = torch.randn(2, 5, 3)\nout, (h, c) = None, (None, None)  # TODO",
  "lstm = nn.LSTM(3, 4, batch_first=True)\nx = torch.randn(2, 5, 3)\nout, (h, c) = lstm(x)", "chk('A11.1', out, h, c)")
D('A11.2', '双向 + 两层 / Bidirectional, 2 layers',
  "`num_layers=2, bidirectional=True`，hidden 仍为 4。看 `out` 和 `h` 的形状怎么变。",
  "lstm2 = None  # TODO\nout, (h, c) = None, (None, None)  # TODO",
  "lstm2 = nn.LSTM(3, 4, num_layers=2, bidirectional=True, batch_first=True)\nout, (h, c) = lstm2(x)", "chk('A11.2', out, h)")
D('A11.3', 'LSTM vs GRU 参数量 / Param count',
  "输入 10、hidden 20。分别数 `nn.LSTM` 和 `nn.GRU` 的参数量，想想为什么比例是 4:3。",
  "n_lstm = None  # TODO\nn_gru = None   # TODO",
  "n_lstm = sum(p.numel() for p in nn.LSTM(10, 20).parameters())\nn_gru = sum(p.numel() for p in nn.GRU(10, 20).parameters())", "chk('A11.3', n_lstm, n_gru)")
D('A11.4', '取每条序列最后一个有效输出 / Last valid output',
  "`out` (3,6,4)，有效长度 `lengths = [6,2,4]`。`last[i] = out[i, lengths[i]-1]`，不许用 for 循环（提示：`out[torch.arange(B), lengths-1]`）。",
  "out = torch.randn(3, 6, 4)\nlengths = torch.tensor([6, 2, 4])\nlast = None  # TODO",
  "out = torch.randn(3, 6, 4)\nlengths = torch.tensor([6, 2, 4])\nlast = out[torch.arange(3), lengths - 1]", "chk('A11.4', out, lengths, last)")
D('A11.5', 'pack_padded_sequence',
  "直接把补齐后的序列喂给 LSTM，`h` 会把补齐也读进去。用 `pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)` 包一下再喂，`h_last = h[-1]` 就是每条序列真正的最后状态。",
  "torch.manual_seed(0)\nlstm = nn.LSTM(3, 4, batch_first=True)\nlengths = torch.tensor([6, 2, 4])\nx = torch.randn(3, 6, 3) * (torch.arange(6)[None, :, None] < lengths[:, None, None])\nh_last = None  # TODO",
  "torch.manual_seed(0)\nlstm = nn.LSTM(3, 4, batch_first=True)\nlengths = torch.tensor([6, 2, 4])\nx = torch.randn(3, 6, 3) * (torch.arange(6)[None, :, None] < lengths[:, None, None])\npacked = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)\n_, (h, _) = lstm(packed)\nh_last = h[-1]",
  "chk('A11.5', lstm, x, lengths, h_last)")
D('A11.6', 'Conv1d 沿时间卷积 / Conv over time',
  "`x` (B=2, T=10, D=5)。`Conv1d` 要求 (B, C, T)，所以先 `transpose(1,2)`。`conv = nn.Conv1d(5, 8, kernel_size=3, padding=1)`，输出 `y` 应为 (2,8,10)。\n**想一想：卷积窗口会不会跨进补齐区？**",
  "x = torch.randn(2, 10, 5)\nconv = None  # TODO\ny = None     # TODO",
  "x = torch.randn(2, 10, 5)\nconv = nn.Conv1d(5, 8, kernel_size=3, padding=1)\ny = conv(x.transpose(1, 2))", "chk('A11.6', y, conv)")
D('A11.7', '手写 scaled dot-product attention',
  "$\\text{Attn}(Q,K,V)=\\text{softmax}(QK^\\top/\\sqrt d)\\,V$。`mask` (B, Tk) 为 True 的是有效位置；无效的 key 分数填 `-inf`。`q` (2,4,8)，`k, v` (2,6,8)。\n**这就是 MulT 里跨模态注意力的计算：Q 来自一个模态，K/V 来自另一个。**",
  "torch.manual_seed(0)\nq, k, v = torch.randn(2, 4, 8), torch.randn(2, 6, 8), torch.randn(2, 6, 8)\nmask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]).bool()\nout = None  # TODO",
  "torch.manual_seed(0)\nq, k, v = torch.randn(2, 4, 8), torch.randn(2, 6, 8), torch.randn(2, 6, 8)\nmask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]).bool()\nscores = q @ k.transpose(1, 2) / math.sqrt(q.shape[-1])\nscores = scores.masked_fill(~mask[:, None, :], float('-inf'))\nout = scores.softmax(-1) @ v",
  "chk('A11.7', q, k, v, mask, out)")
D('A11.8', 'nn.MultiheadAttention（跨模态）/ cross-modal',
  "`mha = nn.MultiheadAttention(16, 4, batch_first=True)`。查询来自文本 `q` (2,3,16)，键和值来自声音 `kv` (2,7,16)。\n**注意：`key_padding_mask` 是 True = 补齐，和 A11.7 正好相反！** 返回 `out, w`。",
  "torch.manual_seed(0)\nmha = None  # TODO\nq, kv = torch.randn(2, 3, 16), torch.randn(2, 7, 16)\nkpm = torch.tensor([[0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0, 0]]).bool()\nout, w = None, None  # TODO",
  "torch.manual_seed(0)\nmha = nn.MultiheadAttention(16, 4, batch_first=True)\nq, kv = torch.randn(2, 3, 16), torch.randn(2, 7, 16)\nkpm = torch.tensor([[0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0, 0]]).bool()\nout, w = mha(q, kv, kv, key_padding_mask=kpm)",
  "chk('A11.8', out, w, kpm)")
D('A11.9', '注意力池化 / Attention pooling',
  "比平均池化更聪明：学一个打分 `Linear(D,1)`，给每帧打分 → 补齐位置填 `-inf` → softmax → 加权求和。`AttnPool(d)`，`forward(x (B,T,D), m (B,T)) → (B,D)`。",
  "class AttnPool(nn.Module):\n    def __init__(self, d):\n        super().__init__()\n        # TODO\n    def forward(self, x, m):\n        pass  # TODO",
  "class AttnPool(nn.Module):\n    def __init__(self, d):\n        super().__init__()\n        self.score = nn.Linear(d, 1)\n    def forward(self, x, m):\n        s = self.score(x).squeeze(-1).masked_fill(m == 0, float('-inf'))\n        return (s.softmax(-1)[..., None] * x).sum(1)",
  "chk('A11.9', AttnPool)")

# ============================ A12 ============================
sec("""
## A12 实用技巧 / Practical Skills
""")
D('A12.1', 'device',
  "选 device（cuda > mps > cpu），把 `model` 和 `x` 都搬过去。**模型和数据不在同一个 device 会报错。**",
  "device = None  # TODO\nmodel = nn.Linear(3, 1)\nx = torch.randn(2, 3)\n# TODO：搬过去 / move both",
  "device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')\nmodel = nn.Linear(3, 1).to(device)\nx = torch.randn(2, 3).to(device)",
  "chk('A12.1', model, x)")
D('A12.2', '保存与载入 / Save & load',
  "`torch.save(model.state_dict(), 'tmp.pt')`，新建一个同结构的 `model2` 并载入。对同一个输入比较 `y1` 和 `y2`。",
  "model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 1))\nx = torch.randn(5, 3)\n# TODO\ny1, y2 = None, None",
  "model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 1))\nx = torch.randn(5, 3)\ntorch.save(model.state_dict(), 'tmp.pt')\nmodel2 = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 1))\nmodel2.load_state_dict(torch.load('tmp.pt'))\ny1, y2 = model(x), model2(x)",
  "chk('A12.2', y1, y2)")
D('A12.3', '随机种子 / Seeds',
  "写 `set_seed(s)`：同时设 `random`、`numpy`、`torch` 的种子。设种子后建模型并前向一次得到 `r1`；再设同样的种子重复一次得到 `r2`。",
  "def set_seed(s):\n    pass  # TODO\n\nr1, r2 = None, None  # TODO",
  "def set_seed(s):\n    random.seed(s); np.random.seed(s); torch.manual_seed(s)\n\ndef once():\n    set_seed(42)\n    return nn.Linear(3, 1)(torch.randn(2, 3))\n\nr1, r2 = once(), once()",
  "chk('A12.3', r1, r2)")
D('A12.4', 'state_dict 的坑：要 deepcopy / Pitfall',
  "`bad = model.state_dict()` 只是引用；`good = copy.deepcopy(model.state_dict())` 才是快照。各存一份，然后训练一步，看谁变了。**早停存最佳参数时必须 deepcopy。**",
  "model = nn.Linear(2, 1)\nbad = None   # TODO\ngood = None  # TODO\nopt = torch.optim.SGD(model.parameters(), lr=1.0)\nF.mse_loss(model(torch.randn(4, 2)), torch.randn(4, 1)).backward()\nopt.step()",
  "model = nn.Linear(2, 1)\nbad = model.state_dict()\ngood = copy.deepcopy(model.state_dict())\nopt = torch.optim.SGD(model.parameters(), lr=1.0)\nF.mse_loss(model(torch.randn(4, 2)), torch.randn(4, 1)).backward()\nopt.step()",
  "chk('A12.4', model, bad, good)")
D('A12.5', '数可训练参数 / Count trainable params',
  "写 `count_trainable(model)`：只数 `requires_grad=True` 的参数。",
  "def count_trainable(model):\n    pass  # TODO",
  "def count_trainable(model):\n    return sum(p.numel() for p in model.parameters() if p.requires_grad)", "chk('A12.5', count_trainable)")

code("progress()")

# ============================ PART B ============================
md("""
---
# Part B — 应用到 CH-SIMS / Apply to CH-SIMS

从这里开始**没有代码骨架**。每题只给：
From here on there is **no skeleton**. Each task gives only:
- **需求 / Requirement**：要做出什么。
- **验收 / Acceptance**：`chk(...)` 检查什么。
- **工具箱 / Toolbox**：可能有用的 Part A 题号。**不是每个都要用，也可能用到没列出的。** 自己判断。/ Candidates only; choose yourself.

数据来自 `chsims_prep.load_and_clean('.')`（练习 1 的清洗结果）。`S[split]` 是字典：
Data comes from `load_and_clean('.')`. `S[split]` is a dict:

| 键 key | 形状 shape | 说明 |
|---|---|---|
| `text`, `text_mask` | (N,39,768), (N,39) | BERT 特征和 mask / BERT features & mask |
| `audio`, `a_mask` | (N,400,33), (N,400) | 声学特征（已标准化）/ acoustic (scaled) |
| `vision`, `v_mask` | (N,55,709), (N,55) | 视觉特征（已标准化）/ visual (scaled) |
| `y`, `y_T`, `y_A`, `y_V` | (N,) | 多模态标签和三个单模态标签 / labels |

评价用 `evaluate(pred, y)`，返回 MAE、Corr、Acc-2、Acc-3、F1。/ Evaluate with `evaluate(pred, y)`.
""")
code("""
from chsims_prep import load_and_clean, evaluate
import pandas as pd
device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
S = load_and_clean('.')   # 约 30 秒 / ~30 s
{s: len(S[s]['y']) for s in S}
""")

def B(i, title, req, acc, tools, sol, check):
    md(f"## {i} {title}\n\n**需求 / Requirement**：{req.strip()}\n\n**验收 / Acceptance**：{acc.strip()}\n\n**工具箱 / Toolbox**：{tools.strip()}")
    code((sol.strip() if SOL else "# 你的代码 / your code\n") + '\n\n' + check.strip())


B('B1', '数据管道 / Data pipeline',
  "把 `S` 变成三个 DataLoader：`train_loader`、`valid_loader`、`test_loader`。每个 batch 是字典，至少包含 `text, text_mask, audio, a_mask, vision, v_mask, y`（后面的多任务还要用 `y_T, y_A, y_V`）。训练集要打乱，验证/测试不打乱。",
  "大小 1368 / 456 / 457；train 打乱；valid 不打乱；batch 是含指定键的字典。",
  "A1.6, A9.2, A9.3, A9.5, A9.1",
  """
class SimsDataset(Dataset):
    KEYS = ['text', 'text_mask', 'audio', 'a_mask', 'vision', 'v_mask', 'y', 'y_T', 'y_A', 'y_V']
    def __init__(self, d):
        self.d = {k: torch.from_numpy(d[k]) for k in self.KEYS}
    def __len__(self):
        return len(self.d['y'])
    def __getitem__(self, i):
        return {k: v[i] for k, v in self.d.items()}

train_loader = DataLoader(SimsDataset(S['train']), batch_size=32, shuffle=True)
valid_loader = DataLoader(SimsDataset(S['valid']), batch_size=64)
test_loader = DataLoader(SimsDataset(S['test']), batch_size=64)
batch = next(iter(valid_loader))
""", "chk('B1', train_loader, valid_loader, test_loader)")

B('B2', '第一个模型 + 预测函数 / Baseline + predict',
  "1）写 `predict(model, loader)` → `(preds, ys)` 两个 numpy 数组。2）设计一个**最简单**的多模态基线（结构你定），先手动训练几个 epoch，在验证集上评价得到 `res_valid`。",
  "验证集 Acc-2 ≥ 0.75。",
  "A3.8 / A7.4（mask 平均的思路）, A6.6, A6.7, A2.4, A8.2, A6.3, A5.4, A12.1",
  """
def masked_mean(x, m):
    return (x * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)

def to_dev(b):
    return {k: v.to(device) for k, v in b.items()}

def predict(model, loader):
    model.eval(); ps, ys = [], []
    with torch.no_grad():
        for b in loader:
            b = to_dev(b)
            out = model(b)
            out = out[0] if isinstance(out, tuple) else out
            ps.append(out.cpu()); ys.append(b['y'].cpu())
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()

class PooledMLP(nn.Module):
    def __init__(self, h=128, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1510, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1))
    def forward(self, b):
        z = torch.cat([masked_mean(b['text'], b['text_mask']), masked_mean(b['audio'], b['a_mask']),
                       masked_mean(b['vision'], b['v_mask'])], -1)
        return self.net(z).squeeze(-1)

torch.manual_seed(0)
model = PooledMLP().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
for ep in range(10):
    model.train()
    for b in train_loader:
        b = to_dev(b); opt.zero_grad(); F.l1_loss(model(b), b['y']).backward(); opt.step()
res_valid = evaluate(*predict(model, valid_loader))
print({k: round(float(v), 3) for k, v in res_valid.items()})
""", "chk('B2', res_valid)")

B('B3', '通用训练器 + 早停 / Trainer with early stopping',
  "把 A10.3 的 `fit` 改成回归版：`fit(model, loss_fn=..., epochs=..., patience=...)`，在**验证集 MAE** 上早停，载回最佳参数，返回 `(model, best_epoch)`。用它重新训练 B2 的模型，**只在最后**对测试集评价一次 → `res_test`。\n\n额外要求：`loss_fn(out, batch)` 由调用者传入（B6 要用不同的 loss）。",
  "测试 Acc-2 ≥ 0.75；`best_epoch` 为 int。",
  "A10.3, A12.4, A7.1, A8.2, A8.4（可选）, A8.5（可选）, A12.3",
  """
def l1_main(out, b):
    return F.l1_loss(out, b['y'])

def fit(model, loss_fn=l1_main, epochs=60, patience=8, lr=1e-3, verbose=False):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, best_epoch, wait = 1e9, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        for b in train_loader:
            b = to_dev(b); opt.zero_grad(); loss_fn(model(b), b).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        p, y = predict(model, valid_loader)
        mae = np.abs(np.clip(p, -1, 1) - y).mean()
        if mae < best:
            best, best_state, best_epoch, wait = mae, copy.deepcopy(model.state_dict()), ep, 0
        else:
            wait += 1
            if wait >= patience:
                break
        if verbose and ep % 5 == 0:
            print(ep, round(float(mae), 4))
    model.load_state_dict(best_state)
    return model, best_epoch

torch.manual_seed(0)
model, best_epoch = fit(PooledMLP(), verbose=True)
res_test = evaluate(*predict(model, test_loader))
print(best_epoch, {k: round(float(v), 3) for k, v in res_test.items()})
""", "chk('B3', res_test, best_epoch)")

B('B4', '能读时间的模型 / A model that reads time',
  "平均池化把帧的顺序丢了。设计一个模型，至少对声音或画面用**序列模块**（LSTM / GRU / Conv1d / attention 任选），并且**不能被补齐区影响**。用 B3 的 `fit` 训练，测试结果存为 `res_seq`。",
  "`chk('B4', model, batch)` 会把补齐位置改成 50 再跑一遍，输出必须不变；输出形状 (B,)。",
  "A11.1, A11.2, A11.4, A11.5, A11.6, A11.7, A11.8, A11.9, A3.4, A6.4\n\n**提示**：单向 LSTM + mask 平均是安全的；双向 LSTM、Conv1d 不处理的话会漏，想清楚为什么。",
  """
class SeqModel(nn.Module):
    def __init__(self, h=128, p=0.3):
        super().__init__()
        self.a_lstm = nn.LSTM(33, 32, batch_first=True)
        self.v_proj = nn.Linear(709, 64)
        self.v_lstm = nn.LSTM(64, 64, batch_first=True)
        self.a_pool, self.v_pool = AttnPool(32), AttnPool(64)
        self.head = nn.Sequential(nn.Linear(768 + 32 + 64, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1))
    def forward(self, b):
        t = masked_mean(b['text'], b['text_mask'])
        a = self.a_pool(self.a_lstm(b['audio'])[0], b['a_mask'])
        v = self.v_pool(self.v_lstm(self.v_proj(b['vision']))[0], b['v_mask'])
        return self.head(torch.cat([t, a, v], -1)).squeeze(-1)

torch.manual_seed(0)
seq_model, ep = fit(SeqModel())
res_seq = evaluate(*predict(seq_model, test_loader))
print(ep, {k: round(float(v), 3) for k, v in res_seq.items()})
model = seq_model
batch = {k: v.to(device) for k, v in next(iter(valid_loader)).items()}
""", "chk('B4', model, batch)")

B('B5', '融合方式对比 / Fusion comparison',
  "实现**至少 3 种**融合方式，用同一个 `fit`、同一个种子训练，测试结果放进字典 `table = {名字: res}`，最后用 `pd.DataFrame(table).T` 打表。候选：\n- 早融合：拼接后 MLP（B3 已有）/ early concat\n- 晚融合：三个单模态各自预测再平均 / late fusion\n- TFN：三个向量各补一个 1，再做外积 / outer product\n- 跨模态注意力：文本作 Q，声音或画面作 K/V / cross-modal attention\n- 门控：学一个权重决定每个模态用多少 / gating\n\n写两三句结论：哪个最好？差距大不大？（一个种子能下结论吗？）",
  "`table` 至少 3 项。",
  "A2.4, A4.7, A6.7, A11.7, A11.8, A11.9, A3.4, A4.6",
  """
def pooled(b):
    return (masked_mean(b['text'], b['text_mask']), masked_mean(b['audio'], b['a_mask']),
            masked_mean(b['vision'], b['v_mask']))

class LateFusion(nn.Module):
    def __init__(self, h=64, p=0.3):
        super().__init__()
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1)) for d in (768, 33, 709)])
    def forward(self, b):
        return torch.stack([hd(z).squeeze(-1) for hd, z in zip(self.heads, pooled(b))]).mean(0)

class TFN(nn.Module):
    def __init__(self, d=16, h=128, p=0.3):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(k, d), nn.ReLU()) for k in (768, 33, 709)])
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear((d + 1) ** 3, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1))
    def forward(self, b):
        t, a, v = [torch.cat([pr(z), torch.ones(len(z), 1, device=z.device)], -1) for pr, z in zip(self.proj, pooled(b))]
        z = torch.einsum('bi,bj,bk->bijk', t, a, v).flatten(1)
        return self.head(z).squeeze(-1)

class CrossAttn(nn.Module):
    def __init__(self, d=64, h=128, p=0.3):
        super().__init__()
        self.pt, self.pa, self.pv = nn.Linear(768, d), nn.Linear(33, d), nn.Linear(709, d)
        self.t2a = nn.MultiheadAttention(d, 4, batch_first=True)
        self.t2v = nn.MultiheadAttention(d, 4, batch_first=True)
        self.head = nn.Sequential(nn.Linear(3 * d, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1))
    def forward(self, b):
        t, a, v = self.pt(b['text']), self.pa(b['audio']), self.pv(b['vision'])
        ta = self.t2a(t, a, a, key_padding_mask=b['a_mask'] == 0)[0]
        tv = self.t2v(t, v, v, key_padding_mask=b['v_mask'] == 0)[0]
        m = b['text_mask']
        return self.head(torch.cat([masked_mean(t, m), masked_mean(ta, m), masked_mean(tv, m)], -1)).squeeze(-1)

table = {}
for name, M in [('Early concat', PooledMLP), ('Late fusion', LateFusion), ('TFN', TFN), ('Cross-attn', CrossAttn), ('LSTM+AttnPool', SeqModel)]:
    torch.manual_seed(0)
    m, _ = fit(M())
    table[name] = evaluate(*predict(m, test_loader))
pd.DataFrame(table).T.round(3)
""", "chk('B5', table)")
md("**你的结论 / Your conclusion**：（在这里写 / write here）")

B('B6', '多任务：利用单模态标签 / Multi-task',
  "CH-SIMS 的特色是每个样本还有 `y_T, y_A, y_V`。改造一个模型（任选），让它同时输出多模态预测和三个单模态预测；loss = 主任务 + λ × 三个辅助任务。用 B3 的 `fit`（传入你自己的 `loss_fn`）训练，测试结果 `res_mt`；同结构不加辅助任务的结果是 `res_st`。比较两者。\n\n注意：`predict` 只评价主输出。",
  "`res_mt`、`res_st` 都是 evaluate 结果。",
  "A6.7, A6.8, A7.1, A7.4, B3 的 fit 设计",
  """
class MultiTask(nn.Module):
    def __init__(self, d=64, p=0.3):
        super().__init__()
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(k, d), nn.ReLU(), nn.Dropout(p)) for k in (768, 33, 709)])
        self.uni = nn.ModuleList([nn.Linear(d, 1) for _ in range(3)])
        self.fuse = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Dropout(p), nn.Linear(d, 1))
    def forward(self, b):
        hs = [e(z) for e, z in zip(self.enc, pooled(b))]
        main = self.fuse(torch.cat(hs, -1)).squeeze(-1)
        if self.training:
            return main, [u(h).squeeze(-1) for u, h in zip(self.uni, hs)]
        return main

def mt_loss(lam):
    def f(out, b):
        main, (t, a, v) = out
        return F.l1_loss(main, b['y']) + lam * (F.l1_loss(t, b['y_T']) + F.l1_loss(a, b['y_A']) + F.l1_loss(v, b['y_V']))
    return f

torch.manual_seed(0); m_mt, _ = fit(MultiTask(), loss_fn=mt_loss(0.5))
torch.manual_seed(0); m_st, _ = fit(MultiTask(), loss_fn=mt_loss(0.0))
res_mt = evaluate(*predict(m_mt, test_loader))
res_st = evaluate(*predict(m_st, test_loader))
pd.DataFrame({'multi-task λ=0.5': res_mt, 'single-task λ=0': res_st}).T.round(3)
""", "chk('B6', res_mt, res_st)")

B('B7', '多种子 + 最终报告 / Seeds & final report',
  "挑你认为最好的 2 个以上模型，每个用 3 个以上种子训练，`results = {名字: [res, res, res]}`，打印“均值 ± 标准差”表。然后在下面写一段给导师看的结论（3–5 句）：哪个最好、差距是否超过种子波动、可能的原因。",
  "`results` 至少 2 个模型、每个至少 3 个种子。",
  "A12.3, B3, B5",
  """
results = {}
for name, M in [('Early concat', PooledMLP), ('LSTM+AttnPool', SeqModel)]:
    results[name] = []
    for s in [0, 1, 2]:
        set_seed(s)
        m, _ = fit(M())
        results[name].append(evaluate(*predict(m, test_loader)))
rows = {}
for name, rs in results.items():
    df = pd.DataFrame(rs)
    rows[name] = (df.mean().round(3).astype(str) + ' ± ' + df.std().round(3).astype(str))
pd.DataFrame(rows).T
""", "chk('B7', results)")
md("**给导师的结论 / Conclusion for your advisor**：（在这里写 / write here）")
code("progress()")

md("""
---
## 做完以后 / After You Finish

- Part A 每一题你都应该能**不看答案重写**。抽 10 题空白重做，检验自己。/ Rewrite 10 random drills from scratch.
- Part B 的代码就是你自己的小型 MSA 框架，下一步可以对照 MMSA 的官方实现，看看差在哪。/ Your Part B code is a mini MSA framework; compare it with MMSA.
""")

nb = nbf.v4.new_notebook()
nb['cells'] = C
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
out = 'PyTorch_全套_答案.ipynb' if SOL else 'PyTorch_全套练习.ipynb'
nbf.write(nb, out)
print('wrote', out, len(C), 'cells')
