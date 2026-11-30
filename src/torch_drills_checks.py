"""PyTorch 练习自动检查 / auto-checks.  用法 / usage: chk('A1.1', a)"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REG, PASSED = {}, set()


def reg(i):
    def d(f):
        REG[i] = f
        return f
    return d


def need(cond, msg):
    if not cond:
        raise AssertionError(msg)


def close(a, b, tol=1e-5):
    return torch.allclose(torch.as_tensor(a).float(), torch.as_tensor(b).float(), atol=tol, rtol=1e-4)


def is_t(x):
    return isinstance(x, torch.Tensor)


def chk(i, *args):
    try:
        if any(a is None for a in args):
            raise AssertionError('还有变量是 None，先写完 TODO / some variable is still None')
        REG[i](*args)
        PASSED.add(i)
        print(f'✅ {i}')
    except AssertionError as e:
        print(f'❌ {i}  {e}')
    except Exception as e:
        print(f'❌ {i}  运行出错 / error: {type(e).__name__}: {e}')


def progress():
    a = sorted(k for k in REG if k.startswith('A'))
    b = sorted(k for k in REG if k.startswith('B'))
    pa, pb = [k for k in a if k in PASSED], [k for k in b if k in PASSED]
    print(f'Part A: {len(pa)}/{len(a)}   Part B: {len(pb)}/{len(b)}')
    miss = [k for k in a + b if k not in PASSED]
    if miss:
        print('还没过 / not yet:', ', '.join(miss))


# ---------------- A1 创建 ----------------
@reg('A1.1')
def _(a):
    need(is_t(a), '要是 torch.Tensor')
    need(a.dtype == torch.float32, f'dtype 应为 float32，现在是 {a.dtype}。提示：写 1. 或加 dtype=torch.float32')
    need(a.tolist() == [1, 2, 3], '值应为 [1,2,3]')


@reg('A1.2')
def _(z, o):
    need(z.shape == (2, 3) and (z == 0).all(), 'z 应为 2×3 全 0')
    need(o.shape == z.shape and (o == 1).all(), 'o 应和 z 同形状、全 1（ones_like）')


@reg('A1.3')
def _(r, l):
    need(r.tolist() == [0, 2, 4, 6, 8], 'r 应为 [0,2,4,6,8]：arange(0,10,2)')
    need(l.shape == (5,) and close(l, torch.tensor([0, .25, .5, .75, 1])), 'l 应为 linspace(0,1,5)')


@reg('A1.4')
def _(e, f):
    need(torch.equal(e.float(), torch.eye(3)), 'e 应为 3×3 单位阵')
    need(f.shape == (2, 2) and (f == 7).all() and f.is_floating_point(), 'f 应为 2×2、全 7.0')


@reg('A1.5')
def _(u, n):
    need(u.shape == (3, 4) and (u >= 0).all() and (u < 1).all(), 'u 应为 rand(3,4)，在 [0,1)')
    need(n.shape == (1000,), 'n 应为 randn(1000)')
    need(abs(n.mean()) < .15 and .85 < n.std() < 1.15, 'n 应近似标准正态（均值 0、标准差 1）')


@reg('A1.6')
def _(t):
    need(t[0, 0].item() == 100, 't[0,0] 应跟着 arr 变成 100：from_numpy 共享内存（torch.tensor 会复制）')


@reg('A1.7')
def _(i, f, b):
    need(i.dtype == torch.int64, 'i 应为 int64（整数默认）')
    need(f.dtype == torch.float32 and f.tolist() == [1., 2., 3.], 'f = i.float()')
    need(b.dtype == torch.bool and b.tolist() == [False, True, True], 'b = i > 1')


@reg('A1.8')
def _(s, lst):
    need(isinstance(s, float) and s == 3.5, 's 应是 Python float 3.5：.item()')
    need(lst == [[1, 2], [3, 4]], 'lst 应是嵌套 list：.tolist()')


# ---------------- A2 形状 ----------------
@reg('A2.1')
def _(a, b):
    need(a.shape == (2, 3, 4) and a[1, 2, 3] == 23, 'a 应为 view(2,3,4)')
    need(b.shape == (4, 6), 'b 应为 reshape(4,-1)，-1 自动算出 6')


@reg('A2.2')
def _(col, row, back):
    need(col.shape == (5, 1), 'col 应为 (5,1)：unsqueeze(1)')
    need(row.shape == (1, 5), 'row 应为 (1,5)：unsqueeze(0)')
    need(back.shape == (5,), 'back 应为 (5,)：squeeze(1)')


@reg('A2.3')
def _(x, y, p):
    need(y.shape == (2, 4, 3) and torch.equal(y, x.transpose(1, 2)), 'y = x.transpose(1,2)')
    need(p.shape == (4, 2, 3) and torch.equal(p, x.permute(2, 0, 1)), 'p = x.permute(2,0,1)')


@reg('A2.4')
def _(c0, c1, s):
    need(c0.shape == (4, 3), 'c0：cat dim=0 → (4,3)')
    need(c1.shape == (2, 6), 'c1：cat dim=1 → (2,6)')
    need(s.shape == (2, 2, 3), 's：stack → 新增一维 (2,2,3)')


@reg('A2.5')
def _(f):
    need(f.shape == (2, 12), 'f 应为 flatten(1) → (2,12)：保留 batch 维')


@reg('A2.6')
def _(e, r):
    need(e.shape == (4, 3) and (e == torch.tensor([1, 2, 3])).all(), 'e = v.expand(4,3)')
    need(r.tolist() == [1, 2, 3, 1, 2, 3], 'r = v.repeat(2)')


@reg('A2.7')
def _(parts, ch):
    need([len(p) for p in parts] == [3, 3, 3, 1], 'parts = x.split(3)')
    need(len(ch) == 2 and ch[0].tolist() == [0, 1, 2, 3, 4], 'ch = x.chunk(2)')


@reg('A2.8')
def _(flag, fix):
    need(flag is False, 'flag 应为 False：转置后内存不连续')
    need(fix.shape == (12,), 'fix = t.contiguous().view(-1)（或 t.reshape(-1)）')


# ---------------- A3 索引 / mask ----------------
@reg('A3.1')
def _(row2, col_last, sub):
    need(row2.tolist() == [10, 11, 12, 13, 14], 'row2 = x[2]')
    need(col_last.tolist() == [4, 9, 14, 19], 'col_last = x[:, -1]')
    need(sub.tolist() == [[5, 7, 9], [10, 12, 14]], 'sub = x[1:3, ::2]')


@reg('A3.2')
def _(pos, v2):
    need(pos.tolist() == [1., 2.], 'pos = v[v > 0]')
    need(v2.tolist() == [0., 0., 0., 1., 2.], 'v2 = v.clone(); v2[v2 < 0] = 0')


@reg('A3.3')
def _(w, sgn):
    need(w.tolist() == [0., 0., 0., 1., 2.], 'w = torch.where(v > 0, v, 0.)')
    need(sgn.tolist() == [-1, -1, 0, 1, 1], 'sgn：两层 where')


@reg('A3.4')
def _(pad, attn):
    need(attn.shape == pad.shape, '形状应和 scores 一样')
    need((attn[pad] == 0).all(), '补齐位置的权重应为 0：先 masked_fill(pad, -inf) 再 softmax')
    need(close(attn.sum(-1), torch.ones(attn.shape[0])), '每行加起来应为 1')


@reg('A3.5')
def _(logits, pred, vals, idx):
    need(torch.equal(pred, logits.argmax(1)), 'pred = logits.argmax(dim=1)')
    v, i = logits.topk(2, dim=1)
    need(torch.equal(vals, v) and torch.equal(idx, i), 'vals, idx = logits.topk(2, dim=1)')


@reg('A3.6')
def _(picked):
    need(picked.tolist() == [0, 30, 70], 'picked = x[[0, 3, 7]]')


@reg('A3.7')
def _(x, g):
    need(g.shape == (3, 1) and g.flatten().tolist() == [x[0, 1].item(), x[1, 0].item(), x[2, 3].item()], 'g = x.gather(1, idx)')


@reg('A3.8')
def _(mask):
    exp = [[1, 1, 1, 0, 0], [1, 0, 0, 0, 0], [1, 1, 1, 1, 0]]
    need(mask.int().tolist() == exp, 'mask = torch.arange(T)[None, :] < lengths[:, None]')


# ---------------- A4 运算 / 广播 ----------------
@reg('A4.1')
def _(s, p, d):
    need(s.tolist() == [5., 7., 9.] and p.tolist() == [4., 10., 18.], 's = a+b, p = a*b')
    need(float(d) == 32., 'd = a @ b（点积）= 32')


@reg('A4.2')
def _(A, B, X, C, Y):
    need(C.shape == (2, 4) and close(C, A @ B), 'C = A @ B')
    need(Y.shape == (5, 2, 4) and close(Y, X @ B), 'Y = X @ B：@ 会对前面的 batch 维自动广播')


@reg('A4.3')
def _(xc):
    need(xc.shape == (4, 3) and close(xc.mean(0), torch.zeros(3), 1e-5), 'xc = x - x.mean(0, keepdim=True)')


@reg('A4.4')
def _(x, s1, m, mx):
    need(s1.shape == (2, 4) and close(s1, x.sum(1)), 's1 = x.sum(dim=1)')
    need(m.shape == (2, 3, 1) and close(m, x.mean(-1, keepdim=True)), 'm = x.mean(dim=-1, keepdim=True)')
    need(mx.shape == (2, 3) and close(mx, x.max(2).values), 'mx = x.max(dim=2).values')


@reg('A4.5')
def _(Z):
    need(Z.shape == (100, 5), '形状不变')
    need(close(Z.mean(0), torch.zeros(5), 1e-4) and close(Z.std(0, unbiased=False), torch.ones(5), 1e-3), '每列均值 0、标准差 1')


@reg('A4.6')
def _(p, lp):
    need(close(p.sum(-1), torch.ones(p.shape[0])), 'p = softmax(dim=-1)，每行和为 1')
    need(close(lp, p.log(), 1e-4), 'lp = log_softmax(dim=-1)')


@reg('A4.7')
def _(a, b, o):
    need(o.shape == (a.shape[0], 3, 4) and close(o, a[:, :, None] * b[:, None, :]), "o = torch.einsum('bi,bj->bij', a, b)")


@reg('A4.8')
def _(u, v, cos, n):
    need(close(cos, F.cosine_similarity(u, v, dim=-1)), 'cos = F.cosine_similarity(u, v, dim=-1)')
    need(close(n, u.norm(dim=-1)), 'n = u.norm(dim=-1)')


# ---------------- A5 autograd ----------------
@reg('A5.1')
def _(g):
    need(float(g) == 8., 'dy/dx = 2x+2 = 8')


@reg('A5.2')
def _(w):
    need(w.grad is not None and close(w.grad, 2 * w.detach()), 'w.grad 应为 2w')


@reg('A5.3')
def _(w, g_twice):
    need(close(g_twice, 4 * w.detach()), 'g_twice 应为 4w：梯度会累加')
    need(w.grad is not None and (w.grad == 0).all(), '最后应 w.grad.zero_()')


@reg('A5.4')
def _(w, z, d):
    need(not z.requires_grad, 'z 在 no_grad 里算，不应带梯度')
    need(not d.requires_grad and torch.equal(d, w.detach()), 'd = w.detach()')


@reg('A5.5')
def _(x):
    need(abs(float(x) - 5) < 1e-3, f'x 应收敛到 5，现在 {float(x):.4f}')


@reg('A5.6')
def _(w, b):
    need(abs(float(w) - 3) < .15 and abs(float(b) - 2) < .15, f'应接近 w=3, b=2，现在 w={float(w):.3f}, b={float(b):.3f}')


# ---------------- A6 nn 层 ----------------
@reg('A6.1')
def _(out, n_params):
    need(out.shape == (10, 2), 'out 应为 (10,2)')
    need(n_params == 10, 'Linear(4,2) 有 4×2 + 2 = 10 个参数')


@reg('A6.2')
def _(r, s, t):
    x = torch.tensor([-1., 0., 1.])
    need(close(r, F.relu(x)) and close(s, torch.sigmoid(x)) and close(t, torch.tanh(x)), 'relu / sigmoid / tanh')


@reg('A6.3')
def _(out_train, out_eval):
    vals = set(out_train.unique().tolist())
    need(vals <= {0., 2.}, '训练模式下保留的值会 ×1/(1-p)=2')
    need(.4 < (out_train == 0).float().mean() < .6, '约一半被置 0')
    need((out_eval == 1).all(), 'eval 模式 Dropout 不做任何事')


@reg('A6.4')
def _(y):
    need(close(y.mean(-1), torch.zeros(y.shape[0]), 1e-4), '每行均值应为 0')
    need(close(y.std(-1, unbiased=False), torch.ones(y.shape[0]), 1e-2), '每行标准差应为 1')


@reg('A6.5')
def _(emb, out):
    need(out.shape == (3, 3), 'out 应为 (3,3)')
    need(torch.equal(out[0], emb.weight[1]) and torch.equal(out[1], out[2]), 'Embedding 就是按 id 查表')


@reg('A6.6')
def _(mlp, y):
    need(isinstance(mlp, nn.Sequential), 'mlp 应为 nn.Sequential')
    need(y.shape == (7, 1), 'y 应为 (7,1)')
    need(sum(p.numel() for p in mlp.parameters()) == 97, '4→16→1 应有 97 个参数')


@reg('A6.7')
def _(TwoTower):
    m = TwoTower(3, 5, 8)
    y = m(torch.randn(2, 3), torch.randn(2, 5))
    need(y.shape == (2, 16), 'TwoTower(3,5,8) 输出应为 (2,16)')
    need(sum(p.numel() for p in m.parameters()) == 3 * 8 + 8 + 5 * 8 + 8, '应是两个 Linear')


@reg('A6.8')
def _(ResStack):
    m = ResStack(8, 3)
    need(any(isinstance(c, nn.ModuleList) for c in m.children()), '层要放在 nn.ModuleList 里（普通 list 不会注册参数）')
    need(sum(p.numel() for p in m.parameters()) == 216, '3 个 Linear(8,8) 共 216 个参数')
    x = torch.randn(4, 8)
    need(m(x).shape == (4, 8), '输出形状应和输入一样')


@reg('A6.9')
def _(names, n_trainable):
    need('0.weight' in names and '2.bias' in names, "names = [n for n, _ in mlp.named_parameters()]")
    need(n_trainable == 17, '冻结第一层后只剩最后一层 16+1=17 个可训练参数')


# ---------------- A7 损失 ----------------
@reg('A7.1')
def _(pred, target, mse, l1):
    need(close(mse, F.mse_loss(pred, target)), 'mse = ((pred-target)**2).mean()')
    need(close(l1, F.l1_loss(pred, target)), 'l1 = (pred-target).abs().mean()')


@reg('A7.2')
def _(logits, labels, ce):
    need(close(ce, F.cross_entropy(logits, labels)), 'ce = nn.CrossEntropyLoss()(logits, labels)，不要先 softmax')


@reg('A7.3')
def _(z, yb, bce):
    need(close(bce, F.binary_cross_entropy_with_logits(z, yb)), 'bce = nn.BCEWithLogitsLoss()(z, yb)')


@reg('A7.4')
def _(pred, target, m, per, masked):
    need(per.shape == pred.shape, "per = F.l1_loss(pred, target, reduction='none')")
    need(close(masked, ((pred - target).abs() * m).sum() / m.sum()), 'masked = (per * m).sum() / m.sum()')


@reg('A7.5')
def _(pred, target, h):
    need(close(h, F.huber_loss(pred, target, delta=1.0)), 'h = nn.HuberLoss(delta=1.0)(pred, target)')


# ---------------- A8 优化器 ----------------
@reg('A8.1')
def _(w, b):
    REG['A5.6'](w, b)


@reg('A8.2')
def _(losses):
    need(len(losses) >= 50 and losses[-1] < .2 * losses[0], f'损失应明显下降：{losses[0]:.3f} → {losses[-1]:.3f}')


@reg('A8.3')
def _(norm0, norm1):
    need(norm1 < norm0, f'weight_decay 应让权重更小：{norm0:.3f} vs {norm1:.3f}')


@reg('A8.4')
def _(lrs):
    need(len(lrs) == 25, '记录 25 个 epoch 的 lr')
    need(abs(lrs[0] - .1) < 1e-9 and abs(lrs[10] - .05) < 1e-9 and abs(lrs[24] - .025) < 1e-9, 'StepLR(step_size=10, gamma=0.5)：0.1→0.05→0.025')


@reg('A8.5')
def _(model):
    tot = torch.norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]))
    need(tot <= 1.0 + 1e-4, f'裁剪后总梯度范数应 ≤ 1，现在 {tot:.3f}')


@reg('A8.6')
def _(opt):
    need(len(opt.param_groups) == 2, '应有两个参数组')
    need(sorted(g['lr'] for g in opt.param_groups) == [1e-3, 1e-2], '两组 lr 分别为 1e-3 和 1e-2')


# ---------------- A9 数据 ----------------
@reg('A9.1')
def _(n_batches, last_size, n_drop):
    need((n_batches, last_size, n_drop) == (3, 2, 2), '10 个样本、batch 4：4+4+2；drop_last 后只剩 2 个 batch')


@reg('A9.2')
def _(SquareDS):
    ds = SquareDS(5)
    need(len(ds) == 5, '__len__ 应返回 5')
    x, y = ds[3]
    need(is_t(x) and float(x) == 3 and float(y) == 9, 'ds[3] 应为 (tensor(3.), tensor(9.))')


@reg('A9.3')
def _(batch):
    need(isinstance(batch, dict) and batch['x'].shape == (4, 2) and batch['y'].shape == (4,), '默认 collate 会把字典里的张量逐键叠成 batch')


@reg('A9.4')
def _(padded, lengths):
    need(padded.shape == (3, 5, 4), 'pad_sequence(..., batch_first=True) → (3,5,4)')
    need(lengths.tolist() == [3, 5, 2], 'lengths = [3,5,2]')
    need((padded[2, 2:] == 0).all(), '补齐部分应为 0')


@reg('A9.5')
def _(collate):
    samples = [(torch.ones(n, 2) * n, torch.tensor(float(n))) for n in [2, 4, 1]]
    x, lengths, mask, y = collate(samples)
    need(x.shape == (3, 4, 2) and lengths.tolist() == [2, 4, 1], 'x (3,4,2)，lengths [2,4,1]')
    need(mask.int().tolist() == [[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]], 'mask 不对')
    need(y.tolist() == [2., 4., 1.], 'y 应叠成 (3,)')


@reg('A9.6')
def _(tr, va):
    need(len(tr) == 80 and len(va) == 20, '80 / 20')
    need(not set(tr.indices) & set(va.indices), '两部分不应重叠')


# ---------------- A10 完整训练 ----------------
@reg('A10.1')
def _(test_mse):
    need(test_mse < .01, f'测试 MSE 应 < 0.01，现在 {test_mse:.4f}')


@reg('A10.2')
def _(acc):
    need(acc > .95, f'准确率应 > 0.95，现在 {acc:.3f}')


@reg('A10.3')
def _(acc, best_epoch):
    need(acc > .9, f'测试准确率应 > 0.9，现在 {acc:.3f}')
    need(isinstance(best_epoch, int) and best_epoch >= 1, 'best_epoch 应为 int')


# ---------------- A11 序列 ----------------
@reg('A11.1')
def _(out, h, c):
    need(out.shape == (2, 5, 4), 'out：(B,T,H) = (2,5,4)')
    need(h.shape == (1, 2, 4) and c.shape == (1, 2, 4), 'h, c：(层数, B, H) = (1,2,4)')


@reg('A11.2')
def _(out, h):
    need(out.shape == (2, 5, 8), '双向：out 最后一维 = 2H = 8')
    need(h.shape == (4, 2, 4), 'h：(层数×方向, B, H) = (4,2,4)')


@reg('A11.3')
def _(n_lstm, n_gru):
    need(n_lstm == 4 * (10 * 20 + 20 * 20 + 2 * 20), 'LSTM 有 4 个门')
    need(n_gru == 3 * (10 * 20 + 20 * 20 + 2 * 20), 'GRU 有 3 个门')


@reg('A11.4')
def _(out, lengths, last):
    exp = torch.stack([out[i, l - 1] for i, l in enumerate(lengths.tolist())])
    need(last.shape == exp.shape and close(last, exp), 'last[i] = out[i, lengths[i]-1]')


@reg('A11.5')
def _(lstm, x, lengths, h_last):
    with torch.no_grad():
        exp = torch.stack([lstm(x[i:i + 1, :l])[1][0][-1, 0] for i, l in enumerate(lengths.tolist())])
    need(close(h_last, exp, 1e-5), 'h_last 应等于每条序列只跑有效部分的最后隐状态')


@reg('A11.6')
def _(y, conv):
    need(isinstance(conv, nn.Conv1d) and y.shape == (2, 8, 10), 'Conv1d 要 (B, C, T)：先 transpose(1,2)；padding=1 保持长度')


@reg('A11.7')
def _(q, k, v, mask, out):
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, :])
    need(close(out, ref, 1e-5), 'softmax(QKᵀ/√d，屏蔽补齐) V')


@reg('A11.8')
def _(out, w, kpm):
    need(out.shape == (2, 3, 16), 'out 应为 (B, Tq, E) = (2,3,16)')
    need(w.shape == (2, 3, 7), 'w 应为 (B, Tq, Tk) = (2,3,7)')
    need((w.masked_select(kpm[:, None, :].expand_as(w)) == 0).all(), 'key_padding_mask 中 True 表示补齐，这些位置权重应为 0')


@reg('A11.9')
def _(AttnPool):
    torch.manual_seed(0)
    p = AttnPool(6)
    x, m = torch.randn(2, 5, 6), torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]).float()
    y = p(x, m)
    need(y.shape == (2, 6), '输出应为 (B, D)')
    x2 = x.clone()
    x2[0, 3:] = 99
    need(close(p(x2, m), y, 1e-5), '改补齐位置的值，输出不应变')


# ---------------- A12 实用 ----------------
@reg('A12.1')
def _(model, x):
    need(next(model.parameters()).device == x.device, '模型和数据应在同一个 device')


@reg('A12.2')
def _(y1, y2):
    need(torch.equal(y1, y2), '载入后的模型输出应完全一样')


@reg('A12.3')
def _(r1, r2):
    need(torch.equal(r1, r2), '同一个种子应得到同样的结果')


@reg('A12.4')
def _(model, bad, good):
    cur = model.state_dict()
    need(torch.equal(bad['weight'], cur['weight']), 'bad 只是引用，会跟着模型变')
    need(not torch.equal(good['weight'], cur['weight']), 'good 应是 deepcopy 的快照，不随训练变化')


@reg('A12.5')
def _(count_trainable):
    m = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 1))
    m[0].weight.requires_grad_(False)
    need(count_trainable(m) == 4 + 5, '只数 requires_grad=True 的参数')


# ---------------- B CH-SIMS ----------------
@reg('B1')
def _(train_loader, valid_loader, test_loader):
    need([len(l.dataset) for l in (train_loader, valid_loader, test_loader)] == [1368, 456, 457], '三个集合大小应为 1368 / 456 / 457')
    need(isinstance(train_loader.sampler, torch.utils.data.RandomSampler), '训练集要打乱')
    need(isinstance(valid_loader.sampler, torch.utils.data.SequentialSampler), '验证集不要打乱')
    b = next(iter(valid_loader))
    need(isinstance(b, dict) and {'text', 'text_mask', 'audio', 'a_mask', 'vision', 'v_mask', 'y'} <= set(b), 'batch 应是包含这些键的字典：text, text_mask, audio, a_mask, vision, v_mask, y')


@reg('B2')
def _(res_valid):
    need(res_valid['Acc-2'] >= .75, f"验证集 Acc-2 应 ≥ 0.75，现在 {res_valid['Acc-2']:.3f}")


@reg('B3')
def _(res_test, best_epoch):
    need(res_test['Acc-2'] >= .75, f"测试 Acc-2 应 ≥ 0.75，现在 {res_test['Acc-2']:.3f}")
    need(isinstance(best_epoch, int) and best_epoch >= 1, 'best_epoch 应为 int')


def _perturb(b):
    b2 = {k: v.clone() for k, v in b.items()}
    for x, m in [('text', 'text_mask'), ('audio', 'a_mask'), ('vision', 'v_mask')]:
        b2[x][b2[m] == 0] = 50.
    return b2


@reg('B4')
def _(model, batch):
    model.eval()
    need(any(isinstance(m, (nn.LSTM, nn.GRU, nn.RNN, nn.MultiheadAttention, nn.Conv1d)) for m in model.modules()), '至少用一个能读时间序列的模块（LSTM / GRU / Conv1d / attention）')
    with torch.no_grad():
        y1, y2 = model(batch), model(_perturb(batch))
    need(y1.shape == batch['y'].shape, f'输出形状应为 {tuple(batch["y"].shape)}')
    need(close(y1, y2, 1e-4), '改了补齐位置的值，输出变了：模型被补齐泄漏影响（想想 Conv1d、双向 LSTM 或者没 mask 的 attention）')


@reg('B5')
def _(table):
    need(isinstance(table, dict) and len(table) >= 3, 'table 至少放 3 种融合方式的测试结果')
    need(all('Acc-2' in r for r in table.values()), '每个值应是 evaluate 的结果')


@reg('B6')
def _(res_mt, res_st):
    need('Acc-2' in res_mt and 'Acc-2' in res_st, '两个都应是 evaluate 的结果')


@reg('B7')
def _(results):
    need(isinstance(results, dict) and len(results) >= 2, 'results 应为 {模型名: [每个种子的结果]}，至少 2 个模型')
    need(all(len(v) >= 3 for v in results.values()), '每个模型至少 3 个种子')
