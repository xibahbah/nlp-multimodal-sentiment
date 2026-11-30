"""第 2 本（PyTorch）的自动检查 / Auto-checks for Part 2 (PyTorch). 不要改 / Do not edit."""
import copy

import numpy as np
import torch


def _ok(m):
    print("✅ " + m)


def _bad(m):
    print("❌ " + m)
    return False


def check_t1(t, t_mean):
    if not isinstance(t, torch.Tensor):
        return _bad("t 应是 torch.Tensor / t should be a torch.Tensor (torch.from_numpy)")
    if t.dtype != torch.float32 or tuple(t.shape) != (1368, 39, 768):
        return _bad(f"t 应为 float32、形状 (1368, 39, 768)，你得到 {t.dtype} {tuple(t.shape)} / should be float32 with shape (1368, 39, 768)")
    if not isinstance(t_mean, torch.Tensor) or tuple(t_mean.shape) != (1368, 768):
        return _bad("t_mean 应是沿第 1 维（时间）求平均，形状 (1368, 768) / t_mean should average over dim=1 (time) → (1368, 768)")
    _ok("张量基础 OK / Tensor basics OK")


def check_t2(SimsDataset, S):
    try:
        ds = SimsDataset(S['valid'])
        item = ds[0]
    except Exception as e:
        return _bad(f"SimsDataset 运行出错 / raised: {e}")
    if len(ds) != 456:
        return _bad(f"len(ds) 应为 456，你得到 {len(ds)} / should be 456 for valid")
    exp = {'text': (39, 768), 'text_mask': (39,), 'audio': (400, 33), 'a_mask': (400,),
           'vision': (55, 709), 'v_mask': (55,), 'y': ()}
    for k, shp in exp.items():
        if k not in item:
            return _bad(f"__getitem__ 返回的字典缺少 {k} / returned dict is missing {k}")
        v = item[k]
        if not isinstance(v, torch.Tensor):
            return _bad(f"{k} 应是 torch.Tensor / {k} should be a torch.Tensor")
        if tuple(v.shape) != shp:
            return _bad(f"{k} 形状应为 {shp}，你得到 {tuple(v.shape)} / {k} shape should be {shp}")
    _ok("Dataset 写对了：一次返回一个样本的字典 / Dataset correct: one sample dict per index")


def check_t3(train_loader, valid_loader):
    from torch.utils.data import RandomSampler, SequentialSampler
    if not isinstance(train_loader.sampler, RandomSampler):
        return _bad("训练集要 shuffle=True / train loader needs shuffle=True")
    if not isinstance(valid_loader.sampler, SequentialSampler):
        return _bad("验证集不要打乱 / valid loader should use shuffle=False")
    b = next(iter(train_loader))
    if tuple(b['audio'].shape) != (32, 400, 33) or tuple(b['y'].shape) != (32,):
        return _bad(f"训练 batch 中 audio 应为 (32, 400, 33)、y 应为 (32,)，你得到 {tuple(b['audio'].shape)}、{tuple(b['y'].shape)} / train batch shapes wrong")
    _ok("DataLoader OK：默认 collate 会把字典里的张量自动叠成一批 / default collate stacks dict tensors into a batch")


def check_t4(masked_mean, PooledMLP, batch):
    x = torch.tensor([[[1., 2.], [3., 4.], [9., 9.]], [[5., 6.], [9., 9.], [9., 9.]]])
    m = torch.tensor([[1., 1., 0.], [1., 0., 0.]])
    out = masked_mean(x, m)
    if not torch.allclose(out, torch.tensor([[2., 3.], [5., 6.]])):
        return _bad(f"masked_mean 玩具例子应得 [[2,3],[5,6]]，你得到 {out.tolist()} / toy example wrong")
    model = PooledMLP()
    y = model(batch)
    if tuple(y.shape) != (batch['y'].shape[0],):
        return _bad(f"模型输出应为 (B,)，你得到 {tuple(y.shape)}。最后记得 squeeze(-1) / output should be (B,); remember squeeze(-1)")
    if not y.requires_grad:
        return _bad("输出没有梯度，是不是用了 numpy 或 torch.no_grad？/ output has no grad")
    n = sum(p.numel() for p in model.parameters())
    _ok(f"模型 OK，参数量 {n:,} / Model OK, {n:,} parameters")


def check_t5(train_one_epoch, predict, PooledMLP, train_loader, valid_loader, device):
    torch.manual_seed(0)
    model = PooledMLP().to(device)
    before = copy.deepcopy(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = train_one_epoch(model, train_loader, opt, torch.nn.L1Loss(), device)
    if not isinstance(loss, float):
        return _bad("train_one_epoch 应返回一个 float（平均损失）/ should return a float (mean loss); use loss.item()")
    if all(torch.equal(before[k], v) for k, v in model.state_dict().items()):
        return _bad("训练后参数没变：忘了 loss.backward() 或 optimizer.step()？/ params unchanged: missing backward() or step()?")
    after = copy.deepcopy(model.state_dict())
    p, y = predict(model, valid_loader, device)
    if not all(torch.equal(after[k], v) for k, v in model.state_dict().items()):
        return _bad("predict 改动了参数！预测时不能训练 / predict changed the parameters!")
    if model.training:
        return _bad("predict 里要先 model.eval() / call model.eval() inside predict")
    if len(p) != 456 or len(y) != 456 or not isinstance(p, np.ndarray):
        return _bad("predict 应返回两个长度 456 的 numpy 数组 / should return two numpy arrays of length 456")
    _ok(f"训练与预测循环 OK（第一轮平均损失 {loss:.3f}）/ Train & predict loops OK (epoch-1 loss {loss:.3f})")


def check_t6(res, best_epoch):
    if res is None:
        return _bad("res 还是 None / res is still None")
    if res['Acc-2'] < 0.75:
        return _bad(f"测试集 Acc-2 只有 {res['Acc-2']:.3f}，正常应在 0.78 左右或更高。检查是否载回了最佳参数 / expected ~0.78+; did you reload the best state?")
    if not isinstance(best_epoch, int) or best_epoch < 1:
        return _bad("best_epoch 应是验证集最好的那一轮（从 1 开始的整数）/ best_epoch should be the int epoch with best valid MAE")
    _ok(f"早停训练 OK：最佳在第 {best_epoch} 轮，测试 Acc-2 {res['Acc-2']:.3f}、MAE {res['MAE']:.3f} / Early stopping OK")


def check_t7(SeqModel, batch):
    model = SeqModel()
    if not any(isinstance(m, torch.nn.LSTM) for m in model.modules()):
        return _bad("SeqModel 里应至少有一个 nn.LSTM / SeqModel should contain an nn.LSTM")
    y = model(batch)
    if tuple(y.shape) != (batch['y'].shape[0],):
        return _bad(f"输出应为 (B,)，你得到 {tuple(y.shape)} / output should be (B,)")
    b2 = {k: v.clone() for k, v in batch.items()}
    b2['audio'] = b2['audio'] + 100 * (1 - b2['a_mask'])[..., None]
    b2['vision'] = b2['vision'] + 100 * (1 - b2['v_mask'])[..., None]
    model.eval()
    with torch.no_grad():
        same = torch.allclose(model(batch), model(b2), atol=1e-4)
    if not same:
        return _bad("改动补齐位置的值后输出变了：池化时没用 mask / output changed when padding values changed — pool with the mask")
    _ok("序列模型 OK，且不受补齐值影响 / Sequence model OK and ignores padding")


def check_t8(results):
    if not isinstance(results, list) or len(results) < 3:
        return _bad("results 应是至少 3 个种子的结果列表 / results should be a list of ≥3 seed runs")
    acc = np.array([r['Acc-2'] for r in results])
    if acc.std() == 0:
        return _bad("不同种子结果完全相同：种子没设对，或每次都没重新建模型 / identical across seeds: seed not applied or model not rebuilt")
    _ok(f"Acc-2 = {acc.mean():.3f} ± {acc.std():.3f}（{len(acc)} 个种子）/ over {len(acc)} seeds")
