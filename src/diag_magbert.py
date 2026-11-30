"""MAG-BERT 异常诊断：数据输入、预训练权重、训练过程，一次跑完。

在放有 bert-base-chinese/ 的目录下运行（和 run_all.py 同一个目录）：

  基线（不改任何设置，复现异常）:
    python diag_magbert.py --pkl /path/unaligned_39.pkl --label_csv /path/label.csv --tag baseline
  对照（声音、画面置零，只留文本通路）:
    python diag_magbert.py --pkl ... --control zero_av --tag zero_av
  修复候选（一次只开一个）:
    python diag_magbert.py --pkl ... --fix av_norm --tag fix_av_norm

输出在 diag_out/<tag>/：report.md、epochs.csv、test_preds.csv。
训练设置与 MMSA 的 BERT_MAG trainer 相同：Adam、L1Loss、默认学习率和 batch、按验证集 Loss 早停。
"""
import argparse, copy, io, json, logging, os, pickle, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

p = argparse.ArgumentParser()
p.add_argument('--pkl', required=True)
p.add_argument('--label_csv', default='')
p.add_argument('--bert', default='bert-base-chinese')
p.add_argument('--seed', type=int, default=1111)
p.add_argument('--tag', default='baseline')
p.add_argument('--fix', default='none', choices=['none', 'av_norm'])
p.add_argument('--control', default='none', choices=['none', 'zero_av'])
p.add_argument('--lr', type=float, default=None, help='只用于验证假设；默认不改')
p.add_argument('--beta', type=float, default=None, help='只用于验证假设；默认不改')
p.add_argument('--max_epochs', type=int, default=40)
p.add_argument('--skip_probe', action='store_true')
a = p.parse_args()

if not torch.cuda.is_available():      # MMSA 假定有 CUDA；没有时只做兼容，不影响 GPU 上的行为
    torch.cuda.set_device = lambda *x, **k: None
    torch.cuda.empty_cache = lambda: None

from MMSA.config import get_config_regression
from MMSA.data_loader import MMDataset
from MMSA.models import AMIO
from MMSA.utils import MetricsTop
from MMSA.utils.functions import setup_seed

OUT = Path('diag_out') / a.tag
OUT.mkdir(parents=True, exist_ok=True)
LINES = []


def say(s=''):
    print(s, flush=True)
    LINES.append(str(s))


def stats(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    return f'min={x.min():.4g} max={x.max():.4g} mean={x.mean():.4g} std={x.std():.4g}'


def flag(ok, msg):
    say(f"- {'✅' if ok else '❌'} {msg}")
    return ok


# ---------------------------------------------------------------- 配置
args = get_config_regression('bert_mag', 'sims')
args['featurePath'] = a.pkl
args['train_mode'] = 'regression'
args['custom_feature'] = None
args['feature_T'] = args['feature_A'] = args['feature_V'] = ''
args['device'] = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
args['cur_seed'] = 1
if a.lr is not None:
    args['learning_rate'] = a.lr
if a.beta is not None:
    args['beta_shift'] = a.beta

import transformers
say(f'# MAG-BERT 诊断报告（tag={a.tag}）')
say(f'- 时间 {time.strftime("%Y-%m-%d %H:%M:%S")}；seed={a.seed}；fix={a.fix}；control={a.control}')
say(f'- torch {torch.__version__}；transformers {transformers.__version__}；device={args["device"]}')
say('- 配置：' + json.dumps({k: (str(v) if not isinstance(v, (int, float, str, bool, list, type(None))) else v)
                              for k, v in dict(args).items()}, ensure_ascii=False))

# ---------------------------------------------------------------- 1 数据输入
say('\n## 1 数据输入检查')
with open(a.pkl, 'rb') as f:
    RAW = pickle.load(f)
say(f'- pkl 的键：{list(RAW["train"].keys())}')
for s in ('train', 'valid', 'test'):
    d = RAW[s]
    say(f'- {s}: text_bert {np.asarray(d["text_bert"]).shape} dtype={np.asarray(d["text_bert"]).dtype}；'
        f'audio {d["audio"].shape}；vision {d["vision"].shape}；labels {np.asarray(d["regression_labels"]).shape}')

say('\n### 1.1 Tokenizer / input_ids / attention_mask')
tok = None
try:
    from transformers import BertTokenizer
    tok = BertTokenizer.from_pretrained(a.bert)
except Exception as e:
    say(f'- ⚠️ 无法加载 tokenizer（{type(e).__name__}: {e}），跳过解码对照')

tb = np.asarray(RAW['train']['text_bert'])
ids, mask, seg = tb[:, 0, :].astype(np.int64), tb[:, 1, :], tb[:, 2, :]
L = mask.sum(1).astype(int)
order = np.argsort(L)
pick = [order[0], order[len(order) // 4], order[len(order) // 2], order[3 * len(order) // 4], order[-1]]
for i in pick:
    say(f'\n样本 train[{i}]  id={RAW["train"]["id"][i]}  label={float(RAW["train"]["regression_labels"][i]):+.1f}')
    say(f'  原文      : {RAW["train"]["raw_text"][i]}')
    say(f'  input_ids : {ids[i].tolist()}')
    if tok is not None:
        say(f'  解码      : {"".join(tok.convert_ids_to_tokens(ids[i][:L[i]].tolist()))}')
    say(f'  attn_mask : {mask[i].astype(int).tolist()}  (有效长度 {L[i]})')
    say(f'  segment   : {seg[i].astype(int).tolist()}')

say('\n### 1.2 全量统计（train）')
flag((L > 0).all(), f'没有空输入：有效长度最小 {L.min()}，最大 {L.max()}，中位数 {int(np.median(L))}')
flag(len(np.unique(ids, axis=0)) > 0.9 * len(ids), f'不同文本产生不同输入：{len(np.unique(ids, axis=0))}/{len(ids)} 行 input_ids 互不相同')
mono = all((m[:l] == 1).all() and (m[l:] == 0).all() for m, l in zip(mask, L))
flag(mono, 'attention_mask 形如 1…10…0（没有中间断开）')
flag((ids[:, 0] == 101).mean() > 0.99, f'首位是 [CLS]=101 的比例 {(ids[:, 0] == 101).mean():.3f}')
sep = np.mean([ids[i, L[i] - 1] == 102 for i in range(len(ids))])
flag(sep > 0.99, f'有效部分末位是 [SEP]=102 的比例 {sep:.3f}')
padz = np.mean([(ids[i, L[i]:] == 0).all() for i in range(len(ids))])
flag(padz > 0.99, f'mask 之外的 input_ids 全为 0 的比例 {padz:.3f}')
full = (L == ids.shape[1]).mean()
say(f'- 有效长度等于最大长度 {ids.shape[1]} 的比例（可能被截断）：{full:.3f}')
flag(set(np.unique(seg).tolist()) <= {0, 1}, f'segment 取值 {np.unique(seg).tolist()}')
if tok is not None:
    vs = tok.vocab_size
    flag(ids.max() < vs, f'input_ids 最大值 {ids.max()} < 词表大小 {vs}')
    hit = 0
    for i in range(len(ids)):
        dec = ''.join(t for t in tok.convert_ids_to_tokens(ids[i][1:L[i] - 1].tolist())).replace('##', '')
        raw = ''.join(str(RAW['train']['raw_text'][i]).split()).lower()
        hit += (dec.replace('[UNK]', '') == raw) or (dec[:3] == raw[:3])
    flag(hit / len(ids) > 0.95, f'解码结果与原文一致（或前 3 字一致）的比例 {hit / len(ids):.3f}')

if a.label_csv and os.path.exists(a.label_csv):
    say('\n### 1.3 与 label.csv 的对应')
    import pandas as pd
    lab = pd.read_csv(a.label_csv, header=None, dtype=str)
    if lab.iloc[0, 0] == 'video_id':
        lab = lab.iloc[1:]
    lab.columns = ['video_id', 'clip_id', 'text', 'label', 'label_T', 'label_A', 'label_V', 'annotation', 'mode'][:lab.shape[1]]
    key = {f'{v}$_${c}': (t, float(l)) for v, c, t, l in zip(lab.video_id, lab.clip_id, lab.text, lab.label)}
    for s in ('train', 'valid', 'test'):
        d = RAW[s]
        n = len(d['id']); found = lab_ok = txt_ok = 0
        for i in range(n):
            k = str(d['id'][i])
            if k in key:
                found += 1
                lab_ok += abs(key[k][1] - float(d['regression_labels'][i])) < 1e-6
                txt_ok += ''.join(str(key[k][0]).split()) == ''.join(str(d['raw_text'][i]).split())
        flag(found == n and lab_ok == n, f'{s}: {found}/{n} 个 id 在 label.csv 中找到；标签一致 {lab_ok}；文本一致 {txt_ok}')

say('\n### 1.4 声音、画面特征（原始值，进入模型前）')
for m, lk in (('audio', 'audio_lengths'), ('vision', 'vision_lengths')):
    x = RAW['train'][m]
    bad = int(np.isnan(x).sum() + np.isinf(x).sum())
    ln = np.asarray(RAW['train'][lk]).astype(int)
    valid = np.concatenate([x[i, :ln[i]] for i in range(len(x))], 0)
    valid = np.nan_to_num(valid, nan=0, posinf=0, neginf=0)
    sd = valid.std(0)
    say(f'- {m}: 形状 {x.shape}；NaN/inf 个数 {bad}；有效帧 {stats(valid)}')
    say(f'  每维标准差：中位数 {np.median(sd):.4g}，最大 {sd.max():.4g}，最小 {sd.min():.4g}；|值|>10 的比例 {(np.abs(valid) > 10).mean():.4f}；|值|>100 的比例 {(np.abs(valid) > 100).mean():.4f}')
    say(f'  有效长度：min={ln.min()} 中位数={int(np.median(ln))} max={ln.max()}（补齐到 {x.shape[1]}）')
say('- 说明：MAG-BERT 的配置 need_normalize=False，上面这些原始值会直接进入 MAG。')

say('\n### 1.5 标签分布')
med_train = float(np.median(RAW['train']['regression_labels']))
for s in ('train', 'valid', 'test'):
    y = np.asarray(RAW[s]['regression_labels'], dtype=float)
    say(f'- {s}: n={len(y)}；负(<0) {int((y < 0).sum())}；零 {int((y == 0).sum())}；正(>0) {int((y > 0).sum())}；'
        f'非正类占比 {np.mean(y <= 0):.4f}；均值 {y.mean():+.4f}；中位数 {np.median(y):+.2f}')
yt = np.asarray(RAW['test']['regression_labels'], dtype=float)
say(f'- **常数基线**：一律预测训练集中位数 {med_train:+.2f} 时，test MAE={np.abs(yt - med_train).mean():.4f}，'
    f'Acc-2={np.mean((med_train > 0) == (yt > 0)):.4f}。模型若接近这两个数，就是退化成了常数。')

# ---------------------------------------------------------------- 数据集与修复
DS = {s: MMDataset(args, mode=s) for s in ('train', 'valid', 'test')}
if 'seq_lens' in args:
    args['seq_lens'] = DS['train'].get_seq_len()

if a.control == 'zero_av':
    for s in DS:
        DS[s].audio[:] = 0; DS[s].vision[:] = 0
    say('\n**对照：声音、画面全部置零。**')
if a.fix == 'av_norm':
    say('\n**修复 av_norm：声音、画面按训练集有效帧做标准化（z-score），再截断到 [-5, 5]，补齐位置保持 0。**')
    for m, lk in (('audio', 'audio_lengths'), ('vision', 'vision_lengths')):
        ln = np.asarray(RAW['train'][lk]).astype(int)
        x = np.nan_to_num(getattr(DS['train'], m), nan=0, posinf=0, neginf=0)
        v = np.concatenate([x[i, :ln[i]] for i in range(len(x))], 0)
        mu, sd = v.mean(0), v.std(0) + 1e-6
        for s in DS:
            xs = np.nan_to_num(getattr(DS[s], m), nan=0, posinf=0, neginf=0)
            l2 = np.asarray(RAW[s][lk]).astype(int)
            z = np.clip((xs - mu) / sd, -5, 5)
            keep = (np.arange(xs.shape[1])[None, :] < l2[:, None])[..., None]
            setattr(DS[s], m, (z * keep).astype(np.float32))
        say(f'- {m} 标准化后（train）：{stats(getattr(DS["train"], m))}')
del RAW['train']['audio'], RAW['train']['vision']


def loaders(seed):
    g = torch.Generator(); g.manual_seed(seed)
    return {'train': DataLoader(DS['train'], batch_size=args['batch_size'], shuffle=True, generator=g, num_workers=2),
            'valid': DataLoader(DS['valid'], batch_size=args['batch_size'], shuffle=False, num_workers=2),
            'test': DataLoader(DS['test'], batch_size=args['batch_size'], shuffle=False, num_workers=2)}


def groups(model):
    g = {'bert.embeddings': [], 'bert.encoder': [], 'bert.pooler': [], 'MAG': [], 'classifier': [], 'other': []}
    for n, prm in model.named_parameters():
        k = ('MAG' if '.MAG.' in n else 'bert.embeddings' if '.embeddings.' in n else 'bert.encoder' if '.encoder.' in n
             else 'bert.pooler' if '.pooler.' in n else 'classifier' if 'classifier' in n else 'other')
        g[k].append((n, prm))
    return {k: v for k, v in g.items() if v}


def unpack(b):
    dev = args['device']
    return b['text'].to(dev), b['audio'].to(dev), b['vision'].to(dev), b['labels']['M'].to(dev).view(-1, 1)


MAGLOG = {}


def mag_hook(mod, inp, out):
    with torch.no_grad():
        te, vis, ac = inp
        wv = torch.relu(mod.W_hv(torch.cat((vis, te), -1))); wa = torch.relu(mod.W_ha(torch.cat((ac, te), -1)))
        hm = wv * mod.W_v(vis) + wa * mod.W_a(ac)
        en, hn = te.norm(2, -1), hm.norm(2, -1)
        alpha = torch.minimum(en / (hn + 1e-6) * mod.beta_shift, torch.ones_like(en))
        shift = alpha.unsqueeze(-1) * hm
        s0 = torch.nn.functional.normalize(shift[:, 0], dim=-1)
        cos = (s0 @ s0.T).mean().item()
        MAGLOG.update(vis_absmax=vis.abs().max().item(), ac_absmax=ac.abs().max().item(),
                      em_norm=en.mean().item(), hm_norm_med=hn.median().item(), hm_norm_max=hn.max().item(),
                      alpha_mean=alpha.mean().item(), shift_over_em=(shift.norm(2, -1) / (en + 1e-6)).mean().item(),
                      shift_cos_across_samples=cos, finite=bool(torch.isfinite(out).all()))


# ---------------------------------------------------------------- 2 预训练模型
say('\n## 2 预训练模型检查')
bdir = Path(a.bert)
if bdir.is_dir():
    for f in sorted(bdir.iterdir()):
        say(f'- {a.bert}/{f.name}: {f.stat().st_size / 1e6:.1f} MB')
    wsz = max([f.stat().st_size for f in bdir.iterdir() if f.suffix in ('.bin', '.safetensors', '.h5')] or [0])
    flag(wsz > 3e8, f'权重文件大小 {wsz / 1e6:.0f} MB（bert-base-chinese 应约 400 MB）')
else:
    say(f'- ⚠️ 当前目录下没有 {a.bert}/ 文件夹，权重将从 Hugging Face 缓存或网络加载')

if not a.skip_probe:
    setup_seed(a.seed)
    probe = AMIO(copy.deepcopy(args)).to(args['device'])
    say('### 2.1 权重加载')
    try:
        from MMSA.models.singleTask.BERT_MAG import MAG_BertForSequenceClassification as _M
    except Exception:
        _M = type(probe.Model.model)
    try:
        _, info = _M.from_pretrained(a.bert, args=args, num_labels=1, output_loading_info=True)
        miss, unexp = info['missing_keys'], info['unexpected_keys']
        say(f'- missing_keys（随机初始化）共 {len(miss)} 个：{miss}')
        say(f'- unexpected_keys（预训练里有但没用上）共 {len(unexp)} 个：{unexp[:12]}{" …" if len(unexp) > 12 else ""}')
        core_missing = [k for k in miss if 'MAG' not in k and 'classifier' not in k]
        flag(not core_missing, f'BERT 主体（embeddings/encoder/pooler）没有缺失权重；缺失的只应是 MAG 和 classifier。主体缺失：{core_missing[:8]}')
    except Exception as e:
        say(f'- ⚠️ 取 loading_info 失败：{type(e).__name__}: {e}')
    try:
        from transformers import BertModel
        ref = BertModel.from_pretrained(a.bert).state_dict()
        sd = probe.Model.model.bert.state_dict()
        cmp = [k for k in ref if k in sd and ref[k].shape == sd[k].shape and ref[k].dtype.is_floating_point]
        same = sum(torch.equal(ref[k].cpu(), sd[k].cpu()) for k in cmp)
        flag(same == len(cmp) and len(cmp) > 0, f'与直接加载的 BertModel 逐张量对比：{same}/{len(cmp)} 个张量完全相同')
        we = ref['embeddings.word_embeddings.weight']
        say(f'- 词向量矩阵 {tuple(we.shape)}：整体 std={we.std():.4f}，各行范数的 std={we.norm(dim=1).std():.4f}（随机初始化时分别约为 0.020 和 0.015；真实预训练权重会明显偏离这两个数）')
    except Exception as e:
        say(f'- ⚠️ 与 BertModel 对比失败：{type(e).__name__}: {e}')

    say('\n### 2.2 冻结与解冻')
    G = groups(probe)
    for k, v in G.items():
        tr = sum(q.numel() for _, q in v if q.requires_grad); al = sum(q.numel() for _, q in v)
        say(f'- {k}: 可训练 {tr:,} / 共 {al:,}')
    flag(all(q.requires_grad for _, q in probe.named_parameters()), '全部参数 requires_grad=True（MMSA 的 MAG-BERT 不冻结任何层）')

    say('\n### 2.3 一个 batch 的梯度与一步更新')
    hk = probe.Model.model.bert.MAG.register_forward_hook(mag_hook)
    probe.train()
    opt = torch.optim.Adam(probe.parameters(), lr=args['learning_rate'], weight_decay=args['weight_decay'])
    b = next(iter(loaders(a.seed)['train']))
    t, au, vi, y = unpack(b)
    before = {n: q.detach().clone() for n, q in probe.named_parameters()}
    out = probe(t, au, vi)['M']
    loss = nn.L1Loss()(out, y); opt.zero_grad(); loss.backward()
    say(f'- 第一个 batch：loss={loss.item():.4f}；输出 {stats(out.detach().cpu())}')
    say(f'- MAG 内部：{json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in MAGLOG.items()})}')
    say('  （shift_over_em = 注入的位移范数 / 文本向量范数；shift_cos_across_samples 接近 1 表示每条样本被加上几乎同一个向量）')
    allok = True
    for k, v in G.items():
        gn = [q.grad.norm().item() for _, q in v if q.grad is not None]
        none = sum(q.grad is None for _, q in v)
        fin = all(np.isfinite(gn))
        allok &= fin and none == 0 and sum(gn) > 0
        say(f'- {k}: 梯度范数 合计={np.sqrt(np.sum(np.square(gn))):.4g} 最大={max(gn) if gn else 0:.4g} 最小={min(gn) if gn else 0:.4g}；无梯度的张量 {none} 个；有限={fin}')
    flag(allok, '各组参数都有非零、有限的梯度')
    opt.step()
    for k, v in G.items():
        dl = [(q.detach() - before[n]).abs().max().item() for n, q in v]
        say(f'- {k}: 一步更新后参数最大变化 {max(dl):.3g}；未变化的张量 {sum(d == 0 for d in dl)}/{len(dl)}')
    hk.remove(); del probe, opt, before
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ---------------------------------------------------------------- 3 训练过程
say('\n## 3 训练与预测过程')
setup_seed(a.seed)
model = AMIO(copy.deepcopy(args)).to(args['device'])
hk = model.Model.model.bert.MAG.register_forward_hook(mag_hook)
opt = torch.optim.Adam(model.parameters(), lr=args['learning_rate'], weight_decay=args['weight_decay'])
crit = nn.L1Loss()
metrics = MetricsTop('regression').getMetics('sims')
DL = loaders(a.seed)


def evaluate(split):
    model.eval(); P, Y, tot = [], [], 0.0
    with torch.no_grad():
        for b in DL[split]:
            t, au, vi, y = unpack(b)
            o = model(t, au, vi)['M']
            tot += crit(o, y).item(); P.append(o.cpu()); Y.append(y.cpu())
    P, Y = torch.cat(P), torch.cat(Y)
    r = metrics(P, Y)
    p = P.numpy().ravel()
    r.update(Loss=tot / len(DL[split]), pmin=p.min(), pmax=p.max(), pmean=p.mean(), pstd=p.std(), ppos=float((p > 0).mean()))
    return r, p, Y.numpy().ravel()


rows, best, best_ep, best_state = [], 1e8, 0, None
say('| epoch | train loss | valid loss | valid 预测 min / mean / max | valid 预测 std | valid 正类比例 | valid Acc-2 | valid Corr | test Acc-2 | 梯度范数均值 | MAG shift/em | MAG cos |')
say('|---|---|---|---|---|---|---|---|---|---|---|---|')
for ep in range(1, a.max_epochs + 1):
    model.train(); tl_, gns, nanb = 0.0, [], 0
    for b in DL['train']:
        t, au, vi, y = unpack(b)
        opt.zero_grad(); o = model(t, au, vi)['M']; loss = crit(o, y); loss.backward()
        gn = torch.sqrt(sum((q.grad ** 2).sum() for q in model.parameters() if q.grad is not None)).item()
        gns.append(gn); nanb += not np.isfinite(gn)
        opt.step(); tl_ += loss.item()
    tl_ /= len(DL['train'])
    v, _, _ = evaluate('valid'); ml = dict(MAGLOG); te, _, _ = evaluate('test')
    rows.append(dict(epoch=ep, train_loss=tl_, grad_norm_mean=float(np.mean(gns)), grad_norm_max=float(np.max(gns)), nan_batches=nanb,
                     **{f'valid_{k}': float(x) for k, x in v.items()}, **{f'test_{k}': float(x) for k, x in te.items()},
                     **{f'mag_{k}': x for k, x in ml.items()}))
    say(f"| {ep} | {tl_:.4f} | {v['Loss']:.4f} | {v['pmin']:+.3f} / {v['pmean']:+.3f} / {v['pmax']:+.3f} | {v['pstd']:.4f} | {v['ppos']:.3f} | "
        f"{v['Mult_acc_2']:.4f} | {v['Corr']:.4f} | {te['Mult_acc_2']:.4f} | {np.mean(gns):.3g} | {ml.get('shift_over_em', float('nan')):.3f} | {ml.get('shift_cos_across_samples', float('nan')):.3f} |")
    if v['Loss'] <= best - 1e-6:
        best, best_ep, best_state = v['Loss'], ep, copy.deepcopy(model.state_dict())
    if ep - best_ep >= args['early_stop']:
        break
import pandas as pd
pd.DataFrame(rows).to_csv(OUT / 'epochs.csv', index=False)
say(f'\n- 最佳验证 Loss 在第 {best_ep} 轮（{best:.4f}），共训练 {len(rows)} 轮。test 列只用于观察，不参与选择。')

# ---------------------------------------------------------------- 4 最终测试
say('\n## 4 最终测试集（载回最佳验证轮的参数）')
model.load_state_dict(best_state)
r, pr, y = evaluate('test')
pd.DataFrame({'id': [str(i) for i in DS['test'].ids], 'label': y, 'pred': pr}).to_csv(OUT / 'test_preds.csv', index=False)
say('- 指标：' + ', '.join(f'{k}={float(v):.4f}' for k, v in r.items() if k in ('Mult_acc_2', 'Mult_acc_3', 'Mult_acc_5', 'F1_score', 'MAE', 'Corr', 'Loss')))
q = np.percentile(pr, [0, 5, 25, 50, 75, 95, 100])
say(f'- 原始回归预测：min={q[0]:+.4f} p5={q[1]:+.4f} p25={q[2]:+.4f} 中位数={q[3]:+.4f} p75={q[4]:+.4f} p95={q[5]:+.4f} max={q[6]:+.4f}；均值={pr.mean():+.4f}；std={pr.std():.4f}')
say(f'- 标签：均值={y.mean():+.4f}；std={y.std():.4f}')
pp, yp = pr > 0, y > 0
tn, fp, fn, tp = int((~pp & ~yp).sum()), int((pp & ~yp).sum()), int((~pp & yp).sum()), int((pp & yp).sum())
say(f'- 二分类预测分布：预测非正 {int((~pp).sum())}，预测正 {int(pp.sum())}（真实：非正 {int((~yp).sum())}，正 {int(yp.sum())}）')
say('\n| | 预测非正 | 预测正 |\n|---|---|---|')
say(f'| 真实非正 | {tn} | {fp} |\n| 真实正 | {fn} | {tp} |')
d = lambda x, z: x / z if z else float('nan')
say(f'\n- 非正类：Precision={d(tn, tn + fn):.4f}，Recall={d(tn, tn + fp):.4f}')
say(f'- 正类：Precision={d(tp, tp + fp):.4f}，Recall={d(tp, tp + fn):.4f}')
thr = np.median(pr)
say(f'- **阈值检验**：把阈值从 0 换成预测中位数 {thr:+.4f} 后，Acc-2={np.mean((pr > thr) == yp):.4f}；Corr={r["Corr"]:.4f}。')

say('\n## 5 自动判读')
const = pr.std() < 0.05
if const:
    say(f'- 预测几乎是常数（std={pr.std():.4f}，标签 std={y.std():.4f}），均值 {pr.mean():+.3f}，训练集标签中位数 {med_train:+.2f}。')
    if abs(r['Corr']) < 0.2:
        say('- 换阈值也救不回来（Corr 接近 0）：**不是阈值转换的问题，是训练阶段没有学到有效特征。**')
    else:
        say('- 预测虽然范围很窄但排序有信号（Corr 不低）：需要同时看输出尺度问题。')
    pst = [x['valid_pstd'] for x in rows]
    say(f'- valid 预测 std 逐轮：{[round(x, 4) for x in pst]}。' + ('从第 1 轮起就接近 0：一开始就退化。' if pst[0] < 0.05 else '先有区分度后塌缩：训练中途退化，看塌缩那一轮的梯度范数。'))
else:
    say(f'- 预测有区分度（std={pr.std():.4f}，Corr={r["Corr"]:.4f}，Acc-2={r["Mult_acc_2"]:.4f}）：本次运行没有退化。')
hk.remove()
(OUT / 'report.md').write_text('\n'.join(LINES), encoding='utf-8')
print(f'\n报告已写入 {OUT / "report.md"}')
