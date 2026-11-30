"""第 1 本练习的“标准答案”打包成函数，第 2 本（PyTorch）直接调用。
Part-1 solutions packaged as functions, used directly by Part 2 (PyTorch).

load_and_clean(root) 返回 / returns:
    S[split] = dict(text, text_mask, audio, a_mask, vision, v_mask, y, y_T, y_A, y_V, id)
    全部是 float32 的 numpy 数组；声音和画面已截断并标准化（统计量只来自训练集），补齐位置为 0。
    All float32 numpy arrays; audio/vision clipped and standardized with train-only statistics; padding = 0.
"""
import pickle
from pathlib import Path

import numpy as np


def _mask(lens, T):
    return (np.arange(T)[None, :] < np.asarray(lens)[:, None]).astype(np.float32)


def _valid_frames(x, lens):
    return np.concatenate([x[n, :lens[n]] for n in range(len(x))])


def _fit(x, lens):
    f = _valid_frames(x, lens)
    lo, hi = np.percentile(f, [0.5, 99.5], axis=0)
    f = np.clip(f, lo, hi)
    return dict(lo=lo, hi=hi, mu=f.mean(0), sd=f.std(0) + 1e-6)


def _apply(x, lens, sc):
    out = (np.clip(x, sc['lo'], sc['hi']) - sc['mu']) / sc['sd']
    return (out * _mask(lens, x.shape[1])[..., None]).astype(np.float32)


def load_and_clean(root='.'):
    with open(Path(root) / 'Processed' / 'unaligned_39.pkl', 'rb') as f:
        data = pickle.load(f)
    S = {}
    for s in ['train', 'valid', 'test']:
        d = data[s]
        a_len, v_len = np.asarray(d['audio_lengths']), np.asarray(d['vision_lengths'])
        S[s] = dict(
            text=np.asarray(d['text'], np.float32),
            text_mask=np.asarray(d['text_bert'])[:, 1, :].astype(np.float32),
            audio=np.asarray(d['audio'], np.float32), a_len=a_len, a_mask=_mask(a_len, 400),
            vision=np.asarray(d['vision'], np.float32), v_len=v_len, v_mask=_mask(v_len, 55),
            y=np.asarray(d['regression_labels'], np.float32),
            y_T=np.asarray(d['regression_labels_T'], np.float32),
            y_A=np.asarray(d['regression_labels_A'], np.float32),
            y_V=np.asarray(d['regression_labels_V'], np.float32),
            id=np.asarray(d['id']))
    del data
    sc_a = _fit(S['train']['audio'], S['train']['a_len'])
    sc_v = _fit(S['train']['vision'], S['train']['v_len'])
    for s in S:
        S[s]['audio'] = _apply(S[s]['audio'], S[s]['a_len'], sc_a)
        S[s]['vision'] = _apply(S[s]['vision'], S[s]['v_len'], sc_v)
    return S


def evaluate(pred, y):
    """和第 1 本练习 8 相同 / Same as Part-1 Exercise 8."""
    from sklearn.metrics import f1_score
    pred = np.clip(np.asarray(pred, dtype=np.float64), -1, 1)
    y = np.asarray(y, dtype=np.float64)
    nz = y != 0
    return {
        'MAE': np.abs(pred - y).mean(),
        'Corr': np.corrcoef(pred, y)[0, 1],
        'Acc-2': ((pred[nz] > 0) == (y[nz] > 0)).mean(),
        'Acc-3': (np.digitize(pred, [-0.1, 0.1]) == np.digitize(y, [-0.1, 0.1])).mean(),
        'F1': f1_score(y[nz] > 0, pred[nz] > 0, average='weighted'),
    }
