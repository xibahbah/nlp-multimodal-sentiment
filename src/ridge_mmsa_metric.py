"""Ridge 基线，用 MMSA 的 SIMS 评价函数（逐行移植自 MMSA utils/metricsTop.py __eval_sims_regression）。"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from chsims_prep import load_and_clean

def mmsa_sims(pred, y):
    p = np.clip(np.asarray(pred, float), -1, 1); t = np.clip(np.asarray(y, float), -1, 1)
    def bins(x, edges):
        out = x.copy()
        for i in range(len(edges) - 1):
            out[(x > edges[i]) & (x <= edges[i + 1])] = i
        return out
    e2, e3, e5 = [-1.01, 0, 1.01], [-1.01, -.1, .1, 1.01], [-1.01, -.7, -.1, .1, .7, 1.01]
    p2, t2 = bins(p, e2), bins(t, e2)
    return dict(Acc2=(p2 == t2).mean(), Acc3=(bins(p, e3) == bins(t, e3)).mean(),
                Acc5=(bins(p, e5) == bins(t, e5)).mean(), F1=f1_score(t2, p2, average='weighted'),
                MAE=np.abs(p - t).mean(), Corr=np.corrcoef(p, t)[0, 1])

def mm(x, m):
    return (x * m[..., None]).sum(1) / np.maximum(m.sum(1, keepdims=True), 1)

S = load_and_clean('.')
F = {s: {'T': mm(S[s]['text'], S[s]['text_mask']), 'A': mm(S[s]['audio'], S[s]['a_mask']),
         'V': mm(S[s]['vision'], S[s]['v_mask'])} for s in S}
y = {s: S[s]['y'] for s in S}
print('test label==0:', int((y['test'] == 0).sum()), 'of', len(y['test']))
for name in ['T', 'A', 'V', 'TAV']:
    X = {s: np.concatenate([F[s][c] for c in name], 1) for s in S}
    best = min([0.1, 1, 10, 100, 1000, 3000, 10000],
               key=lambda a: np.abs(np.clip(Ridge(alpha=a).fit(X['train'], y['train']).predict(X['valid']), -1, 1) - y['valid']).mean())
    pr = Ridge(alpha=best).fit(X['train'], y['train']).predict(X['test'])
    r = mmsa_sims(pr, y['test'])
    nz = y['test'] != 0
    print(f"{name:4s} alpha={best:<6} " + ' '.join(f"{k}={v:.4f}" for k, v in r.items()),
          f"| Non0 Acc2={((pr[nz] > 0) == (y['test'][nz] > 0)).mean():.4f}")
