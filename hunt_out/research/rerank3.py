"""Add the 84.7 selector's OOF conditional-logit score (d.score) as a feature."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import train_layer as tl
d = tl.d
c = tl.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool)
c['sid'] = c.idx.map(lambda i: d.album[i] + '|' + str(d.pred_story[i]))
cl = d.score.to_numpy()[c.idx]
c['cl'] = cl
rk = c.groupby('sid').cl.rank(ascending=False).to_numpy()
mx = c.groupby('sid').cl.transform('max').to_numpy()
X = np.column_stack([X0, cl, rk, mx - cl])
def run(X, name, kw):
    p = np.full(len(c), np.nan)
    for f in range(5):
        tr = nonu & (c.fold != f).to_numpy(); te = (c.fold == f).to_numpy()
        m = HistGradientBoostingClassifier(l2_regularization=2, random_state=1, early_stopping=False, **kw).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    t = c.assign(p=np.where(nonu, p, -c.r.to_numpy())).sort_values(['sid', 'p'], ascending=[True, False])
    t['q'] = t.groupby('sid').cumcount()
    tl.fit.quality(name + ' top-goal', d.index.isin(t.idx[t.q < t.goal]))
    big = (t.goal >= 4) & nonu[t.index]
    for thr in [.4, .45]:
        keep = np.where(big, (t.q < 3) | (t.p > thr), t.q < t.goal)
        tl.fit.quality(f'{name} thr{thr}', d.index.isin(t.idx[keep]))
    # layer-style: integer rank for top, prob for tail
    big2 = big.to_numpy()
    keep = np.where(big2, (t.r < 3) | (t.p > .45), t.r < t.goal)
    tl.fit.quality(f'{name} layer-style', d.index.isin(t.idx[keep]))
    return p
p = run(X, '+clogit', dict(max_iter=150, max_leaf_nodes=15, learning_rate=.08))
np.save(tl.OUT / 'rerank_p_cl.npy', p)
