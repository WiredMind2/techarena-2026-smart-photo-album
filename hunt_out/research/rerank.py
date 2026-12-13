"""OOF HGB re-ranker over every candidate (one per scene/title), top-quota by probability."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import train_layer as tl
c = tl.collect(); X = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool)
sid = (c.idx.map(lambda i: tl.d.album[i] + '|' + str(tl.d.pred_story[i]))).to_numpy()
c['sid'] = sid
def topk(p, use):
    t = c.assign(p=np.where(use, p, -c.r.to_numpy()))  # unique albums keep integer rank
    t = t.sort_values(['sid', 'p'], ascending=[True, False])
    keep = t.groupby('sid').cumcount() < t.goal
    return tl.d.index.isin(t.idx[keep])
for name, kw in [('d', dict(max_iter=150, max_leaf_nodes=15, learning_rate=.08)),
                 ('s', dict(max_iter=90, max_leaf_nodes=9))]:
    p = np.full(len(c), np.nan)
    for f in range(5):
        tr = nonu & (c.fold != f).to_numpy(); te = (c.fold == f).to_numpy()
        m = HistGradientBoostingClassifier(l2_regularization=2, random_state=1, early_stopping=False, **kw).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    tl.fit.quality('rerank ' + name + ' top-goal', topk(p, nonu))
    np.save(tl.OUT / f'rerank_p_{name}.npy', p)
    # hybrid: keep top 3 by integer rank, rest by prob for big stories
    t = c.assign(p=np.where(c.r < 3, 10 - c.r, p)); t = t.sort_values(['sid', 'p'], ascending=[True, False])
    keep = (t.groupby('sid').cumcount() < t.goal) & nonu[t.index]
    keep |= (~nonu[t.index]) & (t.r < t.goal)
    tl.fit.quality('hybrid ' + name, tl.d.index.isin(t.idx[keep]))
