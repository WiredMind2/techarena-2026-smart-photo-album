"""Add predicted story type and subject tag (categorical) to the candidate features."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import train_layer as tl
d = tl.d
c = tl.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool)
c['sid'] = c.idx.map(lambda i: d.album[i] + '|' + str(d.pred_story[i]))
types = sorted(d.pred_type.astype(str).unique()); tags = sorted(d.tag.unique())
print(len(types), 'types', len(tags), 'tags', flush=True)
ty = d.pred_type.astype(str).map({t: i for i, t in enumerate(types)}).to_numpy()[c.idx]
tg = d.tag.map({t: i for i, t in enumerate(tags)}).to_numpy()[c.idx]
X = np.column_stack([X0, ty, tg])
cat = np.zeros(X.shape[1], bool); cat[-2:] = True
def run(X, name, kw):
    p = np.full(len(c), np.nan)
    for f in range(5):
        tr = nonu & (c.fold != f).to_numpy(); te = (c.fold == f).to_numpy()
        m = HistGradientBoostingClassifier(l2_regularization=2, random_state=1, early_stopping=False,
                                           categorical_features=cat, **kw).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    t = c.assign(p=np.where(nonu, p, -c.r.to_numpy())).sort_values(['sid', 'p'], ascending=[True, False])
    t['q'] = t.groupby('sid').cumcount()
    tl.fit.quality(name + ' top-goal', d.index.isin(t.idx[t.q < t.goal]))
    big = ((t.goal >= 4) & nonu[t.index]).to_numpy()
    for thr in [.35, .4, .45, .5]:
        keep = np.where(big, (t.q < 3) | (t.p > thr), t.q < t.goal)
        tl.fit.quality(f'{name} thr{thr}', d.index.isin(t.idx[keep]))
    return p
for nm, kw in [('d', dict(max_iter=150, max_leaf_nodes=15, learning_rate=.08)),
               ('big', dict(max_iter=300, max_leaf_nodes=31, learning_rate=.05))]:
    p = run(X, '+type/tag ' + nm, kw); np.save(tl.OUT / f'rerank_p_tt_{nm}.npy', p)
