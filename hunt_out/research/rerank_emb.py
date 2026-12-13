"""Does a pretrained sentence embedding (bge-small, precomputed) add signal to the re-ranker?

Nested: for outer fold f, an LR on embeddings is trained on the 4 other folds to score fold f, and
inner LRs (3 folds -> 1) score the training folds, so the re-ranker never sees in-sample scores.
"""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
import train_rerank as tr

d = tr.d
E = np.load(tr.tl.OUT.parents[0] / "embed_bge_small_40albums.npy")
ids = json.load(open(tr.tl.OUT.parents[0] / "embed_bge_small_40albums_ids.json"))
albums = sorted(d.album.unique())
assert [len(v) for v in ids] == d.groupby("album", sort=True).size().loc[albums].tolist()
assert (d.album.to_numpy() == np.repeat(albums, [len(v) for v in ids])).all()
flat_ids = [e for v in ids for e in v]
assert flat_ids == d.event_id.astype(str).tolist()
y_all = d.key.to_numpy(); fold_all = d.fold.to_numpy()
ok = (d.pred_story != "Noise").to_numpy() & (d.fam != "unique").to_numpy()


def lr_score(train_mask, apply_mask):
    m = LogisticRegression(C=1.0, max_iter=300).fit(E[train_mask], y_all[train_mask])
    return m.decision_function(E[apply_mask])


outer = {}   # fold f -> row scores for all rows (training rows via inner CV, fold f via 4-fold model)
for f in range(5):
    s = np.full(len(d), np.nan)
    s[fold_all == f] = lr_score(ok & (fold_all != f), fold_all == f)
    for g in range(5):
        if g == f:
            continue
        s[fold_all == g] = lr_score(ok & (fold_all != f) & (fold_all != g), fold_all == g)
    outer[f] = s
    print("fold", f, "emb scores done", flush=True)

c = tr.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool)
cat = np.zeros(X0.shape[1] + 3, bool); cat[X0.shape[1] - 2:X0.shape[1]] = True
p = np.full(len(c), np.nan); p_base = np.full(len(c), np.nan)
for f in range(5):
    s = outer[f][c.idx]
    st = pd.Series(s).groupby(c.sid.to_numpy())
    X = np.column_stack([X0, s, st.rank(ascending=False).to_numpy(), (st.transform("max") - s).to_numpy()])
    trm = nonu & (c.fold != f).to_numpy(); te = (c.fold == f).to_numpy()
    p[te] = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(X[trm], y[trm]).predict_proba(X[te])[:, 1]
for thr in [.4, .45, .5]:
    tr.fit.quality(f"+bge LR score thr {thr}", tr.select(c, p, thr))
# the embedding score alone as the ranker (no other features), for reference
alone = np.concatenate([outer[f][c.idx][(c.fold == f).to_numpy()] for f in range(5)])
order = np.concatenate([np.flatnonzero((c.fold == f).to_numpy()) for f in range(5)])
pa = np.full(len(c), np.nan); pa[order] = alone
tr.fit.quality("bge score alone, top-goal", tr.select(c, 1 / (1 + np.exp(-pa)), 2.0))
np.save(tr.tl.OUT / "rerank_p_emb.npy", p)
