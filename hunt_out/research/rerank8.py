"""Moment-priority feature: Bradley-Terry scores of (predicted type, base title) learned from key-vs-non-key candidate
pairs inside stories of the training folds (nested for the re-ranker's own training rows)."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
import train_rerank as tr

d = tr.d
c = tr.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool)
fold = c.fold.to_numpy()
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
base = d.title.str.replace(PFX, "", regex=True).to_numpy()[c.idx]
ptype = d.pred_type.astype(str).to_numpy()[c.idx]
album = c.sid.str.split("|").str[0].to_numpy()
mid = np.array([t + "||" + b for t, b in zip(ptype, base)], dtype=object)
sid = c.sid.to_numpy()


def bt_scores(train_mask, min_albums=3, C=1.0):
    """Return dict moment-id -> priority, learned from pairs (key vs non-key) within training stories."""
    m = train_mask
    alb_count = pd.Series(album[m]).groupby(mid[m]).nunique()
    vocab = {k: i for i, k in enumerate(alb_count[alb_count >= min_albums].index)}
    if not vocab:
        return {}, {}
    rows_i, rows_j = [], []
    for s, g in pd.DataFrame({"sid": sid[m], "key": y[m], "mid": mid[m]}).groupby("sid"):
        pos = [vocab.get(v) for v in g.mid[g.key]]
        neg = [vocab.get(v) for v in g.mid[~g.key]]
        for a in pos:
            for b in neg:
                if a is not None or b is not None:
                    rows_i.append(a); rows_j.append(b)
    n = len(rows_i)
    data, r, cidx = [], [], []
    for k, (a, b) in enumerate(zip(rows_i, rows_j)):
        if a is not None:
            r.append(k); cidx.append(a); data.append(1.0)
        if b is not None:
            r.append(k); cidx.append(b); data.append(-1.0)
    Xd = sparse.csr_matrix((data, (r, cidx)), shape=(n, len(vocab)))
    # symmetric augmentation so the intercept-free logistic sees both classes
    Xa = sparse.vstack([Xd, -Xd]); ya = np.r_[np.ones(n), np.zeros(n)]
    lr = LogisticRegression(C=C, fit_intercept=False, max_iter=2000).fit(Xa, ya)
    return {k: lr.coef_[0][i] for k, i in vocab.items()}, alb_count.to_dict()


def prio_feats(train_mask, apply_idx):
    sc, cnt = bt_scores(train_mask)
    p = np.array([sc.get(v, np.nan) for v in mid[apply_idx]])
    known = ~np.isnan(p)
    # rank of the candidate's priority among the known moments of its story
    t = pd.DataFrame({"sid": sid[apply_idx], "p": p})
    rk = t.groupby("sid").p.rank(ascending=False).to_numpy()
    nk = t.groupby("sid").p.transform("count").to_numpy()
    return np.column_stack([p, rk, nk, known.astype(float)])


cat0 = np.zeros(X0.shape[1], bool); cat0[-2:] = True
p_out = np.full(len(c), np.nan)
for f in range(5):
    F = np.zeros((len(c), 4))
    te = fold == f
    F[te] = prio_feats(nonu & (fold != f), np.flatnonzero(te))
    for g in range(5):
        if g != f:
            app = fold == g
            F[app] = prio_feats(nonu & (fold != f) & (fold != g), np.flatnonzero(app))
    X = np.hstack([X0, F])
    cat = np.zeros(X.shape[1], bool); cat[:X0.shape[1]] = cat0
    trm = nonu & (fold != f)
    p_out[te] = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(X[trm], y[trm]).predict_proba(X[te])[:, 1]
    print("fold", f, "known-moment share in held-out", round(np.mean(F[te, 3]), 3), flush=True)
for thr in [.4, .45, .5]:
    tr.fit.quality(f"+BT priority thr {thr}", tr.select(c, p_out, thr))
np.save(tr.tl.OUT / "rerank_p_bt.npy", p_out)
