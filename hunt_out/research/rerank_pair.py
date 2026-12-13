"""Pairwise re-ranker: HGB on (x_i, x_j, x_i - x_j) for candidate pairs inside a story, label = i is the key.
Score = mean win probability against the story's other candidates (both orders averaged -> antisymmetric).
Selection as shipped (top 3 + threshold for big stories, top-goal otherwise) on a calibrated score."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import train_rerank as tr

d = tr.d
c = tr.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool)
fold = c.fold.to_numpy()
sid = c.sid.to_numpy()
NUM = X0[:, :-2]; TT = X0[:, -2:]          # numeric features | (type, tag) categoricals
groups = pd.Series(np.arange(len(c))).groupby(sid).apply(lambda s: s.to_numpy()).to_dict()


def pair_matrix(i, j):
    return np.hstack([NUM[i], NUM[j], NUM[i] - NUM[j], TT[i, :1], TT[i, 1:], TT[j, 1:]])


ncat = NUM.shape[1] * 3
cat = np.zeros(ncat + 3, bool); cat[ncat:] = True


def train_pairs(mask, rng):
    I, J = [], []
    for s, idx in groups.items():
        idx = idx[mask[idx]]
        if len(idx) < 2:
            continue
        pos = idx[y[idx]]; neg = idx[~y[idx]]
        for a in pos:
            for b in neg:
                I.append(a); J.append(b)
    I = np.array(I); J = np.array(J)
    # both orders so the model learns an antisymmetric preference
    Xp = np.vstack([pair_matrix(I, J), pair_matrix(J, I)])
    yp = np.r_[np.ones(len(I)), np.zeros(len(I))]
    return Xp, yp


def score(model, idx_set):
    out = np.full(len(c), np.nan)
    for s, idx in groups.items():
        idx = idx[idx_set[idx]]
        if len(idx) == 0:
            continue
        if len(idx) == 1:
            out[idx] = 1.0; continue
        a, b = np.meshgrid(idx, idx, indexing="ij")
        m = a != b
        A, Bv = a[m], b[m]
        p = model.predict_proba(pair_matrix(A, Bv))[:, 1]
        q = model.predict_proba(pair_matrix(Bv, A))[:, 1]
        w = (p + (1 - q)) / 2
        out[idx] = pd.Series(w).groupby(A).mean().reindex(idx).to_numpy()
    return out


rng = np.random.default_rng(0)
S = np.full(len(c), np.nan)
for f in range(5):
    trm = nonu & (fold != f)
    Xp, yp = train_pairs(trm, rng)
    m = HistGradientBoostingClassifier(categorical_features=cat, max_iter=200, max_leaf_nodes=15, learning_rate=.08,
                                       l2_regularization=2, random_state=1, early_stopping=False).fit(Xp, yp)
    S[fold == f] = score(m, fold == f)[fold == f]
    print("fold", f, "pairs", len(yp), flush=True)
np.save(tr.tl.OUT / "rerank_p_pair.npy", S)
# the pairwise score is a win rate, not a probability: map to a probability scale per story for the threshold rule
for thr in [.5, .6, .7, .8]:
    tr.fit.quality(f"pairwise win-rate thr {thr}", tr.select(c, S, thr))
p_point = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
r_pair = pd.Series(S).groupby(sid).rank(ascending=False).to_numpy()
# keep the pointwise probability for the big-story threshold, but order by pairwise rank inside the story
blend = p_point.copy()
for wgt in [.5, 1.0]:
    z = pd.Series(S).groupby(sid).transform(lambda v: (v - v.mean()) / (v.std() + 1e-9)).to_numpy()
    zp = pd.Series(p_point).groupby(sid).transform(lambda v: (v - v.mean()) / (v.std() + 1e-9)).to_numpy()
    sc = 1 / (1 + np.exp(-(zp + wgt * z)))
    tr.fit.quality(f"pointwise z + {wgt} pairwise z thr .7", tr.select(c, sc, .7))
