"""Re-ranker + moment-kind features (nested): is_generic (base title seen in >= 3 OTHER training albums for the
same predicted type), generic-title id (categorical, top 60 in training folds), specific-person flag, kind code."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

d = tr.d
c = tr.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool); fold = c.fold.to_numpy()
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
base = d.title.str.replace(PFX, "", regex=True).str.lower().to_numpy()[c.idx]
ptype = d.pred_type.astype(str).to_numpy()[c.idx]
album = c.sid.str.split("|").str[0].to_numpy()
tag = d.tag.to_numpy()[c.idx]
person = np.isin(tag, ["Human", "Humans"])


def kind_feats(train_mask):
    key = pd.Series([f"{t}||{b}" for t, b in zip(ptype, base)])
    alb = pd.Series(album[train_mask]).groupby(key[train_mask].to_numpy()).nunique()
    generic_keys = set(alb[alb >= 3].index)
    top = pd.Series(base[train_mask]).value_counts()
    vocab = {b: i for i, b in enumerate([b for b in top.index if any(k.endswith("||" + b) for k in generic_keys)][:60])}
    is_gen = key.isin(generic_keys).to_numpy()
    gid = np.array([vocab.get(b, np.nan) if g else np.nan for b, g in zip(base, is_gen)], dtype=float)
    kind = np.where(is_gen, 0, np.where(person, 1, 2)).astype(float)
    return np.column_stack([is_gen.astype(float), gid, (person & ~is_gen).astype(float), kind])


cat0 = np.zeros(X0.shape[1], bool); cat0[-2:] = True
p = np.full(len(c), np.nan)
for f in range(5):
    F = kind_feats(nonu & (fold != f))
    X = np.hstack([X0, F])
    cat = np.r_[cat0, [False, True, False, True]]
    trm = nonu & (fold != f); te = fold == f
    p[te] = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(X[trm], y[trm]).predict_proba(X[te])[:, 1]
    print("fold", f, flush=True)
for thr in [.4, .45, .5]:
    tr.fit.quality(f"re-ranker + kind features thr {thr}", tr.select(c, p, thr))
np.save(tr.tl.OUT / "rerank_p_kind.npy", p)
