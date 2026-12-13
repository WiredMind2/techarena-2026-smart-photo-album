"""Evaluate the transformer OOF candidate scores (eval_out/choice/tf_oof.npy) with the research selection:
alone (top-goal), within-story z-blend with the re-ranker, and as an extra re-ranker feature (OOF stacking)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "tf_oof.npy"
d = tr.d
c = tr.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool); fold = c.fold.to_numpy()
s = np.load(tr.tl.OUT / name).astype(float)
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
sid = c.sid.to_numpy()
z = pd.Series(s).groupby(sid).transform(lambda v: (v - v.mean()) / (v.std() + 1e-9)).to_numpy()
zp = pd.Series(np.log(p / (1 - p + 1e-9) + 1e-9)).groupby(sid).transform(lambda v: (v - v.mean()) / (v.std() + 1e-9)).to_numpy()
tr.fit.quality("re-ranker (reference)", tr.select(c, p, .45))
t = c.assign(sc=np.where(nonu, s, -c.r.to_numpy())).sort_values(["sid", "sc"], ascending=[True, False], kind="stable")
q = t.groupby("sid").cumcount().to_numpy()
keep = np.where(nonu[t.index], q < t.goal.to_numpy(), t.r.to_numpy() < t.goal.to_numpy())
tr.fit.quality("transformer alone (top-goal)", d.index.isin(t.idx[keep]))
for wgt in [.3, .6, 1.0]:
    tr.fit.quality(f"z-blend re-ranker + {wgt} transformer", tr.select(c, 1 / (1 + np.exp(-(zp + wgt * z))), .45))
st = pd.Series(s).groupby(sid)
F = np.column_stack([s, st.rank(ascending=False).to_numpy(), (st.transform("max") - s).to_numpy(), z])
X = np.hstack([X0, F]); cat = np.zeros(X.shape[1], bool); cat[X0.shape[1] - 2:X0.shape[1]] = True
pp = np.full(len(c), np.nan)
for f in range(5):
    trm = nonu & (fold != f); te = fold == f
    pp[te] = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(X[trm], y[trm]).predict_proba(X[te])[:, 1]
for thr in [.4, .45, .5]:
    tr.fit.quality(f"re-ranker + transformer feature thr {thr}", tr.select(c, pp, thr))
