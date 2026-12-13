"""Album-level expected-F1 selection over OOF re-ranker probabilities (optionally calibrated).
For each album: sort candidates by p; pick the prefix m maximizing E[F1] ~ 2*sum(p[:m]) / (m + E[#keys]), with
E[#keys] = sum of story quotas (count model) or sum(p). Variants keep >= 1 key per story."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
nonu = (~c.unique).to_numpy().astype(bool)
fold = c.fold.to_numpy(); y = c.key.to_numpy()
# out-of-fold isotonic calibration of p
pc = np.zeros(len(c))
for f in range(5):
    trm = nonu & (fold != f)
    iso = IsotonicRegression(out_of_bounds="clip").fit(p[trm], y[trm])
    pc[fold == f] = iso.predict(p[fold == f])
c["album"] = c.sid.str.split("|").str[0]
base = tr.select(c, p, .45)
tr.fit.quality("shipped rule", base)


def ef1(prob, expected="quota", min1=True):
    keep = np.zeros(len(c), bool)
    for a, g in c.assign(prob=prob).groupby("album"):
        if not nonu[g.index[0]]:  # unique albums: shipped behaviour
            keep[g.index] = (g.r < g.goal).to_numpy()
            continue
        E = g.groupby("sid").goal.first().sum() if expected == "quota" else g.prob.sum()
        order = g.sort_values("prob", ascending=False)
        forced = set()
        if min1:
            forced = set(order.drop_duplicates("sid").index)
        cs = np.cumsum(order.prob.to_numpy())
        m = np.arange(1, len(order) + 1)
        best_m = int(np.argmax(2 * cs / (m + E))) + 1
        chosen = set(order.index[:best_m]) | forced
        keep[list(chosen)] = True
    return d.index.isin(c.idx[keep])


for name, prob in [("raw p", p), ("calibrated p", pc)]:
    for exp in ["quota", "sum_p"]:
        for m1 in [True, False]:
            tr.fit.quality(f"E[F1] album-level, {name}, E[#keys]={exp}, min1={m1}", ef1(prob, exp, m1))
