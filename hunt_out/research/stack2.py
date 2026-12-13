"""Two-stage stacking: stage-1 = the shipped re-ranker (nested OOF); stage-2 sees story-relative features of
stage-1 scores (rank, gap to the goal-th score, max same-tag score above it, ...)."""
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
cat = np.zeros(X0.shape[1], bool); cat[-2:] = True
tag = X0[:, -1]


def stage1(train_mask, apply_mask):
    m = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(X0[train_mask], y[train_mask])
    return m.predict_proba(X0[apply_mask])[:, 1]


def rel_feats(p):
    t = pd.DataFrame({"sid": c.sid.to_numpy(), "p": p, "goal": c.goal.to_numpy(), "tag": tag})
    g = t.groupby("sid").p
    t["rank"] = g.rank(ascending=False, method="first")
    t["n"] = g.transform("size")
    srt = t.sort_values(["sid", "p"], ascending=[True, False])
    srt["pos"] = srt.groupby("sid").cumcount()
    kth = srt[srt.pos == (srt.goal.clip(upper=srt.n) - 1)].set_index("sid").p
    k1 = srt[srt.pos == srt.goal.clip(upper=srt.n - 1)].set_index("sid").p  # first one outside the quota
    t["gap_kth"] = t.p - t.sid.map(kth)
    t["gap_k1"] = t.p - t.sid.map(k1).fillna(0)
    t["pmax"] = g.transform("max"); t["psum"] = g.transform("sum")
    t["rank_rel"] = t["rank"] - t.goal
    # best same-tag score elsewhere in the story, and how many same-tag candidates rank above
    t["same_tag_above"] = t.sort_values("p", ascending=False).groupby(["sid", "tag"]).cumcount().reindex(t.index)
    t["same_tag_max_other"] = t.groupby(["sid", "tag"]).p.transform(lambda s: s.max() if len(s) > 1 else 0)
    return t[["p", "rank", "gap_kth", "gap_k1", "pmax", "psum", "rank_rel", "same_tag_above", "same_tag_max_other"]].to_numpy(float)


p2 = np.full(len(c), np.nan); p1_out = np.full(len(c), np.nan)
for f in range(5):
    p1 = np.full(len(c), np.nan)
    p1[fold == f] = stage1(nonu & (fold != f), fold == f)
    for g in range(5):
        if g != f:
            p1[fold == g] = stage1(nonu & (fold != f) & (fold != g), fold == g)
    p1_out[fold == f] = p1[fold == f]
    R = rel_feats(p1)
    X = np.hstack([X0, R])
    cat2 = np.zeros(X.shape[1], bool); cat2[:X0.shape[1]] = cat
    trm = nonu & (fold != f); te = fold == f
    m = HistGradientBoostingClassifier(categorical_features=cat2, **tr.KW).fit(X[trm], y[trm])
    p2[te] = m.predict_proba(X[te])[:, 1]
    print("fold", f, flush=True)
for thr in [.4, .45, .5]:
    tr.fit.quality(f"stage-1 (this run) thr {thr}", tr.select(c, p1_out, thr))
    tr.fit.quality(f"stage-2 stacked thr {thr}", tr.select(c, p2, thr))
np.save(tr.tl.OUT / "rerank_p_stack.npy", p2)
