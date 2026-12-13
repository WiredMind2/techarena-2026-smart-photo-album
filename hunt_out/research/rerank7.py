"""Re-ranker + new candidate features (all available at serving):
  - predicted-noise adjacency of the candidate row (next / previous row predicted Noise)
  - clause tiers: out-of-fold key rate of each gist clause (entity spans normalized), for the candidate's
    last clause / min / max, and the best last-clause tier anywhere in the candidate's scene
  - subject repetition: how many earlier scenes in the story share the candidate's base title / entity
"""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import train_rerank as tr

d = tr.d
c = tr.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool)
fold_c = c.fold.to_numpy(); fold_d = d.fold.to_numpy()

# --- noise adjacency on predicted stories
pn = (d.pred_story == "Noise").to_numpy()
same_next = d.album.eq(d.album.shift(-1)).to_numpy(); same_prev = d.album.eq(d.album.shift(1)).to_numpy()
next_noise = np.r_[pn[1:], False] & same_next
prev_noise = np.r_[False, pn[:-1]] & same_prev

# --- clauses
ENT = re.compile(r"<(\w+?)\d+>[^<]*</\1\d+>")
norm = d.gist.str.lower().map(lambda g: ENT.sub(lambda m: "<" + m.group(1) + ">", g)).str.rstrip(". ")
parts = norm.str.split(", ")
last = parts.str[-1].to_numpy()
key_d = d.key.to_numpy()
ok_d = (d.pred_story != "Noise").to_numpy() & (d.fam != "unique").to_numpy()


def rate_table(mask, items):
    s = pd.DataFrame({"c": items[mask], "y": key_d[mask]}).groupby("c").y.agg(["sum", "count"])
    prior = key_d[mask].mean()
    return ((s["sum"] + 10 * prior) / (s["count"] + 10)).to_dict(), prior


def clause_feats(train_mask, apply_idx):
    tab_last, prior = rate_table(train_mask, last)
    exploded = parts.explode()
    rows = exploded.index.to_numpy(); vals = exploded.to_numpy()
    m = np.isin(rows, np.flatnonzero(train_mask))
    s = pd.DataFrame({"c": vals[m], "y": key_d[rows[m]]}).groupby("c").y.agg(["sum", "count"])
    tab_all = ((s["sum"] + 10 * prior) / (s["count"] + 10)).to_dict()
    lr = np.array([tab_last.get(v, prior) for v in last[apply_idx]])
    mn = np.array([min(tab_all.get(v, prior) for v in parts.iloc[i]) for i in apply_idx])
    mx = np.array([max(tab_all.get(v, prior) for v in parts.iloc[i]) for i in apply_idx])
    return lr, mn, mx, tab_last, prior


# scene (pg) of every candidate row and its members
pg = d.pg.to_numpy()
members = pd.Series(np.arange(len(d))).groupby(pg).apply(list).to_dict()

# subject repetition inside the predicted story (in time order of candidates)
base = d.title.str.replace(r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of ", "", regex=True).to_numpy()
ent = d.entity.to_numpy()
rep_base = np.zeros(len(c)); rep_ent = np.zeros(len(c)); tot_base = np.zeros(len(c))
for sid, g in c.groupby("sid"):
    order = g.sort_values("idx")
    seen_b, seen_e = {}, {}
    cnt_b = pd.Series(base[order.idx]).value_counts().to_dict()
    for j, i in zip(order.index, order.idx):
        rep_base[j] = seen_b.get(base[i], 0); rep_ent[j] = seen_e.get(ent[i], 0); tot_base[j] = cnt_b[base[i]]
        seen_b[base[i]] = seen_b.get(base[i], 0) + 1; seen_e[ent[i]] = seen_e.get(ent[i], 0) + 1

static = np.column_stack([next_noise[c.idx], prev_noise[c.idx], rep_base, rep_ent, tot_base])
cat_base = np.zeros(X0.shape[1], bool); cat_base[-2:] = True


def run(use_static, use_clause, name):
    p = np.full(len(c), np.nan)
    for f in range(5):
        feats = [X0]
        if use_static:
            feats.append(static)
        if use_clause:
            # nested: training-fold rows get encodings from inner folds, fold f from the 4 training folds
            cf = np.zeros((len(c), 4))
            for g in range(5):
                tm = ok_d & (fold_d != f) & (fold_d != g) if g != f else ok_d & (fold_d != f)
                app = np.flatnonzero(fold_c == g)
                lr, mn, mx, tab_last, prior = clause_feats(tm, c.idx.to_numpy()[app])
                best_scene = np.array([max(tab_last.get(last[r], prior) for r in members[pg[i]]) for i in c.idx.to_numpy()[app]])
                cf[app] = np.column_stack([lr, mn, mx, best_scene])
            feats.append(cf)
        X = np.hstack(feats)
        cat = np.zeros(X.shape[1], bool); cat[:X0.shape[1]] = cat_base
        trm = nonu & (fold_c != f); te = fold_c == f
        p[te] = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(X[trm], y[trm]).predict_proba(X[te])[:, 1]
    for thr in [.4, .45, .5]:
        tr.fit.quality(f"{name} thr {thr}", tr.select(c, p, thr))
    return p


run(False, False, "base")
run(True, False, "+noise/repeat")
p = run(True, True, "+noise/repeat+clauses")
np.save(tr.tl.OUT / "rerank_p_r7.npy", p)
