"""Moments = base titles merged when one is a word-prefix of the other (same predicted story).
1) how often the OOF re-ranker picks two candidates of the same moment;
2) selection with moment dedupe (skip a candidate whose moment already has a pick; backfill from the next)."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np
import pandas as pd
import train_rerank as tr

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
base = d.title.str.replace(PFX, "", regex=True).str.lower().to_numpy()


def moment_ids(sids, bases, min_words=2):
    """Union-find of word-prefix-related base titles within each story; returns a moment label per row."""
    out = np.empty(len(bases), dtype=object)
    for s in pd.unique(sids):
        idx = np.flatnonzero(sids == s)
        uniq = list(dict.fromkeys(bases[idx]))
        parent = {u: u for u in uniq}

        def find(u):
            while parent[u] != u:
                parent[u] = parent[parent[u]]; u = parent[u]
            return u
        words = {u: u.split() for u in uniq}
        for i, a in enumerate(uniq):
            for b in uniq[i + 1:]:
                wa, wb = words[a], words[b]
                short, long_ = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
                if len(short) >= min_words and long_[:len(short)] == short:
                    parent[find(a)] = find(b)
        for i in idx:
            out[i] = s + "|" + find(bases[i])
    return out


pstory = (d.album + "|" + d.pred_story.astype(str)).to_numpy()
mom = moment_ids(pstory, base)
d["moment"] = mom
c["moment"] = mom[c.idx]
fam = d.fam.to_numpy()[c.idx]
nonu = (~c.unique).to_numpy().astype(bool)

flags = tr.select(c, p, .45)
picked = c[flags[c.idx]]
dup = picked.groupby("moment").size()
print("picked candidates sharing a moment with another pick:", int((dup[dup > 1] - 1).sum()), "of", len(picked))
print("  of which in templated:", int((picked[fam[picked.index] == "template"].groupby("moment").size().pipe(lambda s: (s[s > 1] - 1).sum()))))


def select_moment(p, thr=.45, fams=("template",)):
    t = c.assign(p=np.where(nonu, p, -c.r.to_numpy()), fam=fam).sort_values(["sid", "p"], ascending=[True, False], kind="stable")
    keep = np.zeros(len(t), bool)
    for s, g in t.groupby("sid", sort=False):
        used = set(); q = 0
        use_m = g.fam.iloc[0] in fams
        for j, (pos, r) in enumerate(zip(range(len(g)), g.itertuples())):
            if use_m and r.moment in used:
                continue
            ok = (q < 3 or r.p > thr) if (r.goal >= 4 and nonu[r.Index]) else (q < r.goal)
            if not nonu[r.Index]:
                ok = r.r < r.goal
            if ok:
                keep[t.index.get_loc(r.Index)] = True
                used.add(r.moment)
            q += 1
    return d.index.isin(t.idx[keep])


tr.fit.quality("current", flags)
tr.fit.quality("moment dedupe (templated)", select_moment(p))
tr.fit.quality("moment dedupe (templated+plain)", select_moment(p, fams=("template", "plain")))
