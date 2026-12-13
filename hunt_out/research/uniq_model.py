"""Unique-title albums: burst-level LR (log size, Labels, tag, relative order) trained on one unique album, tested on
the other (leave-one-album-out). Bursts = runs inside a predicted story whose Gap_from_prev unit is seconds.
Within a burst the first shot is picked (or by position prior). Quota = pk. Compared with the shipped integer rank
and the candidate-6 rule."""
from div import *
from sklearn.linear_model import LogisticRegression

U = d.album.isin(["bologna", "krakow"]).to_numpy()
st = d.pred_story
unit = d.Gap_from_prev.astype(str).str[-1]
newb = (unit != "s") | st.ne(st.shift()) | d.album.ne(d.album.shift())
d["ub"] = newb.cumsum()
d["upos"] = d.groupby("ub").cumcount()
d["usize"] = d.groupby("ub").idx.transform("size")
labs = ["portrait", "gathering", "performance", "activity", "art", "sports", "scenery", "food", "architecture", "document", "daily_life"]
tags = ["Human", "Humans", "Goods", "Scenery", "Food", "Architecture", "Document", "Landmark"]
Bf = d[U & (d.pred_story != "Noise")].groupby("ub").agg(album=("album", "first"), sid=("pred_story", "first"), key=("key", "any"),
                                                        size=("idx", "size"), lab=("Labels", "first"), tag=("tag", "first"), first=("idx", "min"))
Bf = Bf.sort_values("first")
Bf["order"] = Bf.groupby(["album", "sid"]).cumcount() / Bf.groupby(["album", "sid"]).sid.transform("size")


def feats(B):
    X = [np.log(B["size"]), B.order, B.order ** 2]
    X += [(B.lab == l).astype(float) for l in labs] + [(B.tag == t).astype(float) for t in tags]
    return np.column_stack(X)


def select(B, score):
    """Top-quota bursts per predicted story (quota pk), first shot of each burst."""
    flags = np.zeros(len(d), bool)
    q = d.groupby(["album", "pred_story"]).pk.first()
    for (a, s), g in B.assign(score=score).groupby(["album", "sid"]):
        k = int(q.get((a, s), 1))
        for b in g.sort_values("score", ascending=False).index[:k]:
            flags[d.index[(d.ub == b) & (d.upos == 0)]] = True
    return flags


def report(name, uflags):
    y = dice(d, uflags)
    print(f"{name:42} bologna {y['bologna']:.1f} krakow {y['krakow']:.1f} mean {y[['bologna', 'krakow']].mean():.2f}")


score = np.zeros(len(Bf))
for test in ["bologna", "krakow"]:
    tr = (Bf.album != test).to_numpy(); te = ~tr
    m = LogisticRegression(C=1.0, max_iter=2000).fit(feats(Bf[tr]), Bf.key[tr])
    score[te] = m.decision_function(feats(Bf[te]))
report("burst LR (leave-one-album-out)", select(Bf, score))
report("burst size only", select(Bf, np.log(Bf["size"]).to_numpy()))
report("size + people", select(Bf, (np.log(Bf["size"]) + 1.5 * Bf.tag.isin(["Human", "Humans"])).to_numpy()))

# oracle: TRUE stories and TRUE counts, same burst scoring
st2 = d.true_story
newb2 = (unit != "s") | st2.ne(st2.shift()) | d.album.ne(d.album.shift())
d["ub2"] = newb2.cumsum(); d["upos2"] = d.groupby("ub2").cumcount()
B2 = d[U & (d.true_story != "Noise")].groupby("ub2").agg(album=("album", "first"), sid=("true_story", "first"), key=("key", "any"),
                                                         size=("idx", "size"), lab=("Labels", "first"), tag=("tag", "first"), first=("idx", "min")).sort_values("first")
B2["order"] = B2.groupby(["album", "sid"]).cumcount() / B2.groupby(["album", "sid"]).sid.transform("size")
sc2 = np.zeros(len(B2))
for test in ["bologna", "krakow"]:
    tr = (B2.album != test).to_numpy(); te = ~tr
    m = LogisticRegression(C=1.0, max_iter=2000).fit(feats(B2[tr]), B2.key[tr])
    sc2[te] = m.decision_function(feats(B2[te]))
flags = np.zeros(len(d), bool)
kk = d.groupby(["album", "true_story"]).key.sum()
for (a, s), g in B2.assign(score=sc2).groupby(["album", "sid"]):
    for b in g.sort_values("score", ascending=False).index[:int(kk[(a, s)])]:
        flags[d.index[(d.ub2 == b) & (d.upos2 == 0)]] = True
report("ORACLE true stories + true k, burst LR", flags)
# within-burst oracle: right bursts, first shot
fl2 = np.zeros(len(d), bool)
for b in B2[B2.key].index:
    fl2[d.index[(d.ub2 == b) & (d.upos2 == 0)]] = True
report("ORACLE right bursts, first shot", fl2)

w = np.round(np.load(OUT / "coefboth.npy") / 1.07)
S0 = A @ w
DEF = r"blur|tilt|eyes? (?:half )?closed|out of focus|cut off|cropped|thumb|finger|overexpos|underexpos|too dark|grain|motion|half out|soft focus|lens flare|smudge|obscur|covers?|shaky|squint"
defect = d.title.str.lower().str.contains(DEF) | d.gist.str.lower().str.contains(DEF)
for name, sc in [("integer score", S0), ("integer - 5*defect", S0 - 5 * defect.to_numpy()), ("first non-defect", -defect.to_numpy().astype(float))]:
    fl = np.zeros(len(d), bool)
    for b in B2[B2.key].index:
        rows = d.index[d.ub2 == b]
        order = sorted(rows, key=lambda i: (-sc[i], i))
        fl[order[0]] = True
    report(f"ORACLE right bursts, best by {name}", fl)
