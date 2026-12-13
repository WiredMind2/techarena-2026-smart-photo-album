"""Top-N + dedupe with a per-shot score = out-of-fold clause tier (templated albums only)."""
from div import *

ENT = re.compile(r"<(\w+?)\d+>[^<]*</\1\d+>")
norm = d.gist.str.lower().map(lambda g: ENT.sub(lambda m: "<" + m.group(1) + ">", g)).str.rstrip(". ")
d["clause"] = norm.str.rsplit(", ", n=1).str[-1]
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
gp = groups(d, False)
d["pgrp"] = gp
later = (d.groupby(gp).cumcount().to_numpy() > 0)
fold = d.fold.to_numpy()
ws = pickle.load(open(OUT / "cv_heur_w.pkl", "rb"))
S = np.zeros(len(d))
for f in range(5):
    S[fold == f] = (A @ np.round(ws[f] / 1.07) + .5 * later)[fold == f]
base_flags = predict(S, gp)
quality("shipped rule, CV weights", base_flags)
tmpl = (d.fam == "template").to_numpy()
ok = (d.true_story != "Noise").to_numpy() & tmpl
T = np.zeros(len(d))
for f in range(5):
    tr = ok & (fold != f)
    tab = pd.DataFrame({"c": d.clause.to_numpy()[tr], "y": d.key.to_numpy()[tr]}).groupby("c").y.agg(["sum", "count"])
    prior = d.key.to_numpy()[tr].mean()
    rate = (tab["sum"] + 5 * prior) / (tab["count"] + 5)
    T[fold == f] = d.clause[fold == f].map(rate).fillna(prior).to_numpy()


def topn(score, unit, tie_late, extra=None):
    t = d[["album", "pred_story", "idx", unit]].assign(P=score)
    t = t[t.pred_story != "Noise"]
    t["N"] = np.clip(np.round(t.groupby(["album", "pred_story"]).idx.transform("size") / 10), 1, 15)
    t = t.sort_values(["album", "pred_story", "P", "idx"], ascending=[True, True, False, not tie_late])
    t["rk"] = t.groupby(["album", "pred_story"]).cumcount()
    top = t[t.rk < t.N].drop_duplicates(["album", "pred_story", unit])
    return np.where(tmpl, d.index.isin(top.index), base_flags)


for unit in ["base", "title", "pgrp"]:
    for tie_late in [True, False]:
        quality(f"tier only   unit={unit:5} late={tie_late}", topn(T, unit, tie_late))
        quality(f"tier+.01*S  unit={unit:5} late={tie_late}", topn(T + .01 * S, unit, tie_late))
        quality(f"tier+.03*S  unit={unit:5} late={tie_late}", topn(T + .03 * S, unit, tie_late))
