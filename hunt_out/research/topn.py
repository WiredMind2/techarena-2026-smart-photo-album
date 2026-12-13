"""Generator-style selection: per predicted story take the top N = round(n/10) ROWS by score, then keep the
best row per subject (no backfill). Compared with the shipped dedupe-then-quota rule, same row scores.
Row score: CV-refit integer weights (cv_heur_w.pkl, fold-held-out) + later bonus."""
from div import *

ws = pickle.load(open(OUT / "cv_heur_w.pkl", "rb"))
gp = groups(d, False)
later = (d.groupby(gp).cumcount().to_numpy() > 0)
fold = d.fold.to_numpy()
S = np.zeros(len(d))
for f in range(5):
    S[fold == f] = (A @ np.round(ws[f] / 1.07) + .5 * later)[fold == f]
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
d["pgrp"] = gp
quality("shipped rule (dedupe scene+title, quota pk), CV weights", predict(S, gp))


def topn(score, unit, tie_late=True, nmode="round", fams=("template",)):
    t = d[["album", "pred_story", "idx", "fam", "pk", unit]].assign(P=score)
    t = t[t.pred_story != "Noise"]
    t["n"] = t.groupby(["album", "pred_story"]).idx.transform("size")
    t["N"] = np.clip(np.round(t.n / 10), 1, 15) if nmode == "round" else t.pk
    t = t.sort_values(["album", "pred_story", "P", "idx"], ascending=[True, True, False, not tie_late])
    t["rk"] = t.groupby(["album", "pred_story"]).cumcount()
    top = t[t.rk < t.N].drop_duplicates(["album", "pred_story", unit])
    new = d.index.isin(top.index)
    old = predict(S, gp)
    use = d.fam.isin(fams).to_numpy()
    return np.where(use, new, old)


for unit in ["base", "title", "pgrp"]:
    for tie_late in [True, False]:
        for nmode in ["round", "pk"]:
            quality(f"top-N then dedupe by {unit:5} tie_late={tie_late} N={nmode}", topn(S, unit, tie_late, nmode))
