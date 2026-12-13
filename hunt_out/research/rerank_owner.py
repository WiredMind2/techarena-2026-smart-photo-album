"""Album-owner feature: descriptor words of the persons in the album's selfie photos (unsupervised, per album);
for each candidate, overlap of its <Human..> span words with the owner profile; plus 'selfie' flag and the share of
the story's person candidates that match the owner. Added to the re-ranker (OOF by album fold)."""
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

d = tr.d
STOP = set("a an the with and in of on her his their at by to its one two three four who is are wearing".split())
SPAN = re.compile(r"<Humans?\d+>([^<]+)</Humans?\d+>")


def span_words(g):
    m = SPAN.search(g)
    if not m:
        return set()
    return {w for w in re.findall(r"[a-z\-]+", m.group(1).lower()) if w not in STOP and len(w) > 2}


words = d.gist.map(span_words)
text = (d.title + " " + d.gist).str.lower()
selfie = text.str.contains("selfie")
owner_overlap = np.zeros(len(d))
for a, g in d.groupby("album"):
    prof = Counter(w for ws, s in zip(words[g.index], selfie[g.index]) if s for w in ws)
    common = {w for w, n in prof.items() if n >= 3 and w not in {"woman", "man", "person", "people", "friends", "group"}}
    for i in g.index:
        ws = words[i]
        owner_overlap[i] = len(ws & common) / max(1, len(common)) if ws else 0.0
c = tr.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool); fold = c.fold.to_numpy()
oo = owner_overlap[c.idx]; sf = selfie.to_numpy()[c.idx].astype(float)
st = pd.DataFrame({"sid": c.sid.to_numpy(), "oo": oo})
F = np.column_stack([oo, sf, st.groupby("sid").oo.rank(ascending=False).to_numpy(), st.groupby("sid").oo.transform("max").to_numpy() - oo])
cat0 = np.zeros(X0.shape[1], bool); cat0[-2:] = True
for name, X, cat in [("base", X0, cat0), ("+ owner features", np.hstack([X0, F]), np.r_[cat0, np.zeros(4, bool)])]:
    p = np.full(len(c), np.nan)
    for f in range(5):
        trm = nonu & (fold != f); te = fold == f
        p[te] = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(X[trm], y[trm]).predict_proba(X[te])[:, 1]
    tr.fit.quality(name, tr.select(c, p, .45))
pm = (d.fam == "plain") & (d.true_story != "Noise") & d.gist.str.contains("<Human")
print("plain person rows: corr(owner_overlap, key) =", round(np.corrcoef(owner_overlap[pm], d.key[pm])[0, 1], 3))
