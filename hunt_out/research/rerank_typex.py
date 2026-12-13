"""Does the FULL caption JSON (+ Labels, POI_cat) carry key signal beyond title+gist?
Arm A: LR on TF-IDF(title+gist) of candidate rows; Arm B: LR on TF-IDF(full raw JSON + Labels + POI_cat).
Both nested-OOF, added as re-ranker features; also reported alone (top-goal)."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
import train_rerank as tr

d = tr.d
c = tr.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool)
fold = c.fold.to_numpy()
idx = c.idx.to_numpy()
txt_tg = (d.title + " " + d.gist).str.replace(r"</?\w+>", " ", regex=True).to_numpy()[idx]
import re as _re
ptype = d.pred_type.astype(str).str.replace(r"[^A-Za-z]", "", regex=True).to_numpy()[idx]
def crossed(t, ty):
    toks = _re.findall(r"[a-z]{3,}", t.lower())
    return " ".join(toks) + " " + " ".join(ty + "X" + w for w in toks)
raw = np.array([crossed(t, ty) for t, ty in zip(txt_tg, ptype)], dtype=object)
cat0 = np.zeros(X0.shape[1], bool); cat0[-2:] = True


def lr_score(texts, train_mask, apply_mask):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, token_pattern=r"(?u)\b\w[\w'-]+\b")
    Xtr = v.fit_transform(texts[train_mask])
    m = LogisticRegression(C=2.0, max_iter=3000).fit(Xtr, y[train_mask])
    return m.decision_function(v.transform(texts[apply_mask]))


for name, texts in [("type-crossed words", raw)]:
    alone = np.full(len(c), np.nan); p = np.full(len(c), np.nan)
    for f in range(5):
        s = np.full(len(c), np.nan)
        s[fold == f] = lr_score(texts, nonu & (fold != f), fold == f)
        alone[fold == f] = s[fold == f]
        for g in range(5):
            if g != f:
                s[fold == g] = lr_score(texts, nonu & (fold != f) & (fold != g), fold == g)
        st = pd.Series(s).groupby(c.sid.to_numpy())
        X = np.column_stack([X0, s, st.rank(ascending=False).to_numpy(), (st.transform("max") - s).to_numpy()])
        cat = np.zeros(X.shape[1], bool); cat[:X0.shape[1]] = cat0
        trm = nonu & (fold != f); te = fold == f
        p[te] = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(X[trm], y[trm]).predict_proba(X[te])[:, 1]
        print(name, "fold", f, flush=True)
    tr.fit.quality(f"{name} LR alone (top-goal)", tr.select(c, 1 / (1 + np.exp(-alone)), 2.0))
    tr.fit.quality(f"re-ranker + {name} LR score", tr.select(c, p, .45))
