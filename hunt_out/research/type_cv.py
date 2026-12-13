"""OOF story-type scores on the held-out albums' PREDICTED stories; test class-balance corrections.

Type model = the shipped recipe (word 1-2gram + char_wb 3-5 TF-IDF, LR C=4) trained on true stories.
Metric = row-level type accuracy over all rows (Noise rows count as correct when both are Noise).
"""
import sys
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import solution_pipeline as sp

ref = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])
albums = {p.stem: pd.read_csv(p, sep="\t") for p in sorted((ROOT / "train").glob("*.txt"))}
fold_of = ref.groupby("album").fold.first().to_dict()


def pooled_true(names):
    texts, ys = [], []
    for a in names:
        df = albums[a]
        for sid, g in df.groupby("story_id", sort=False):
            if sid == "Noise":
                continue
            texts.append(" ".join(sp.caption_feature_text(v) for v in g.Caption))
            ys.append(str(g.story_type.iloc[0]))
    return texts, ys


rows = []  # per predicted story: album, sid, n, true row types, decision scores
OUT = {}
for f in range(5):
    tr = [a for a in albums if fold_of[a] != f]
    te = [a for a in albums if fold_of[a] == f]
    texts, ys = pooled_true(tr)
    wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=200000)
    X = hstack([wv.fit_transform(texts), cv.fit_transform(texts)]).tocsr()
    models = {"plain": LogisticRegression(max_iter=2000, C=4.0).fit(X, ys),
              "balanced": LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced").fit(X, ys)}
    prior = pd.Series(ys).value_counts(normalize=True)
    for a in te:
        df = albums[a]; r = ref[ref.album == a].set_index("event_id").loc[df.event_id]
        pred_sid = r.story_id.to_numpy()
        for sid in pd.unique(pred_sid):
            if sid == "Noise":
                continue
            idx = np.flatnonzero(pred_sid == sid)
            txt = " ".join(sp.caption_feature_text(v) for v in df.Caption.iloc[idx])
            Z = hstack([wv.transform([txt]), cv.transform([txt])]).tocsr()
            raw = " ".join(sp._safe_str(v) for v in df.Caption.iloc[idx])
            Zr = hstack([wv.transform([raw]), cv.transform([raw])]).tocsr()
            rec = {"album": a, "fold": f, "sid": sid, "truth": df.story_type.iloc[idx].astype(str).tolist(),
                   "shipped": r.story_type.iloc[idx[0]]}
            for k, m in models.items():
                rec[k] = dict(zip(m.classes_, m.predict_log_proba(Z)[0]))
                rec[k + "_raw"] = dict(zip(m.classes_, m.predict_log_proba(Zr)[0]))
            rec["logprior"] = np.log(prior).to_dict()
            rows.append(rec)
    print("fold", f, "done", flush=True)
pickle.dump(rows, open(ROOT / "eval_out/choice/type_cv.pkl", "wb"))

total = sum(len(df) for df in albums.values())
noise_ok = sum(int(((albums[a].story_type.astype(str) == "-") & (ref[ref.album == a].set_index("event_id").loc[albums[a].event_id].story_id.to_numpy() == "Noise")).sum()) for a in albums)


def acc(choose, sel=lambda r: True):
    ok = noise_ok
    for r in rows:
        if sel(r):
            p = choose(r)
            ok += sum(t == p for t in r["truth"])
    return ok / total


print("shipped labels", round(acc(lambda r: r["shipped"]), 4))
print("refit plain", round(acc(lambda r: max(r["plain"], key=r["plain"].get)), 4))
print("balanced", round(acc(lambda r: max(r["balanced"], key=r["balanced"].get)), 4))
for a_ in [.1, .2, .3, .5, .7, 1.0]:
    ch = lambda r: max(r["plain"], key=lambda c: r["plain"][c] - a_ * r["logprior"].get(c, 0))
    print("prior tilt", a_, round(acc(ch), 4))
