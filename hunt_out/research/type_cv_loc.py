"""Type model with location / label tokens appended to the pooled story text (OOF, predicted stories).

Arms (all class_weight='balanced', flattened text, the shipped word+char recipe):
  text            : captions only (= the candidate in submission_type.zip, 95.95 album-mean)
  text+loc        : + POI_cat / AOI_cat / Labels tokens per photo
  text+loc+poi    : + POI name tokens too
Metric: album-mean row type accuracy (official form).
"""
from pathlib import Path
import sys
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


def tok(v, prefix):
    return prefix + "_" + "_".join(str(v).lower().split()) if isinstance(v, str) and v.strip() else ""


def photo_text(r, arm):
    t = sp.caption_feature_text(r.Caption)
    if arm in ("text+loc", "text+loc+poi"):
        t += " " + " ".join(x for x in [tok(r.POI_cat, "poicat"), tok(r.AOI_cat, "aoicat"), tok(r.Labels, "label")] if x)
    if arm == "text+loc+poi":
        t += " " + tok(r.POI, "poi")
    return t


ARMS = ["text", "text+loc", "text+loc+poi"]
acc = {a: {} for a in ARMS}
for f in range(5):
    tr_names = [a for a in albums if fold_of[a] != f]
    te_names = [a for a in albums if fold_of[a] == f]
    for arm in ARMS:
        texts, ys = [], []
        for a in tr_names:
            df = albums[a]
            for sid, g in df.groupby("story_id", sort=False):
                if sid != "Noise":
                    texts.append(" ".join(photo_text(r, arm) for r in g.itertuples()))
                    ys.append(str(g.story_type.iloc[0]))
        wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=200000)
        X = hstack([wv.fit_transform(texts), cv.fit_transform(texts)]).tocsr()
        m = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced").fit(X, ys)
        for a in te_names:
            df = albums[a]
            r = ref[ref.album == a].set_index("event_id").loc[df.event_id]
            pred_sid = r.story_id.to_numpy()
            pred_type = np.full(len(df), "-", dtype=object)
            sids = [s for s in pd.unique(pred_sid) if s != "Noise"]
            txts = [" ".join(photo_text(rr, arm) for rr in df.iloc[np.flatnonzero(pred_sid == s)].itertuples()) for s in sids]
            if sids:
                P = m.predict(hstack([wv.transform(txts), cv.transform(txts)]).tocsr())
                for s, t in zip(sids, P):
                    pred_type[pred_sid == s] = t
            acc[arm][a] = (pred_type == df.story_type.astype(str).to_numpy()).mean()
    print("fold", f, {arm: round(np.mean([acc[arm][a] for a in te_names]) * 100, 2) for arm in ARMS}, flush=True)
res = pd.DataFrame(acc)
print((res.mean() * 100).round(2).to_string())
print("albums better/worse vs text:", {arm: (int((res[arm] > res.text + 1e-9).sum()), int((res[arm] < res.text - 1e-9).sum())) for arm in ARMS[1:]})
