"""Hypothesis: keys = photos nearest the k-means centroids of the story (k = true key count), in some caption
embedding space. Tested on true stories with bge-small embeddings and TF-IDF; Dice vs truth per family."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
E = np.load(ROOT / "eval_out/embed_bge_small_40albums.npy").astype(np.float64)
E /= np.linalg.norm(E, axis=1, keepdims=True)
tf = TfidfVectorizer(sublinear_tf=True, min_df=2).fit_transform((d.title + " " + d.gist.str.replace(r"</?\w+>", " ", regex=True)))
res = {"bge": [], "tfidf": [], "bge_time": []}
ts = np.array([pd.Timestamp(v).value / 1e9 for v in d.timestamp])
for (a, s), g in d[d.true_story != "Noise"].groupby(["album", "true_story"]):
    idx = g.index.to_numpy(); k = int(g.key.sum()); n = len(idx)
    if k == 0 or n <= k:
        continue
    truth = set(idx[g.key.to_numpy()])
    for name in res:
        if name == "bge":
            X = E[idx]
        elif name == "tfidf":
            X = tf[idx].toarray()
        else:
            tt = (ts[idx] - ts[idx].min()) / max(1.0, ts[idx].max() - ts[idx].min())
            X = np.hstack([E[idx], 2 * tt[:, None]])
        km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(X)
        picks = set()
        for cl in range(k):
            members = np.flatnonzero(km.labels_ == cl)
            dist = np.linalg.norm(X[members] - km.cluster_centers_[cl], axis=1)
            picks.add(idx[members[np.argmin(dist)]])
        res[name].append({"fam": g.fam.iloc[0], "tp": len(picks & truth), "k": k})
for name, r in res.items():
    R = pd.DataFrame(r)
    print(name, {f: round(x.tp.sum() / x.k.sum() * 100, 1) for f, x in R.groupby("fam")}, "| random baseline ~", "k/n per story")
