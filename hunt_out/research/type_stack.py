"""Stack the OOF balanced text-model class scores with story-level location / label context.
Level-2 model trained on the other folds' OOF rows (album folds). Metric: album-mean row accuracy (official)."""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
rows = pickle.load(open(ROOT / "eval_out/choice/type_cv.pkl", "rb"))
ref = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])
albums = {p.stem: pd.read_csv(p, sep="\t") for p in sorted((ROOT / "train").glob("*.txt"))}
classes = sorted(rows[0]["balanced"].keys())
# story-level context for every predicted story
ctx = []
for r in rows:
    df = albums[r["album"]]
    q = ref[ref.album == r["album"]].set_index("event_id").loc[df.event_id]
    m = (q.story_id.astype(str) == r["sid"]).to_numpy()
    g = df[m]
    ctx.append({"poicat": g.POI_cat.value_counts().index[0], "aoicat": g.AOI_cat.value_counts().index[0],
                "labels": g.Labels.value_counts(normalize=True).to_dict(), "n": len(g)})
poicats = pd.Series([c["poicat"] for c in ctx]).value_counts()
aoicats = pd.Series([c["aoicat"] for c in ctx]).value_counts()
labels = sorted({k for c in ctx for k in c["labels"]})
P = poicats[poicats >= 5].index.tolist(); A = aoicats[aoicats >= 5].index.tolist()
X = []
for r, c in zip(rows, ctx):
    lp = [r["balanced"][k] for k in classes]
    X.append(lp + [float(c["poicat"] == v) for v in P] + [float(c["aoicat"] == v) for v in A] + [c["labels"].get(l, 0.0) for l in labels] + [np.log(c["n"])])
X = np.array(X)
y = np.array([pd.Series(r["truth"]).value_counts().index[0] for r in rows])
fold = np.array([r["fold"] for r in rows])
base_pred = np.array([max(r["balanced"], key=r["balanced"].get) for r in rows])
total = {a: len(df) for a, df in albums.items()}
noise_ok = {}
for a, df in albums.items():
    q = ref[ref.album == a].set_index("event_id").loc[df.event_id]
    noise_ok[a] = int(((df.story_type.astype(str) == "-").to_numpy() & (q.story_id.to_numpy() == "Noise")).sum())


def album_acc(pred):
    ok = dict(noise_ok)
    for r, p in zip(rows, pred):
        ok[r["album"]] += sum(t == p for t in r["truth"])
    return np.mean([ok[a] / total[a] for a in albums]) * 100


print("balanced text model:", round(album_acc(base_pred), 2))
for name, mk in [("LR C=1", lambda: LogisticRegression(C=1.0, max_iter=3000)), ("LR C=.2", lambda: LogisticRegression(C=.2, max_iter=3000)),
                 ("HGB", lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=.05, max_leaf_nodes=15, random_state=0))]:
    pred = base_pred.copy()
    for f in range(5):
        tr = fold != f
        w = np.array([1.0 / np.sum(y[tr] == v) for v in y[tr]])  # balanced
        m = mk()
        try:
            m.fit(X[tr], y[tr], sample_weight=w * len(w) / w.sum())
        except TypeError:
            m.fit(X[tr], y[tr])
        pred[fold == f] = m.predict(X[fold == f])
    print(name, round(album_acc(pred), 2))
