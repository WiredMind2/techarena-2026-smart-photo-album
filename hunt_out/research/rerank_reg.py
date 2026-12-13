"""Re-ranker regularization / model-class sweep (OOF by album fold, same features)."""
import sys
from pathlib import Path
import numpy as np
HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
c = tr.collect(); X = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool); fold = c.fold.to_numpy()
cat = np.zeros(X.shape[1], bool); cat[-2:] = True
Xf = np.nan_to_num(X, nan=-1)
def run(name, make, data):
    p = np.full(len(c), np.nan)
    for f in range(5):
        trm = nonu & (fold != f); te = fold == f
        p[te] = make().fit(data[trm], y[trm]).predict_proba(data[te])[:, 1]
    tr.fit.quality(name, tr.select(c, p, .45))
run("HGB shipped (150, 15 leaves, l2=2)", lambda: HistGradientBoostingClassifier(categorical_features=cat, **tr.KW), X)
run("HGB small (100, 7 leaves, l2=10, min_leaf 40)", lambda: HistGradientBoostingClassifier(categorical_features=cat, max_iter=100, max_leaf_nodes=7, l2_regularization=10, min_samples_leaf=40, learning_rate=.08, random_state=1, early_stopping=False), X)
run("HGB larger (400, 31 leaves, lr .03)", lambda: HistGradientBoostingClassifier(categorical_features=cat, max_iter=400, max_leaf_nodes=31, l2_regularization=2, learning_rate=.03, random_state=1, early_stopping=False), X)
ct = ColumnTransformer([("num", StandardScaler(), np.flatnonzero(~cat)), ("cat", OneHotEncoder(handle_unknown="ignore"), np.flatnonzero(cat))])
run("logistic regression (scaled + one-hot)", lambda: make_pipeline(ct, LogisticRegression(C=.3, max_iter=3000)), Xf)
