"""How separable are keys with the current candidate features if overfitting is allowed? In-sample fits of HGBs of
growing capacity on ALL candidates, evaluated on the same candidates (upper bound of the feature set)."""
import sys
from pathlib import Path
import numpy as np
HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr
from sklearn.ensemble import HistGradientBoostingClassifier
c = tr.collect(); X = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool)
cat = np.zeros(X.shape[1], bool); cat[-2:] = True
for it, leaves in [(150, 15), (600, 63), (2000, 255)]:
    m = HistGradientBoostingClassifier(categorical_features=cat, max_iter=it, max_leaf_nodes=leaves, learning_rate=.1,
                                       l2_regularization=0, min_samples_leaf=2, random_state=1, early_stopping=False).fit(X[nonu], y[nonu])
    p = m.predict_proba(X)[:, 1]
    tr.fit.quality(f"IN-SAMPLE HGB iter {it} leaves {leaves}", tr.select(c, p, .45))
