"""Probe: does ANY held-out album have photo-level near-dups vs train?

Photo-level char_wb TF-IDF cosine (the P0 representation) for each album
vs the rest — answers whether zero burst neighbors on 'athens' is a
plumbing failure or genuine sparsity.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402

paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
print(f"{len(paths)} albums", flush=True)

texts_by_album = {}
for p in paths:
    df = pd.read_csv(p, sep="\t")
    cols = sp.resolve_columns(df)
    raw = df[cols["caption"]].tolist()
    texts_by_album[Path(p).stem] = [
        sp.caption_feature_text(c) if isinstance(c, str) else "" for c in raw]

all_texts, owner = [], []
for stem, texts in texts_by_album.items():
    all_texts.extend(texts)
    owner.extend([stem] * len(texts))
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                      min_df=2, max_features=100000)
X = vec.fit_transform(all_texts)
owner = np.array(owner)
stems = sorted(texts_by_album)
folds = np.array_split(np.arange(len(stems)), 5)
for f, idx in enumerate(folds):
    test = [stems[i] for i in idx]
    test_mask = np.isin(owner, test)
    X_te, X_tr = X[test_mask], X[~test_mask]
    sims_max = np.zeros(X_te.shape[0])
    for s in range(0, X_tr.shape[0], 400):
        block = X_tr[s:s + 400]
        sims = (X_te @ block.T).toarray()
        np.maximum(sims_max, sims.max(axis=1), out=sims_max)
    print(f"fold {f}: photos with a train near-dup (cos>0.9): "
          f"{int((sims_max > 0.9).sum())}/{len(sims_max)}", flush=True)
    pos = 0
    for t in test:
        n_t = int((owner == t).sum())
        seg = slice(pos, pos + n_t)
        pos += n_t
        cov = int((sims_max[seg] > 0.9).sum())
        print(f"    {t}: {cov}/{n_t} photos cos>0.9  "
              f"max={sims_max[seg].max():.3f}", flush=True)
