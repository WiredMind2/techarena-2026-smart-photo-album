"""Representativeness: within-story AUC of centrality features (bge-small embeddings, true stories)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl")
E = np.load(ROOT / "eval_out/embed_bge_small_40albums.npy").astype(np.float64)
E /= np.linalg.norm(E, axis=1, keepdims=True)
d = d.reset_index(drop=True)
feat = {k: np.full(len(d), np.nan) for k in ["cos_story", "cos_story_beats", "cos_album", "cos_type", "cos_scene", "uniq_story"]}
# type centroids from ALL albums (diagnostic only)
type_c = {t: E[(d.true_story != "Noise").to_numpy() & (d.story_type == t).to_numpy()].mean(0) for t in d.story_type.unique() if t != "-"}
for (a, s), g in d[d.true_story != "Noise"].groupby(["album", "true_story"]):
    idx = g.index.to_numpy()
    X = E[idx]
    tot = X.sum(0)
    loo = (tot[None, :] - X) / max(1, len(idx) - 1)
    feat["cos_story"][idx] = (X * loo).sum(1) / np.linalg.norm(loo, axis=1).clip(1e-9)
    # beat-weighted centroid: each scene counts once
    sc = g.g.to_numpy()
    beats = np.stack([X[sc == b].mean(0) for b in np.unique(sc)])
    bc = beats.mean(0)
    feat["cos_story_beats"][idx] = X @ (bc / np.linalg.norm(bc))
    t = g.story_type.iloc[0]
    tc = type_c[t]
    feat["cos_type"][idx] = X @ (tc / np.linalg.norm(tc))
    # uniqueness: max similarity to any OTHER beat's rows (low = distinctive)
    sims = X @ X.T
    same = sc[:, None] == sc[None, :]
    sims[same] = -1
    feat["uniq_story"][idx] = sims.max(1)
for a, g in d.groupby("album"):
    idx = g.index.to_numpy(); m = E[idx].mean(0)
    feat["cos_album"][idx] = E[idx] @ (m / np.linalg.norm(m))
for gname, g in d[d.true_story != "Noise"].groupby("g"):
    idx = g.index.to_numpy(); m = E[idx].mean(0)
    feat["cos_scene"][idx] = E[idx] @ (m / np.linalg.norm(m))
for k, v in feat.items():
    d[k] = v


def within(col, unit="row"):
    num = den = 0.0
    z = d[d.true_story != "Noise"]
    if unit == "beat":   # beat-level: best row per beat, key beat vs non-key beat
        z = z.groupby("g").agg(**{col: (col, "max"), "key": ("key", "any"), "album": ("album", "first"), "true_story": ("true_story", "first")}).reset_index()
    for _, g in z.groupby(["album", "true_story"]):
        pos = g.loc[g.key, col].to_numpy(); neg = g.loc[~g.key, col].to_numpy()
        if len(pos) and len(neg):
            cmp = pos[:, None] - neg[None, :]
            num += (cmp > 0).sum() + .5 * (cmp == 0).sum(); den += cmp.size
    return round(num / den, 3)


for k in feat:
    print(k, "row", within(k), "beat", within(k, "beat"))
