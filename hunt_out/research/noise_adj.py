"""Key rate by adjacency to noise rows, and position of the key inside its beat."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
noise = (d.true_story == "Noise").to_numpy()
same_album_next = d.album.eq(d.album.shift(-1)).to_numpy()
same_album_prev = d.album.eq(d.album.shift(1)).to_numpy()
nxt = np.r_[noise[1:], False] & same_album_next
prv = np.r_[False, noise[:-1]] & same_album_prev
z = d[~noise].copy()
z["next_noise"] = nxt[~noise]; z["prev_noise"] = prv[~noise]
print("key rate overall", round(z.key.mean(), 4))
print(z.groupby(["fam", "next_noise"]).key.agg(["size", "mean"]).round(4))
print(z.groupby(["fam", "prev_noise"]).key.agg(["size", "mean"]).round(4))
# within-story: noise rows inside story span (between first and last row of the story)
span_noise = []
for (a, s), g in d[~noise].groupby(["album", "true_story"]):
    lo, hi = g.index.min(), g.index.max()
    inside = d.loc[lo:hi]
    span_noise.append({"album": a, "sid": s, "n": len(g), "k": int(g.key.sum()), "noise_inside": int((inside.true_story == "Noise").sum())})
S = pd.DataFrame(span_noise)
print("stories with noise inside", round((S.noise_inside > 0).mean(), 3), "corr(k, noise_inside)", round(S.k.corr(S.noise_inside), 3),
      "corr(n, noise_inside)", round(S.n.corr(S.noise_inside), 3))
print(S.groupby("noise_inside").k.agg(["size", "mean"]).head(8))
# position of key inside its beat (g = true scene groups)
k = d[d.key & ~noise]
pos = pd.DataFrame({"fam": k.fam, "i": k.i, "m": k.m, "last": k.j == 0, "first": k.i == 0})
print("key is last in its scene:", pos.groupby("fam")["last"].mean().round(3).to_dict(), "first:", pos.groupby("fam")["first"].mean().round(3).to_dict())
print("multi-row scenes only, key last:", pos[pos.m > 1].groupby("fam")["last"].mean().round(3).to_dict())
