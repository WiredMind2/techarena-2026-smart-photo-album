"""Sequential structure of key moments inside stories: P(key | previous moment key) vs P(key | previous not key),
lag 1 and lag 2, compared with a within-story shuffle (same k)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
t = d[d.true_story != "Noise"]
rng = np.random.default_rng(0)
for fam, ft in t.groupby("fam"):
    seqs = [g.groupby("g", sort=False).key.any().to_numpy() for _, g in ft.groupby(["album", "true_story"], sort=False)]
    for lag in [1, 2, 3]:
        real = np.array([[s[i - lag], s[i]] for s in seqs for i in range(lag, len(s))])
        shuf = []
        for _ in range(20):
            for s in seqs:
                s2 = rng.permutation(s)
                shuf.extend([[s2[i - lag], s2[i]] for i in range(lag, len(s2))])
        shuf = np.array(shuf)
        pr = (real[real[:, 0] == 1, 1].mean(), real[real[:, 0] == 0, 1].mean())
        ps = (shuf[shuf[:, 0] == 1, 1].mean(), shuf[shuf[:, 0] == 0, 1].mean())
        print(f"{fam:8} lag {lag}: P(K|prev K)={pr[0]:.3f} P(K|prev -)={pr[1]:.3f} | shuffled {ps[0]:.3f} / {ps[1]:.3f}")
