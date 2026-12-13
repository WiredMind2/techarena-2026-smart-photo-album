"""Chapter hypothesis: split each true story at its k-1 largest inter-photo gaps into k segments; does every
segment hold exactly one key? Compared with random splits into k segments (same sizes not preserved)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
d["ts"] = [pd.Timestamp(v).value / 1e9 for v in d.timestamp]
rng = np.random.default_rng(0)
res = []
for (a, s), g in d[d.true_story != "Noise"].groupby(["album", "true_story"]):
    k = int(g.key.sum()); n = len(g)
    if k < 2 or n < 2 * k:
        continue
    gaps = np.diff(g.ts.to_numpy())
    keys = g.key.to_numpy()
    for mode in ["largest gaps", "random cuts", "equal rows"]:
        if mode == "largest gaps":
            cuts = np.sort(np.argsort(-gaps)[:k - 1]) + 1
        elif mode == "random cuts":
            cuts = np.sort(rng.choice(np.arange(1, n), k - 1, replace=False))
        else:
            cuts = np.round(np.arange(1, k) * n / k).astype(int)
        segs = np.split(keys, cuts)
        per = np.array([s.sum() for s in segs])
        res.append({"fam": g.fam.iloc[0], "mode": mode, "exact_one_all": bool((per == 1).all()), "share_segments_one": (per == 1).mean(), "k": k})
R = pd.DataFrame(res)
print(R.groupby(["fam", "mode"])[["exact_one_all", "share_segments_one"]].mean().round(3).to_string())
