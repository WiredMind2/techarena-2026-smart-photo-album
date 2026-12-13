"""Are keys evenly spaced in time or in row order inside their story? Distance to an even k-point grid."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
d["ts"] = [pd.Timestamp(v).value / 1e9 for v in d.timestamp]
d = d[d.true_story != "Noise"]
res = []
for (a, s), g in d.groupby(["album", "true_story"]):
    k = int(g.key.sum()); n = len(g)
    if k < 2 or n < 10:
        continue
    t = g.ts.to_numpy(); u_time = (t - t.min()) / max(1e-9, t.max() - t.min())
    u_row = np.arange(n) / (n - 1)
    for name, u in [("time", u_time), ("row", u_row)]:
        for grid_name, grid in [("mid", (np.arange(k) + .5) / k), ("ends", np.arange(k) / (k - 1))]:
            dist = np.abs(u[:, None] - grid[None, :]).min(1) * k
            kk = g.key.to_numpy()
            res.append({"fam": g.fam.iloc[0], "axis": name, "grid": grid_name, "key_dist": dist[kk].mean(), "non_dist": dist[~kk].mean()})
R = pd.DataFrame(res)
print(R.groupby(["fam", "axis", "grid"])[["key_dist", "non_dist"]].mean().round(3))
