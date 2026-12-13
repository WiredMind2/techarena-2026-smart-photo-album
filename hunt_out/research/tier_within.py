"""Templated key beats: is the key the shot with the best clause tier? How are ties broken (first/last/other)?
Tier of a clause = its key rate within key beats, computed leave-album-out."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
ENT = re.compile(r"<(\w+?)\d+>[^<]*</\1\d+>")
d["clause"] = d.gist.str.lower().map(lambda g: ENT.sub(lambda m: "<" + m.group(1) + ">", g)).str.rstrip(". ").str.rsplit(", ", n=1).str[-1]
t = d[(d.fam == "template") & (d.true_story != "Noise")].copy()
t["beatkey"] = t.groupby("g").key.transform("any")
kb = t[t.beatkey]
# leave-album-out tier
tot = kb.groupby("clause").key.agg(["sum", "count"])
alb = kb.groupby(["album", "clause"]).key.agg(["sum", "count"])
def tier(r):
    s, n = tot.loc[r.clause]
    sa, na = alb.loc[(r.album, r.clause)]
    return (s - sa + 1) / (n - na + 7)
kb = kb.assign(tier=[tier(r) for r in kb.itertuples()])
res = []
for gid, g in kb.groupby("g"):
    if len(g) < 2:
        continue
    k = g[g.key]
    if len(k) != 1:
        continue
    top = np.isclose(g.tier, g.tier.max())
    is_top = bool(top[g.key.to_numpy()].any())
    pos = np.flatnonzero(g.key.to_numpy())[0]
    tops = np.flatnonzero(top)
    res.append({"is_top": is_top, "ntop": len(tops), "key_first_top": is_top and pos == tops[0], "key_last_top": is_top and pos == tops[-1],
                "key_last": pos == len(g) - 1, "size": len(g)})
R = pd.DataFrame(res)
print("multi-shot key beats", len(R), "| key has the max tier:", round(R.is_top.mean(), 3))
tie = R[R.is_top & (R.ntop > 1)]
print("ties at max tier:", len(tie), "| key = first of tied", round(tie.key_first_top.mean(), 3), "| key = last of tied", round(tie.key_last_top.mean(), 3))
print("by beat size:", R.groupby(R["size"].clip(upper=8)).is_top.mean().round(2).to_dict())
