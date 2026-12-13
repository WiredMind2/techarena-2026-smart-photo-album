"""Is k = round(n_x / 10) for some sub-count n_x of the story (base photos before variants were added)?"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["prefixed"] = d.title.str.contains(PFX)
ENT = re.compile(r"<(\w+?)\d+>[^<]*</\1\d+>")
d["nclause"] = d.gist.str.count(", ")
t = d[d.true_story != "Noise"]
rows = []
for (a, s), g in t.groupby(["album", "true_story"]):
    n = len(g)
    rows.append({"fam": g.fam.iloc[0], "k": int(g.key.sum()), "n": n,
                 "n_noprefix": int((~g.prefixed).sum()), "n_novar": int((~g["var"]).sum()),
                 "n_nopref_novar": int((~g.prefixed & ~g["var"]).sum()), "scenes": g.g.nunique(),
                 "n_span": int(g.idx.max() - g.idx.min() + 1)})
S = pd.DataFrame(rows)
for f in ["template", "plain", "unique"]:
    g = S[S.fam == f]
    out = {}
    for col in ["n", "n_noprefix", "n_novar", "n_nopref_novar", "scenes", "n_span"]:
        for div in [10, 8, 6, 5, 4, 3]:
            pred = np.clip(np.round(g[col] / div), 1, 15)
            out[f"{col}/{div}"] = round((pred == g.k).mean(), 3)
    best = sorted(out.items(), key=lambda kv: -kv[1])[:6]
    print(f, len(g), best)
