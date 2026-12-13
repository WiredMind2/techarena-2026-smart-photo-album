from pathlib import Path
import json
import pandas as pd
ROOT = Path(r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena")
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
d = d[d.true_story != "Noise"].copy()
d["beatkey"] = d.groupby("g").key.transform("any")
d["msize"] = d.groupby("g").key.transform("size")
def get(c, attr):
    me = json.loads(c).get("<MAIN_ENTITY>", {}) or {}
    vals = [str(v.get(attr)).lower() for k, v in me.items() if isinstance(v, dict) and attr in v]
    return vals[0] if vals else None
for attr in ["facial_expression", "action", "pose", "expression"]:
    d[attr] = d.Caption.map(lambda c: get(c, attr))
    for f in ["template", "plain", "unique"]:
        t = d[(d.fam == f) & d[attr].notna()]
        if len(t) == 0:
            continue
        kb = t.beatkey & (t.msize > 1)
        g = t.groupby(attr).agg(n=("key", "size"), key_rate=("key", "mean"))
        g["in_kb"] = t[kb].groupby(attr).key.mean(); g["n_kb"] = t[kb].groupby(attr).key.size()
        g = g[g.n >= 25].sort_values("in_kb")
        print(f"\n-- {f} {attr}: rows {len(t)}, distinct {t[attr].nunique()}")
        print(g.round(3).head(30).to_string())
