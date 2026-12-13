"""Key rate by MAIN_ENTITY attribute values (and SCENE / REST_ENTITY), overall and inside key beats."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
d = d[d.true_story != "Noise"].copy()
d["beatkey"] = d.groupby("g").key.transform("any")
d["msize"] = d.groupby("g").key.transform("size")
caps = d.Caption.map(json.loads)
recs = []
for i, c in zip(d.index, caps):
    me = c.get("<MAIN_ENTITY>", {}) or {}
    r = {"idx": i, "n_main": len(me), "n_rest": len(c.get("<REST_ENTITY>", {}) or {})}
    for k, v in me.items():
        if isinstance(v, dict):
            tag = k.strip("<>").rstrip("0123456789")
            for a, val in v.items():
                r[f"{tag}.{a}"] = str(val).lower()
    for a, val in (c.get("<SCENE>", {}) or {}).items():
        r[f"scene.{a}"] = str(val).lower()
    recs.append(r)
R = pd.DataFrame(recs).set_index("idx")
d = d.join(R)
attrs = [c for c in R.columns if "." in c]
pd.set_option("display.width", 220)
for f in ["template", "plain", "unique"]:
    t = d[d.fam == f]
    kb = t.beatkey & (t.msize > 1)
    print(f"\n===== {f}: rows {len(t)}, base key rate {t.key.mean():.3f}, in multi-row key beats {t.key[kb].mean():.3f}")
    for a in attrs:
        s = t[a].dropna()
        if s.nunique() < 2 or s.nunique() > 40 or len(s) < 300:
            continue
        g = t.loc[s.index].groupby(a).agg(n=("key", "size"), key_rate=("key", "mean"))
        g["in_kb"] = t.loc[s.index][kb.loc[s.index]].groupby(a).key.mean()
        g = g[g.n >= 30].sort_values("in_kb")
        spread = g.in_kb.max() - g.in_kb.min()
        if spread < .15:
            continue
        print(f"-- {a} (values {s.nunique()}, rows {len(s)}, spread {spread:.2f})")
        print(g.round(3).to_string())
