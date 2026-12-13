"""Key rate inside key beats by MAIN_ENTITY 'detail' value and by REST_ENTITY members (templated + plain)."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
d = d[d.true_story != "Noise"].copy()
d["beatkey"] = d.groupby("g").key.transform("any")
d["msize"] = d.groupby("g").key.transform("size")
caps = d.Caption.map(json.loads)


def main_attr(c, a):
    for k, v in (c.get("<MAIN_ENTITY>", {}) or {}).items():
        if isinstance(v, dict) and a in v:
            return str(v[a]).lower()
    return None


d["detail"] = caps.map(lambda c: main_attr(c, "detail"))
d["category"] = caps.map(lambda c: main_attr(c, "category"))
d["rest"] = caps.map(lambda c: sorted((c.get("<REST_ENTITY>", {}) or {}).keys()))
d["nrest"] = d.rest.map(len)
pd.set_option("display.width", 200)
for f in ["template", "plain"]:
    t = d[(d.fam == f) & d.beatkey & (d.msize > 1)]
    print(f"\n===== {f}: rows in multi-shot key beats {len(t)}, base rate {t.key.mean():.3f}")
    for col in ["detail", "category", "nrest"]:
        s = t[t[col].notna()]
        g = s.groupby(col).key.agg(["size", "mean"])
        g = g[g["size"] >= 40].sort_values("mean")
        if len(g):
            print(f"-- {col}: {s[col].nunique()} values")
            print(pd.concat([g.head(8), g.tail(8)]).drop_duplicates().round(3).to_string())
    ex = t.explode("rest")
    g = ex.groupby("rest").key.agg(["size", "mean"])
    g = g[g["size"] >= 60].sort_values("mean")
    print("-- REST_ENTITY members")
    print(pd.concat([g.head(6), g.tail(6)]).round(3).to_string())
