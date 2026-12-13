"""Plain albums: key rate by word in the LAST gist clause, inside key beats (within-beat choice) and overall."""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
d = d[(d.true_story != "Noise") & (d.fam == "plain")].copy()
d["last"] = d.gist.str.replace(r"</?\w+>", "", regex=True).str.rstrip(". ").str.rsplit(", ", n=1).str[-1].str.lower()
d["has_comma"] = d.gist.str.contains(", ")
d["beatkey"] = d.groupby("g").key.transform("any")
d["msize"] = d.groupby("g").key.transform("size")
rows = []
STOP = set("a an the of in on at to with by and its it is from into over under as for his her their one two".split())
for w in sorted({t for s in d["last"] for t in re.findall(r"[a-z\-]+", s)} - STOP):
    has = d["last"].str.contains(r"\b" + re.escape(w) + r"\b", regex=True)
    n = int(has.sum())
    if n < 40:
        continue
    kb = d.beatkey & (d.msize > 1)
    rows.append({"word": w, "n": n, "key_rate": d.key[has].mean(), "in_key_beats": d.key[has & kb].mean(), "n_kb": int((has & kb).sum())})
r = pd.DataFrame(rows).sort_values("in_key_beats")
pd.set_option("display.width", 200)
print("base key rate in multi-row key beats:", round(d.key[d.beatkey & (d.msize > 1)].mean(), 3))
print(r.head(25).round(3).to_string(index=False))
print(r.tail(25).round(3).to_string(index=False))
