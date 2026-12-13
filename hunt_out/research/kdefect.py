"""Templated shortfall vs beats whose every shot has a never-keyed (defect) clause."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
ENT = re.compile(r"<(\w+?)\d+>[^<]*</\1\d+>")
d["clause"] = d.gist.str.lower().map(lambda g: ENT.sub(lambda m: "<" + m.group(1) + ">", g)).str.rstrip(". ").str.rsplit(", ", n=1).str[-1]
t = d[(d.fam == "template") & (d.true_story != "Noise")].copy()
rate = t.groupby("clause").key.agg(["mean", "size"])
zero = set(rate[(rate["mean"] == 0) & (rate["size"] >= 30)].index)
t["defect"] = t.clause.isin(zero)
B = t.groupby("g").agg(album=("album", "first"), sid=("true_story", "first"), key=("key", "any"), size=("key", "size"),
                       all_def=("defect", "all"), any_def=("defect", "any"))
print("beats", len(B), "all-defect beats", int(B.all_def.sum()), "key rate in all-defect beats", round(B[B.all_def].key.mean(), 4),
      "| key rate in others", round(B[~B.all_def].key.mean(), 3))
S = t.groupby(["album", "true_story"]).agg(n=("key", "size"), k=("key", "sum"))
S["r10"] = np.clip(np.round(S.n / 10), 1, 15)
S["short"] = S.r10 - S.k
S = S.join(B.groupby(["album", "sid"]).agg(alldef=("all_def", "sum"), alldef_big=("all_def", lambda s: s.sum())).rename_axis(["album", "true_story"]))
print("corr(shortfall, #all-defect beats)", round(S.short.corr(S.alldef), 3))
print(S.groupby(S.alldef.clip(upper=4)).short.agg(["size", "mean"]).round(2).to_string())
