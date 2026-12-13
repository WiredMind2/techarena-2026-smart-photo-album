"""Templated: among album-specific (landmark) moments of a story where some are keys and some not, which simple
ordering explains the choice? Pairwise consistency (key above non-key) for several orderings."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
d["tag"] = d.gist.str.extract(r"<(\w+?)\d+>", expand=False).fillna("-")
d["ts"] = [pd.Timestamp(v).value / 1e9 for v in d.timestamp]
t = d[(d.fam == "template") & (d.true_story != "Noise")]
nalb = t.groupby(["story_type", "base"]).album.transform("nunique")
t = t.assign(generic=nalb >= 3)
L = t[~t.generic & ~t.tag.isin(["Human", "Humans"])]
M = L.groupby("g", sort=False).agg(album=("album", "first"), sid=("true_story", "first"), key=("key", "any"), n=("key", "size"),
                                   first=("idx", "min"), base=("base", "first"), dur=("ts", lambda s: s.max() - s.min()),
                                   gist=("gist", "first"))
rules = {"earlier first": lambda m: -m["first"], "more shots": lambda m: m.n, "longer duration": lambda m: m.dur,
         "shorter title": lambda m: -m.base.str.len(), "longer title": lambda m: m.base.str.len(),
         "alphabetical": lambda m: -m.base.str.lower().map(lambda s: [ord(ch) for ch in s[:6]]).map(lambda v: sum(x * 256 ** (5 - i) for i, x in enumerate(v))),
         "longer gist": lambda m: m.gist.str.len()}
res = {}
for name, f in rules.items():
    good = tot = 0
    for (a, s), g in M.groupby(["album", "sid"]):
        if g.key.nunique() < 2:
            continue
        v = f(g).to_numpy(float); k = g.key.to_numpy()
        for i, j in itertools.combinations(range(len(g)), 2):
            if k[i] != k[j]:
                hi = i if k[i] else j; lo = j if k[i] else i
                tot += 1
                good += (v[hi] > v[lo]) + .5 * (v[hi] == v[lo])
    res[name] = (round(good / tot, 3), tot)
print(res)
