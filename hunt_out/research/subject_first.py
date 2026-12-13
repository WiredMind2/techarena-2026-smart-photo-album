"""Hypothesis: a key moment is the first appearance of a subject that recurs later in the story (fillers elaborate
key moments). Moment = scene g (true stories); subject words = content words of the base title (simple stemming).
Key-moment rate by (subject seen before, subject seen after)."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
STOP = set("a an the of in on at to with by and its it is from into over under as for his her their one two three four "
           "view shot close wider second tilted blurred near up down out off back front side end top people person "
           "photo selfie group".split())


def words(t):
    out = set()
    for w in re.findall(r"[a-z]+", t.lower()):
        if len(w) < 3 or w in STOP:
            continue
        out.add(w[:-1] if w.endswith("s") and len(w) > 4 else w)
    return out


d["base"] = d.title.str.replace(PFX, "", regex=True)
t = d[d.true_story != "Noise"]
rows = []
for (a, s), g in t.groupby(["album", "true_story"], sort=False):
    moms = g.groupby("g", sort=False).agg(key=("key", "any"), base=("base", "first"), first=("idx", "min"), gist=("gist", "first"))
    moms = moms.sort_values("first")
    W = [words(b) for b in moms.base]
    for i in range(len(moms)):
        before = set().union(*W[:i]) if i else set()
        after = set().union(*W[i + 1:]) if i < len(moms) - 1 else set()
        rows.append({"fam": g.fam.iloc[0], "key": moms.key.iloc[i], "before": bool(W[i] & before), "after": bool(W[i] & after),
                     "n_after": len(W[i] & after), "n_before": len(W[i] & before)})
R = pd.DataFrame(rows)
for f, g in R.groupby("fam"):
    print(f, "moments", len(g), "key rate", round(g.key.mean(), 3))
    print(g.groupby(["before", "after"]).key.agg(["size", "mean"]).round(3).to_string())
