"""Near-duplicate stories (same album, same type, >= 50% shared base titles): do shared moments get the same key
status in both? A deterministic content rule predicts high agreement on shared moments."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True).str.lower()
t = d[d.true_story != "Noise"]
M = t.groupby(["album", "true_story", "base"]).agg(key=("key", "any"), type=("story_type", "first"), fam=("fam", "first")).reset_index()
agree = []
pairs = 0
for (a, ty), g in M.groupby(["album", "type"]):
    stories = {s: h.set_index("base").key for s, h in g.groupby("true_story")}
    for s1, s2 in itertools.combinations(stories, 2):
        b1, b2 = set(stories[s1].index), set(stories[s2].index)
        shared = b1 & b2
        if len(shared) >= 0.5 * min(len(b1), len(b2)) and len(shared) >= 3:
            pairs += 1
            for b in shared:
                agree.append({"fam": g.fam.iloc[0], "k1": stories[s1][b], "k2": stories[s2][b]})
A = pd.DataFrame(agree)
print("twin story pairs", pairs, "shared moments", len(A))
for f, h in A.groupby("fam"):
    both = (h.k1 & h.k2).sum(); one = (h.k1 ^ h.k2).sum(); none = (~h.k1 & ~h.k2).sum()
    print(f, "both keyed", int(both), "| one keyed", int(one), "| neither", int(none),
          "| agreement among moments keyed at least once:", round(both / max(1, both + one), 3))
