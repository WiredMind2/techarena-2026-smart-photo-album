"""Templated: is k = min(round(n/10), #eligible moments), where ineligible = (type, base) templates never keyed?
Diagnostic with leave-album-out template rates (a template is ineligible if it was never a key in OTHER albums
across >= 5 occurrences)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
t = d[(d.fam == "template") & (d.true_story != "Noise")]
mom = t.groupby(["album", "true_story", "story_type", "base"]).agg(key=("key", "any"), rows=("key", "size")).reset_index()
tot = mom.groupby(["story_type", "base"]).agg(k=("key", "sum"), n=("key", "size"))
per_alb = mom.groupby(["story_type", "base", "album"]).agg(k=("key", "sum"), n=("key", "size"))
mom = mom.join(tot, on=["story_type", "base"], rsuffix="_tot").join(per_alb, on=["story_type", "base", "album"], rsuffix="_alb")
mom["k_other"] = mom.k - mom.k_alb; mom["n_other"] = mom.n - mom.n_alb
mom["inelig"] = (mom.n_other >= 5) & (mom.k_other == 0)
S = mom.groupby(["album", "true_story"]).agg(k=("key", "sum"), moments=("key", "size"), elig=("inelig", lambda s: (~s).sum()),
                                             n=("rows", "sum"))
S["r10"] = np.clip(np.round(S.n / 10), 1, 15).astype(int)
S["pred"] = np.minimum(S.r10, S.elig)
short = S.k < S.r10
print("stories", len(S), "short", int(short.sum()))
print("exact r10", round((S.r10 == S.k).mean(), 3), "| exact min(r10, eligible)", round((S.pred == S.k).mean(), 3))
print("short stories explained exactly:", int(((S.pred == S.k) & short).sum()), "| non-short broken:", int(((S.pred != S.k) & ~short).sum()))
print("ineligible moments (any story):", int(mom.inelig.sum()), "of", len(mom), "| keys among ineligible:", int(mom[mom.inelig].key.sum()))
print((S.k - S.pred).value_counts().sort_index().to_dict())
