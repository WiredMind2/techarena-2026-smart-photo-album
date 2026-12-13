"""Templated: does the count shortfall come from 'top-N shots, deduped per moment'? Prediction: in short stories,
key moments hold more high-tier shots (several top-N shots collapse into one key)."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
ENT = re.compile(r"<(\w+?)\d+>[^<]*</\1\d+>")
d["clause"] = d.gist.str.lower().map(lambda g: ENT.sub(lambda m: "<" + m.group(1) + ">", g)).str.rstrip(". ").str.rsplit(", ", n=1).str[-1]
TOP = {"the subject smiles", "the shot is in landscape orientation", "the shot is in portrait orientation", "the shot is a wide view"}
t = d[(d.fam == "template") & (d.true_story != "Noise")].copy()
t["top"] = t.clause.isin(TOP)
S = t.groupby(["album", "true_story"]).agg(n=("key", "size"), k=("key", "sum"))
S["r10"] = np.clip(np.round(S.n / 10), 1, 15)
S["short"] = S.r10 > S.k
M = t.groupby(["album", "true_story", "g"]).agg(key=("key", "any"), ntop=("top", "sum"), size=("key", "size")).reset_index()
M = M.join(S[["short", "r10", "k"]], on=["album", "true_story"])
km = M[M.key]
print("key moments: mean #top-tier shots | short stories", round(km[km.short].ntop.mean(), 3), "| exact stories", round(km[~km.short].ntop.mean(), 3))
print("key moments with >=2 top-tier shots | short", round((km[km.short].ntop >= 2).mean(), 3), "| exact", round((km[~km.short].ntop >= 2).mean(), 3))
print("key moment size | short", round(km[km.short]["size"].mean(), 2), "| exact", round(km[~km.short]["size"].mean(), 2))
nk = M[~M.key]
print("non-key moments: mean #top-tier | short", round(nk[nk.short].ntop.mean(), 3), "| exact", round(nk[~nk.short].ntop.mean(), 3))
# per story: total top-tier shots vs r10 in short stories
st = M.groupby(["album", "true_story"]).agg(tot_top=("ntop", "sum"), short=("short", "first"), r10=("r10", "first"), k=("k", "first"))
print("stories: total top-tier shots / r10 | short", round((st[st.short].tot_top / st[st.short].r10).mean(), 2), "| exact", round((st[~st.short].tot_top / st[~st.short].r10).mean(), 2))
