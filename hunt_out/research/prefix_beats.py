"""Templated albums: contiguous beats where consecutive rows' base titles are word-prefix-equivalent.
Compare with exact-base beats and with the shipped scene grouping (g): beats per story, multi-key beats, key-beat
rate by beat size."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True).str.lower()
t = d[(d.fam == "template") & (d.true_story != "Noise")].copy()


def prefix_eq(a, b, min_words=2):
    wa, wb = a.split(), b.split()
    s, l = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
    return len(s) >= min_words and l[:len(s)] == s


cut_exact = (t.base != t.base.shift()) | (t.true_story != t.true_story.shift()) | (t.album != t.album.shift())
prev = t.base.shift().fillna("")
cut_prefix = np.array([not prefix_eq(a, b) for a, b in zip(t.base, prev)]) | (t.true_story != t.true_story.shift()).to_numpy() | (t.album != t.album.shift()).to_numpy()
for name, cut in [("exact base", cut_exact.to_numpy()), ("prefix base", cut_prefix), ("shipped g", (t.g != t.g.shift()).to_numpy())]:
    b = np.cumsum(cut)
    g = t.groupby(b).agg(key=("key", "sum"), size=("key", "size"))
    print(f"{name:12} beats {len(g):5d} | beats with >1 key {int((g.key > 1).sum()):4d} | keys in multi-key beats {int(g.key[g.key > 1].sum()):4d} | key-beat rate by size",
          g.groupby(g["size"].clip(upper=8)).key.apply(lambda s: round((s > 0).mean(), 2)).to_dict())
