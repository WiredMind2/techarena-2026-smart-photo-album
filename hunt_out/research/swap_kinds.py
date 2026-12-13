"""Templated + plain: kind pairs of swaps (missed key moment vs false-positive moment in the same story)."""
import sys
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr  # noqa: E402

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
d["picked"] = tr.select(c, p, .45)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
for fam in ["template", "plain"]:
    t = d[(d.fam == fam) & (d.pred_story != "Noise")]
    nalb = t.groupby(["pred_type", "base"]).album.transform("nunique")
    t = t.assign(kind=np.where(nalb >= 3, "G:" + t.base.str[:14], np.where(t.tag.isin(["Human", "Humans"]), "PERSON", "ATTR:" + t.tag)))
    M = t.groupby(["album", "pred_story", "pg"]).agg(type=("pred_type", "first"), kind=("kind", "first"), key=("key", "any"), pick=("picked", "any")).reset_index()
    pairs = []
    for (a, s), g in M.groupby(["album", "pred_story"]):
        miss = g[g.key & ~g.pick]; fp = g[~g.key & g.pick]
        for (_, m), (_, f) in itertools.product(miss.iterrows(), fp.iterrows()):
            pairs.append((m.type[:14], m.kind, f.kind))
    P = pd.Series(pairs).value_counts()
    print(f"\n== {fam}: {len(pairs)} swap pairs; top (type, missed kind, picked kind):")
    print(P.head(18).to_string())
