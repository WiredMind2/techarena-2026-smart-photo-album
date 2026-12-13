"""Compact view of templated stories of one type: moments in order with kind, size, truth (K) and our pick (P)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr  # noqa: E402

typ = sys.argv[1]; nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 12
d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
d["picked"] = tr.select(c, p, .45)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
t = d[(d.fam == "template") & (d.true_story != "Noise")]
nalb = t.groupby(["story_type", "base"]).album.transform("nunique")
t = t.assign(gen=nalb >= 3)
for (a, s), g in list(t[t.story_type == typ].groupby(["album", "true_story"], sort=False))[:nmax]:
    m = g.groupby("g", sort=False).agg(base=("base", "first"), tag=("tag", "first"), n=("key", "size"), K=("key", "any"), P=("picked", "any"), gen=("gen", "first"))
    print(f"{a[:7]} {s[-3:]} k={int(g.key.sum())} n={len(g)} :: " + " | ".join(
        f"{'K' if r.K else '.'}{'P' if r.P else '.'} {'G' if r.gen else r.tag[:3]}:{r.base[:16]}{r.n}" for r in m.itertuples()))
