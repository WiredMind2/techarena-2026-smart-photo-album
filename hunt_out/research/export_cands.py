"""Export re-ranker candidates (one per scene/title in predicted stories) for the transformer experiment."""
import json, sys
from pathlib import Path
import numpy as np
HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr
d = tr.d
c = tr.collect()
idx = c.idx.to_numpy()
gist = d.gist.str.replace(r"</?\w+>", "", regex=True).to_numpy()[idx]
title = d.title.to_numpy()[idx]
ptype = d.pred_type.astype(str).to_numpy()[idx]
recs = []
for j in range(len(c)):
    recs.append({"j": j, "idx": int(idx[j]), "sid": c.sid.iloc[j], "fold": int(c.fold.iloc[j]), "key": int(c.key.iloc[j]),
                 "goal": int(c.goal.iloc[j]), "unique": bool(c.unique.iloc[j]), "r": int(c.r.iloc[j]),
                 "text": f"{ptype[j]}. {title[j]}. {gist[j]}"})
out = tr.tl.OUT / "cands.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
print(out, len(recs))
