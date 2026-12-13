"""How often are a story's key moments the FIRST k moments (title runs) of the story? Per family, with the
distribution of prefix overlap and where the non-prefix keys sit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
fam = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").groupby("album").fam.first()
rows = []
for p in sorted((ROOT / "train").glob("*.txt")):
    df = pd.read_csv(p, sep="\t")
    df = df[df.story_id != "Noise"]
    cap = df.Caption.map(json.loads)
    df["title"] = cap.map(lambda c: c.get("<TITLE>", ""))
    for sid, g in df.groupby("story_id", sort=False):
        m = g.groupby((g.title != g.title.shift()).cumsum(), sort=False).key_photo.agg(lambda s: (s == "Y").any()).to_numpy()
        k = int(m.sum())
        if k == 0:
            continue
        first_k = m[:k].sum()
        rows.append({"album": p.stem, "fam": fam[p.stem], "k": k, "moments": len(m), "prefix_frac": first_k / k,
                     "exact_prefix": first_k == k, "first_is_key": bool(m[0]), "key_pos": list(np.flatnonzero(m) / max(1, len(m) - 1))})
R = pd.DataFrame(rows)
for f, g in R.groupby("fam"):
    print(f, "stories", len(g), "| exact prefix", round(g.exact_prefix.mean(), 3), "| mean prefix overlap", round(g.prefix_frac.mean(), 3),
          "| random expectation", round((g.k / g.moments).mean(), 3))
    print("   exact-prefix rate by k:", g.groupby(g.k.clip(upper=8)).exact_prefix.mean().round(2).to_dict())
    print("   by album:", g.groupby("album").prefix_frac.mean().round(2).sort_values().to_dict())
