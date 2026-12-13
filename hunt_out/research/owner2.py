"""Album owner = the person described in selfie captions (hair description words). Do person moments that feature
the owner get keyed more often than other person moments? Per family, plain focus."""
from pathlib import Path
import json
import re
from collections import Counter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
fam = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").groupby("album").fam.first()
rows = []
for p in sorted((ROOT / "train").glob("*.txt")):
    df = pd.read_csv(p, sep="\t")
    caps = df.Caption.map(json.loads)
    title = caps.map(lambda c: c.get("<TITLE>", "")); gist = caps.map(lambda c: c.get("<GIST>", ""))
    hair = caps.map(lambda c: " ".join(str(v.get("hair", "")).lower() for v in (c.get("<MAIN_ENTITY>", {}) or {}).values()
                                       if isinstance(v, dict)))
    selfie = (title + " " + gist).str.lower().str.contains("selfie")
    cnt = Counter(h for h, s in zip(hair, selfie) if s and h.strip())
    owner = cnt.most_common(1)[0][0] if cnt else None
    person = gist.str.contains(r"<Human\d+>")
    title_runs = (title != title.shift()).cumsum()
    for r in range(len(df)):
        if df.story_id.iloc[r] == "Noise" or not person.iloc[r]:
            continue
        rows.append({"album": p.stem, "fam": fam[p.stem], "sid": df.story_id.iloc[r], "run": title_runs.iloc[r],
                     "key": df.key_photo.iloc[r] == "Y", "owner": owner is not None and owner in hair.iloc[r],
                     "selfie": bool(selfie.iloc[r]), "type": df.story_type.iloc[r]})
R = pd.DataFrame(rows)
M = R.groupby(["album", "sid", "run"]).agg(fam=("fam", "first"), key=("key", "any"), owner=("owner", "any"), selfie=("selfie", "any"),
                                           type=("type", "first")).reset_index()
for f, g in M.groupby("fam"):
    print(f, "person moments", len(g), "| owner share", round(g.owner.mean(), 3),
          "| key rate owner", round(g[g.owner].key.mean(), 3), "vs other", round(g[~g.owner].key.mean(), 3),
          "| selfie", round(g[g.selfie].key.mean(), 3), "vs non-selfie", round(g[~g.selfie].key.mean(), 3))
g = M[M.fam == "plain"]
print(g.groupby(["type", "owner"]).key.mean().unstack().round(2).dropna().head(20).to_string())
