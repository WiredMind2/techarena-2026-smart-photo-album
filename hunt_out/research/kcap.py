"""Templated albums: is k = min(round(n/10), cap) for some countable cap?"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
d = d[(d.true_story != "Noise")].copy()
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
d["tag"] = d.gist.str.extract(r"<(\w+?)\d+>", expand=False).fillna("-")
d["entity"] = d.gist.str.extract(r"<\w+?\d+>([^<>]+)</", expand=False).fillna("-").str.lower()
ENT = re.compile(r"<(\w+?)\d+>[^<]*</\1\d+>")
d["clause"] = d.gist.str.lower().map(lambda g: ENT.sub(lambda m: "<" + m.group(1) + ">", g)).str.rstrip(". ").str.rsplit(", ", n=1).str[-1]
ZERO = {"a hand covers the corner of the lens", "a thumb appears at the edge", "the frame is slightly tilted", "the screen is visible",
        "the horizon is tilted", "the shot is blurred", "the subject has eyes closed", "the foreground is blurred",
        "the background is out of focus", "the image is slightly grainy"}
d["bad"] = d.clause.isin(ZERO)
rows = []
for (a, s), g in d.groupby(["album", "true_story"]):
    n = len(g); k = int(g.key.sum()); r10 = int(np.clip(np.round(n / 10), 1, 15))
    runs = (g.base != g.base.shift()).cumsum()
    good = g[~g.bad]
    rows.append({"album": a, "fam": g.fam.iloc[0], "n": n, "k": k, "r10": r10,
                 "distinct_base": g.base.nunique(), "distinct_title": g.title.nunique(), "distinct_entity": g.entity.nunique(),
                 "beats": runs.nunique(), "good_beats": good.groupby(runs[~g.bad]).ngroups if len(good) else 0,
                 "distinct_good_base": good.base.nunique(), "distinct_tag": g.tag.nunique(), "scenes_g": g.g.nunique(),
                 "good_scenes_g": good.g.nunique(), "distinct_good_title": good.title.nunique()})
S = pd.DataFrame(rows)
for f in ["template", "plain"]:
    g = S[S.fam == f]
    print(f"\n== {f}: stories {len(g)}, exact round(n/10): {(g.k == g.r10).mean():.3f}")
    for cap in ["distinct_base", "distinct_title", "distinct_entity", "beats", "good_beats", "distinct_good_base", "distinct_tag",
                "scenes_g", "good_scenes_g", "distinct_good_title"]:
        pred = np.minimum(g.r10, g[cap])
        print(f"   min(r10, {cap:20}) exact {(pred == g.k).mean():.3f}  mae {(pred - g.k).abs().mean():.3f}   short stories exact {((pred == g.k) & (g.k < g.r10)).sum()}/{(g.k < g.r10).sum()}")
