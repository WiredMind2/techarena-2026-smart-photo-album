"""Hypothesis: keys = top-N photos by a hidden score (N = round(n/10)), deduplicated per burst, no backfill.
Test on templated albums: simulate with the clause-tier score and compare predicted vs true k."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
d = d[(d.true_story != "Noise") & (d.fam == "template")].copy()
ENT = re.compile(r"<(\w+?)\d+>[^<]*</\1\d+>")
d["clause"] = d.gist.str.lower().map(lambda g: ENT.sub(lambda m: "<" + m.group(1) + ">", g)).str.rstrip(". ").str.rsplit(", ", n=1).str[-1]
tier = d.groupby("clause").key.mean()  # in-sample diagnostic only
d["tier"] = d.clause.map(tier)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
rows = []
rng = np.random.default_rng(0)
for (a, s), g in d.groupby(["album", "true_story"]):
    n = len(g); k = int(g.key.sum()); N = int(np.clip(np.round(n / 10), 1, 15))
    for unit in ["g", "base"]:
        sims = []
        for rep in range(20):
            sc = g.tier.to_numpy() + rng.uniform(0, 1e-3, n)
            top = np.argsort(-sc)[:N]
            sims.append(len(set(g[unit].to_numpy()[top])))
        rows.append({"album": a, "sid": s, "unit": unit, "k": k, "N": N, "pred": np.mean(sims),
                     "top_tier_rows": int((g.tier > .3).sum()), "top_tier_units": g[g.tier > .3][unit].nunique()})
R = pd.DataFrame(rows)
for unit, g in R.groupby("unit"):
    short = g.k < g.N
    print(unit, "corr(true shortfall, simulated shortfall)", round((g.N - g.k).corr(g.N - g.pred), 3),
          "| mean sim shortfall in short stories", round((g.N - g.pred)[short].mean(), 2), "vs others", round((g.N - g.pred)[~short].mean(), 2))
    ex = g.top_tier_rows - g.top_tier_units
    print("    corr(true shortfall, top-tier rows - top-tier units)", round((g.N - g.k).corr(ex), 3))
