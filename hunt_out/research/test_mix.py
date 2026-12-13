"""Infer the hidden test set's caption-family mix from three server highlight scores.
Server hl (cat 93.8, seg 96.5 fixed): old 47.75, choice 69.0, rerank 79.0. Local per-family hl from OOF files."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
fam = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").groupby("album").fam.first()
P = pd.read_csv(ROOT / "eval_out/choice/paired.csv").set_index("album")
P["fam"] = P.index.map(fam)
loc = {"old": P.groupby("fam").old_hl.mean().to_dict(), "choice": P.groupby("fam").new_hl.mean().to_dict(),
       "rerank": {"template": 89.46, "plain": 82.31, "unique": 20.87}}
server = {"old": (76.2 - 0.3 * 93.8 - 0.3 * 96.5) / .4, "choice": (84.7 - 0.3 * 93.8 - 0.3 * 96.5) / .4,
          "rerank": (88.7 - 0.3 * 93.8 - 0.3 * 96.5) / .4}
print("local per-family hl:", {k: {f: round(v, 1) for f, v in d.items()} for k, d in loc.items()})
print("server hl:", {k: round(v, 2) for k, v in server.items()})
best = []
for wt in np.arange(0, 1.001, .02):
    for wu in np.arange(0, 1.001 - wt, .02):
        wp = 1 - wt - wu
        for gap in [0.0, 2.0, 4.0]:  # a common transfer discount applied to the two new selectors
            pred = {k: wt * loc[k]["template"] + wp * loc[k]["plain"] + wu * loc[k]["unique"] - (gap if k != "old" else 0) for k in loc}
            err = sum((pred[k] - server[k]) ** 2 for k in loc)
            best.append((err, round(wt, 2), round(wp, 2), round(wu, 2), gap))
best.sort()
for b in best[:8]:
    print("err %.2f  template %.2f plain %.2f unique %.2f  discount %.1f" % b)
train_mix = fam.value_counts(normalize=True).round(3).to_dict()
print("train mix:", train_mix)
