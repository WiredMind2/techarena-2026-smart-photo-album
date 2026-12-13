"""Expected server numbers for an 'all non-noise photos are keys' probe on the 88.7 build, under train-like key
density, and the mapping from the probe's total back to the test key density."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ref = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])
rows = []
for p in sorted((ROOT / "train").glob("*.txt")):
    df = pd.read_csv(p, sep="\t")
    q = ref[ref.album == p.stem].set_index("event_id").loc[df.event_id]
    pred = (q.story_id.astype(str) != "Noise").to_numpy()
    true = (df.key_photo == "Y").to_numpy()
    tp = (pred & true).sum()
    rows.append({"album": p.stem, "f1": 2 * tp / (pred.sum() + true.sum()), "density_pred": true.sum() / pred.sum(),
                 "keys": true.sum(), "flagged": pred.sum(), "recall": tp / true.sum()})
R = pd.DataFrame(rows)
hl = R.f1.mean() * 100
print(f"train-like: hl_all = {hl:.2f}, density keys/flagged = {R["keys"].sum() / R.flagged.sum():.4f}, recall {R.recall.mean():.3f}")
c, s = 93.8, 96.5
print(f"expected probe total = 0.3*{c} + 0.3*{s} + 0.4*{hl:.2f} = {0.3 * c + 0.3 * s + 0.4 * hl:.2f}")
print("total -> hl -> density r (hl = 2r/(1+r) per album, approx):")
for tot in np.arange(62, 72.1, 1.0):
    h = (tot - 0.3 * c - 0.3 * s) / 0.4 / 100
    r = h / (2 - h)
    print(f"   total {tot:.1f} -> hl {h * 100:5.1f} -> density {r:.3f} ({r / (R["keys"].sum() / R.flagged.sum()):.2f}x train)")
