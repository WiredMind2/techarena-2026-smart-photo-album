"""OOF segmentation and categorization per album family (shipped types vs the balanced flattened model)."""
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kit_dl"))
from local_score import segmentation

ref = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])
fam = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").groupby("album").fam.first()
bal = {}
for r in pickle.load(open(ROOT / "eval_out/choice/type_cv.pkl", "rb")):
    bal.setdefault(r["album"], {})[r["sid"]] = max(r["balanced"], key=r["balanced"].get)
out = []
for p in sorted((ROOT / "train").glob("*.txt")):
    a = p.stem
    df = pd.read_csv(p, sep="\t")
    q = ref[ref.album == a].set_index("event_id").loc[df.event_id]
    t = df.story_id.astype(str).to_numpy(); s = q.story_id.astype(str).to_numpy()
    pt = np.array([bal[a].get(x, "-") if x != "Noise" else "-" for x in s])
    truth = df.story_type.astype(str).to_numpy()
    out.append({"album": a, "fam": fam[a], "seg": segmentation(t, s), "cat_ship": (q.story_type.astype(str).to_numpy() == truth).mean(),
                "cat_bal": (pt == truth).mean()})
o = pd.DataFrame(out)
print((o.groupby("fam")[["seg", "cat_ship", "cat_bal"]].mean() * 100).round(2))
print((o[["seg", "cat_ship", "cat_bal"]].mean() * 100).round(2).to_dict())
