"""List true story boundaries that the OOF segmentation missed (merges) and predicted boundaries that do not
exist (splits), with the gap string, POI and types around them."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ref = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])
rows = []
for p in sorted((ROOT / "train").glob("*.txt")):
    df = pd.read_csv(p, sep="\t")
    r = ref[ref.album == p.stem].set_index("event_id").loc[df.event_id]
    df["pred"] = r.story_id.to_numpy()
    s = df[(df.story_id != "Noise")].copy()
    # consecutive non-noise rows (in true terms)
    prev = s.shift(1)
    for i in range(1, len(s)):
        a, b = s.iloc[i - 1], s.iloc[i]
        true_cut = a.story_id != b.story_id
        pred_cut = a.pred != b.pred or a.pred == "Noise" or b.pred == "Noise"
        if true_cut != pred_cut:
            rows.append({"album": p.stem, "kind": "merge" if true_cut else "split", "gap": b.Gap_from_prev,
                         "poi_a": str(a.POI)[:22], "poi_b": str(b.POI)[:22], "type_a": a.story_type[:16], "type_b": b.story_type[:16],
                         "title_a": json.loads(a.Caption).get("<TITLE>", "")[:28], "title_b": json.loads(b.Caption).get("<TITLE>", "")[:28]})
R = pd.DataFrame(rows)
fam = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").groupby("album").fam.first()
R["fam"] = R.album.map(fam)
print(R.groupby(["fam", "kind"]).size().unstack(fill_value=0))
print(R[R.kind == "split"].album.value_counts().head(10).to_dict())
print(R.kind.value_counts().to_dict())
print(R.groupby("kind").gap.apply(lambda g: g.str[-1].value_counts().to_dict()).to_dict())
pd.set_option("display.width", 250)
print(R[R.kind == "merge"].head(30).to_string(index=False))
print(R[R.kind == "split"].head(15).to_string(index=False))
