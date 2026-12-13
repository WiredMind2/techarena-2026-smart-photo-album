"""Where do OOF categorization errors come from? Uses the per-fold reference predictions."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
r = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])
t = pd.concat([pd.read_csv(p, sep="\t", usecols=["event_id", "story_id", "story_type"]).assign(album=p.stem)
               for p in sorted((ROOT / "train").glob("*.txt"))])
m = t.merge(r, on=["album", "event_id"], suffixes=("", "_p"))
print(len(m), "row type acc", round((m.story_type == m.story_type_p).mean(), 4))
e = m[m.story_type != m.story_type_p]
print("errors", len(e), "truth noise", (e.story_id == "Noise").sum(), "pred noise", (e.story_id_p == "Noise").sum(),
      "both story", ((e.story_id != "Noise") & (e.story_id_p != "Noise")).sum())
b = e[(e.story_id != "Noise") & (e.story_id_p != "Noise")]
print(b.groupby(["story_type", "story_type_p"]).size().nlargest(15).to_string())
# whole predicted stories wrong vs partial
s = m[m.story_id_p != "Noise"].groupby(["album", "story_id_p"]).apply(
    lambda g: pd.Series({"n": len(g), "acc": (g.story_type == g.story_type_p).mean()}), include_groups=False)
print("pred stories", len(s), "fully wrong", (s.acc == 0).sum(), "rows in fully wrong", s.n[s.acc == 0].sum(),
      "rows wrong in partial", (s.n * (1 - s.acc))[(s.acc > 0)].sum().round())
print(m.groupby("album").apply(lambda g: (g.story_type == g.story_type_p).mean(), include_groups=False).nsmallest(8).round(3).to_string())

w = m[m.story_id_p != "Noise"].groupby(["album", "story_id_p"]).filter(lambda g: (g.story_type == g.story_type_p).mean() == 0)
cap = pd.concat([pd.read_csv(p, sep="\t", usecols=["event_id", "Caption"]).assign(album=p.stem)
                 for p in sorted((ROOT / "train").glob("*.txt"))])
w = w.merge(cap, on=["album", "event_id"])
for (a, s), g in list(w.groupby(["album", "story_id_p"]))[:6]:
    print("\n", a, s, len(g), "true", g.story_type.value_counts().to_dict(), "pred", g.story_type_p.iloc[0])
    for c in g.Caption.iloc[:: max(1, len(g) // 6)][:6]:
        print("   ", c[:150])

nn = m[(m.story_id != "Noise")]
cmp = pd.DataFrame({"true_rows": nn.story_type.value_counts(), "pred_rows": m[m.story_id_p != "Noise"].story_type_p.value_counts()})
cmp["ratio"] = (cmp.pred_rows / cmp.true_rows).round(2)
print(cmp.sort_values("ratio").to_string())
