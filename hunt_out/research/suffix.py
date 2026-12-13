"""Key rate per final gist clause in templated albums, overall and inside key beats."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
d = d[d.true_story != "Noise"].copy()
d["clause"] = d.gist.str.rstrip(".").str.rsplit(", ", n=1).str[-1].where(d.gist.str.contains(", "), "<none>")
d["nclauses"] = d.gist.str.count(", ")
d["beatkey"] = d.groupby("g").key.transform("any")
for f in ["template", "plain"]:
    t = d[d.fam == f]
    s = t.groupby("clause").agg(n=("key", "size"), key_rate=("key", "mean"), beat_has_key=("beatkey", "mean"))
    s["rate_in_key_beats"] = t[t.beatkey].groupby("clause").key.mean()
    s = s[s.n >= 60].sort_values("rate_in_key_beats")
    print(f"\n== {f}: {len(s)} clauses with n>=60")
    print(s.head(12).round(3).to_string())
    print("...")
    print(s.tail(12).round(3).to_string())
    print("key rate by number of clauses:", t.groupby("nclauses").key.mean().round(3).to_dict())
