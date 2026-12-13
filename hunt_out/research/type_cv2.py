"""Album-mean type accuracy (official form) per fold, from type_cv.pkl."""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
rows = pickle.load(open(ROOT / "eval_out/choice/type_cv.pkl", "rb"))
ref = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])
albums = {p.stem: pd.read_csv(p, sep="\t", usecols=["event_id", "story_type"]) for p in sorted((ROOT / "train").glob("*.txt"))}
size = {a: len(df) for a, df in albums.items()}
noise_ok = {}
for a, df in albums.items():
    r = ref[ref.album == a].set_index("event_id").loc[df.event_id]
    noise_ok[a] = int(((df.story_type.astype(str) == "-").to_numpy() & (r.story_id.to_numpy() == "Noise")).sum())
fold = ref.groupby("album").fold.first()


def album_acc(choose):
    ok = dict(noise_ok)
    for r in rows:
        p = choose(r)
        ok[r["album"]] += sum(t == p for t in r["truth"])
    return pd.Series({a: ok[a] / size[a] for a in albums})


arms = {"plain": lambda r: max(r["plain"], key=r["plain"].get),
        "balanced": lambda r: max(r["balanced"], key=r["balanced"].get),
        "plain_raw": lambda r: max(r["plain_raw"], key=r["plain_raw"].get),
        "balanced_raw": lambda r: max(r["balanced_raw"], key=r["balanced_raw"].get),
        "shipped": lambda r: r["shipped"],
        "tilt0.7": lambda r: max(r["plain"], key=lambda c: r["plain"][c] - .7 * r["logprior"].get(c, 0)),
        "bal+tilt0.2": lambda r: max(r["balanced"], key=lambda c: r["balanced"][c] - .2 * r["logprior"].get(c, 0))}
res = pd.DataFrame({k: album_acc(f) for k, f in arms.items()})
print((res.mean() * 100).round(2).to_string())
print("per-fold delta balanced-plain", ((res.balanced - res.plain).groupby(fold).mean() * 100).round(2).to_dict())
d = res.balanced - res.plain
print("albums better/worse/same", int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((d.abs() <= 1e-9).sum()))
print(d.sort_values().head(5).round(3).to_dict())
