"""What marks key photos in the unique-title albums (bologna, krakow)?"""
from pathlib import Path
import json, re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for name in ["bologna", "krakow"]:
    d = pd.read_csv(ROOT / "train" / f"{name}.txt", sep="\t")
    d = d[d.story_id != "Noise"].copy()
    cap = d.Caption.map(json.loads)
    d["title"] = cap.map(lambda c: c.get("<TITLE>", ""))
    d["gist"] = cap.map(lambda c: c.get("<GIST>", ""))
    d["tag"] = d.gist.str.extract(r"<(\w+?)\d+>", expand=False).fillna("-")
    d["key"] = d.key_photo.eq("Y")
    d["pos"] = d.groupby("story_id").cumcount() / d.groupby("story_id").story_id.transform("size")
    print("\n==", name, len(d), "keys", d.key.sum(), "stories", d.story_id.nunique())
    print("key rate by tag", d.groupby("tag").key.agg(["size", "mean"]).round(2).sort_values("size", ascending=False).head(10).to_dict("index"))
    for w in ["selfie", "close", "blurred", "tilted", "eyes closed", "group", "view", "screen", "sign", "menu", "receipt"]:
        m = d.title.str.lower().str.contains(w) | d.gist.str.lower().str.contains(w)
        print(f"  '{w}': n={m.sum()} key rate {d.key[m].mean():.2f} vs {d.key[~m].mean():.2f}")
    print("keys per story vs size", d.groupby("story_id").agg(n=("key", "size"), k=("key", "sum")).assign(r=lambda x: x.k / x.n).describe().round(2).loc[["mean", "50%"]].to_dict())
    print("pos of keys", d.pos[d.key].describe().round(2)[["mean", "25%", "50%", "75%"]].to_dict())
    s = d[d.story_id == d.story_id.unique()[5]]
    for r in s.itertuples():
        print("  ", "Y" if r.key else "-", r.Gap_from_prev, r.Labels, "|", r.title, "|", r.gist[:110])
