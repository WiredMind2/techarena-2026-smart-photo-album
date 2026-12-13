"""Unique-title albums: bursts by gap string unit ('s' = same burst). Where are the keys inside bursts, and which
bursts hold keys (size, people, position, labels)?"""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
rows = []
for a in ["bologna", "krakow"]:
    df = pd.read_csv(ROOT / "train" / f"{a}.txt", sep="\t")
    cap = df.Caption.map(json.loads)
    df["title"] = cap.map(lambda c: c.get("<TITLE>", ""))
    df["gist"] = cap.map(lambda c: c.get("<GIST>", ""))
    df["tag"] = df.gist.str.extract(r"<(\w+?)\d+>", expand=False).fillna("-")
    df["album"] = a
    s = df[df.story_id != "Noise"].copy()
    unit = s.Gap_from_prev.str[-1]
    newb = (unit != "s") | (s.story_id != s.story_id.shift())
    s["burst"] = newb.cumsum()
    s["pos"] = s.groupby("burst").cumcount()
    s["bsize"] = s.groupby("burst").title.transform("size")
    rows.append(s)
U = pd.concat(rows)
k = U[U.key_photo == "Y"]
print("keys", len(k), "| key is first of its burst:", round((k.pos == 0).mean(), 3), "| position counts", k.pos.value_counts().sort_index().head(6).to_dict())
B = U.groupby(["album", "burst"]).agg(key=("key_photo", lambda s: (s == "Y").any()), size=("title", "size"), tag=("tag", "first"),
                                      lab=("Labels", "first"), sid=("story_id", "first"))
B["order"] = B.groupby(["album", "sid"]).cumcount()
B["nb"] = B.groupby(["album", "sid"]).key.transform("size")
print("bursts", len(B), "key bursts", int(B.key.sum()))
print("key-burst rate by size:", B.groupby(B["size"].clip(upper=7)).key.agg(["size", "mean"]).round(2).T.to_dict())
print("by tag:", B.groupby("tag").key.agg(["size", "mean"]).round(2).sort_values("size", ascending=False).head(10).T.to_dict())
print("by label:", B.groupby("lab").key.agg(["size", "mean"]).round(2).sort_values("size", ascending=False).head(12).T.to_dict())
print("by relative order:", B.groupby((B.order / B.nb.clip(lower=1) * 5).astype(int).clip(upper=4)).key.mean().round(3).to_dict())
