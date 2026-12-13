"""Within-story AUC of location features: distance to the story median, same coords as neighbours, POI changes."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
rows = []
for p in sorted((ROOT / "train").glob("*.txt")):
    df = pd.read_csv(p, sep="\t")
    df["album"] = p.stem
    df["key"] = df.key_photo.eq("Y")
    df["same_prev"] = (df.lat.eq(df.lat.shift()) & df.lng.eq(df.lng.shift())).astype(float)
    df["same_next"] = (df.lat.eq(df.lat.shift(-1)) & df.lng.eq(df.lng.shift(-1))).astype(float)
    df["poi_change_prev"] = df.POI.ne(df.POI.shift()).astype(float)
    df["poi_change_next"] = df.POI.ne(df.POI.shift(-1)).astype(float)
    rows.append(df)
d = pd.concat(rows, ignore_index=True)
d = d[d.story_id != "Noise"].copy()
g = d.groupby(["album", "story_id"])
d["dist_med"] = np.hypot(d.lat - g.lat.transform("median"), (d.lng - g.lng.transform("median")) * np.cos(np.radians(d.lat)))
d["dist_mean"] = np.hypot(d.lat - g.lat.transform("mean"), (d.lng - g.lng.transform("mean")) * np.cos(np.radians(d.lat)))
d["coord_count"] = d.groupby(["album", "lat", "lng"]).key.transform("size").astype(float)
d["poi_share"] = d.groupby(["album", "story_id", "POI"]).key.transform("size") / g.key.transform("size")
d["lat_dec"] = (d.lat * 1e4).round().mod(10)


def within(col):
    num = den = 0.0
    for _, h in d.groupby(["album", "story_id"]):
        pos = h.loc[h.key, col].to_numpy(float); neg = h.loc[~h.key, col].to_numpy(float)
        if len(pos) and len(neg):
            cmp = pos[:, None] - neg[None, :]
            num += (cmp > 0).sum() + .5 * (cmp == 0).sum(); den += cmp.size
    return round(num / den, 3)


for col in ["dist_med", "dist_mean", "same_prev", "same_next", "poi_change_prev", "poi_change_next", "coord_count", "poi_share"]:
    print(col, within(col))
