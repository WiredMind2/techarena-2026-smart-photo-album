"""Do exact captions (or title+gist) recur across albums, and do recurring ones keep their key label?"""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
rows = []
for p in sorted((ROOT / "train").glob("*.txt")):
    df = pd.read_csv(p, sep="\t")
    cap = df.Caption.map(json.loads)
    rows.append(pd.DataFrame({"album": p.stem, "key": df.key_photo.eq("Y"), "noise": df.story_id.eq("Noise"),
                              "caption": df.Caption, "title": cap.map(lambda c: c.get("<TITLE>", "")),
                              "gist": cap.map(lambda c: c.get("<GIST>", ""))}))
d = pd.concat(rows, ignore_index=True)
for col in ["caption", "gist", "title"]:
    n_alb = d.groupby(col).album.transform("nunique")
    shared = n_alb > 1
    print(f"{col}: rows whose value appears in another album {shared.mean():.3f}")
    s = d[shared & ~d.noise]
    # leave-album-out: for each row, key rate of the same value in OTHER albums
    tot = s.groupby(col).key.agg(["sum", "count"])
    per = s.groupby([col, "album"]).key.agg(["sum", "count"]).reset_index()
    per = per.merge(tot, left_on=col, right_index=True, suffixes=("", "_all"))
    per["other_rate"] = (per.sum_all - per["sum"]) / (per.count_all - per["count"])
    x = s.merge(per[[col, "album", "other_rate"]], on=[col, "album"])
    print("   shared non-noise rows", len(x), "key rate", round(x.key.mean(), 3))
    print("   key rate when other albums' rate>0.5:", round(x[x.other_rate > .5].key.mean(), 3), len(x[x.other_rate > .5]),
          "| ==0:", round(x[x.other_rate == 0].key.mean(), 3), len(x[x.other_rate == 0]))
