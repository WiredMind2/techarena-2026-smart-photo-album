"""Structural tells of Noise photos in the caption JSON (per family): field shapes, detail length, title patterns."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
fam = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").groupby("album").fam.first()
rows = []
for p in sorted((ROOT / "train").glob("*.txt")):
    df = pd.read_csv(p, sep="\t")
    for r in df.itertuples():
        c = json.loads(r.Caption)
        me = c.get("<MAIN_ENTITY>", {}) or {}
        v = next(iter(me.values())) if me else {}
        detail = str(v.get("detail", "")) if isinstance(v, dict) else ""
        title = c.get("<TITLE>", "")
        gist = c.get("<GIST>", "")
        rows.append({"fam": fam[p.stem], "noise": r.story_id == "Noise",
                     "detail_words": len(detail.split()), "detail_has_cap": bool(re.match(r"[A-Z]", detail)),
                     "main_keys": ",".join(sorted(v.keys())) if isinstance(v, dict) else "",
                     "n_main": len(me), "n_rest": len(c.get("<REST_ENTITY>", {}) or {}),
                     "title_prefix": bool(re.match(r"^(Second shot|Tilted view|Close view|Wider view|Blurred view) of ", title)),
                     "gist_commas": gist.count(", "), "gist_starts_tag": gist.startswith("<"), "title_words": len(title.split()),
                     "scene_loc_words": len(str((c.get("<SCENE>", {}) or {}).get("location", "")).split()),
                     "label": r.Labels, "poicat": r.POI_cat})
R = pd.DataFrame(rows)
pd.set_option("display.width", 200)
for f, g in R.groupby("fam"):
    print(f"\n===== {f}: rows {len(g)}, noise {g.noise.mean():.3f}")
    for col in ["detail_words", "n_main", "n_rest", "gist_commas", "title_words", "scene_loc_words"]:
        t = g.groupby(g[col].clip(upper=8)).noise.agg(["size", "mean"])
        print(f"  {col}: " + " ".join(f"{k}:{int(s)}/{m:.2f}" for k, (s, m) in t.iterrows()))
    for col in ["detail_has_cap", "title_prefix", "gist_starts_tag"]:
        print(f"  {col}: " + str(g.groupby(col).noise.agg(['size', 'mean']).round(3).to_dict('index')))
    mk = g.groupby("main_keys").noise.agg(["size", "mean"]).sort_values("size", ascending=False).head(8)
    print("  main entity key sets:", mk.round(2).to_dict("index"))
