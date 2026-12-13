"""Templated albums: key rate of album-specific moments by their order of first appearance among the
story's album-specific moments (generic templates = (type, base) seen in >= 3 albums)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
d["tag"] = d.gist.str.extract(r"<(\w+?)\d+>", expand=False).fillna("-")
t = d[(d.fam == "template") & (d.true_story != "Noise")].copy()
nalb = t.groupby(["story_type", "base"]).album.transform("nunique")
t["generic"] = nalb >= 3
t["person"] = t.tag.isin(["Human", "Humans"])
mom = t.groupby(["album", "true_story", "base"], sort=False).agg(first=("idx", "min"), key=("key", "any"), generic=("generic", "first"),
                                                                 person=("person", "first"), tag=("tag", "first"), size=("key", "size"),
                                                                 type=("story_type", "first")).reset_index()
mom = mom.sort_values(["album", "true_story", "first"])
spec = mom[~mom.generic & ~mom.person].copy()
spec["order"] = spec.groupby(["album", "true_story"]).cumcount()
spec["nspec"] = spec.groupby(["album", "true_story"]).base.transform("size")
print("album-specific non-person moments:", len(spec), "key rate", round(spec.key.mean(), 3))
print("key rate by order of appearance:", spec.groupby(spec.order.clip(upper=7)).key.agg(["size", "mean"]).round(3).T.to_dict())
print("key rate by order (reverse):", spec.groupby((spec.nspec - 1 - spec.order).clip(upper=7)).key.agg(["size", "mean"]).round(3).T.to_dict())
print("\nby tag:", spec.groupby("tag").key.agg(["size", "mean"]).round(3).T.to_dict())
per = mom[mom.person].copy()
per["order"] = per.groupby(["album", "true_story"]).cumcount()
print("\npersons by order:", per.groupby(per.order.clip(upper=5)).key.agg(["size", "mean"]).round(3).T.to_dict())
gen = mom[mom.generic & ~mom.person]
print("generic non-person key rate", round(gen.key.mean(), 3), len(gen))
