"""Beat-level census: which beats (runs of one base title inside a true story) carry a key?

Within-story AUC per beat feature (pairs of key-beat vs non-key-beat in the same story).
"""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
UNIT = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def gap_sec(s):
    m = re.fullmatch(r"(\d+)([smhd])", str(s))
    return float(m.group(1)) * UNIT[m.group(2)] if m else np.nan


rows = []
for p in sorted((ROOT / "train").glob("*.txt")):
    df = pd.read_csv(p, sep="\t")
    cap = df.Caption.map(json.loads)
    df["title"] = cap.map(lambda c: c.get("<TITLE>", ""))
    df["gist"] = cap.map(lambda c: c.get("<GIST>", ""))
    df["nrest"] = cap.map(lambda c: len(c.get("<REST_ENTITY>", {}) or {}))
    df["nmain"] = cap.map(lambda c: len(c.get("<MAIN_ENTITY>", {}) or {}))
    df["scene_time"] = cap.map(lambda c: (c.get("<SCENE>", {}) or {}).get("time", ""))
    df["base"] = df.title.str.replace(PFX, "", regex=True)
    df["variant"] = df.title.str.contains(PFX)
    df["gsec"] = df.Gap_from_prev.map(gap_sec)
    ts = np.array([pd.Timestamp(v).value for v in df.timestamp]) / 1e9
    df["dt"] = np.r_[np.nan, np.diff(ts)]
    df["ts"] = ts
    df["album"] = p.stem
    df["row"] = np.arange(len(df))
    for sid, g in df[df.story_id != "Noise"].groupby("story_id", sort=False):
        beat_id = (g.base != g.base.shift()).cumsum().to_numpy()
        nb = beat_id.max()
        for b in range(1, nb + 1):
            h = g[beat_id == b]
            rows.append({
                "album": p.stem, "sid": sid, "type": g.story_type.iloc[0], "beat": b - 1, "nbeats": nb,
                "key": (h.key_photo == "Y").any(), "nkeys": int((h.key_photo == "Y").sum()),
                "size": len(h), "story_n": len(g), "story_k": int((g.key_photo == "Y").sum()),
                "gap_in": h.gsec.iloc[0], "dt_in": h.dt.iloc[0], "gap_in_cls": str(h.Gap_from_prev.iloc[0])[-1:],
                "gap_sum": h.gsec.iloc[1:].sum(), "dur": h.ts.iloc[-1] - h.ts.iloc[0],
                "gap_max_inside": h.gsec.iloc[1:].max() if len(h) > 1 else 0,
                "nvariant": int(h.variant.sum()), "frac_variant": h.variant.mean(),
                "first_is_variant": bool(h.variant.iloc[0]),
                "ndistinct_gist": h.gist.nunique(), "title_len": len(h.base.iloc[0]),
                "gist_len_mean": h.gist.str.len().mean(), "nrest_mean": h.nrest.mean(),
                "label": str(h.Labels.iloc[0]), "poi_change": h.POI.iloc[0] != g.POI.iloc[max(0, list(g.index).index(h.index[0]) - 1)],
                "base_repeats": int((g.base == h.base.iloc[0]).sum() > len(h)),
                "base_seen_before": bool(h.base.iloc[0] in set(g.base[g.index < h.index[0]])),
                "rel_pos": (b - 1) / max(1, nb - 1), "is_first": b == 1, "is_last": b == nb,
                "row_start": h.row.iloc[0], "tag": (re.search(r"<(\w+?)\d+>", h.gist.iloc[0]) or [None, "-"])[1],
            })
B = pd.DataFrame(rows)
B.to_pickle(ROOT / "eval_out/choice/beats.pkl")
print("beats", len(B), "key beats", int(B.key.sum()), "keys", int(B.nkeys.sum()), "beats with >1 key", int((B.nkeys > 1).sum()))


def within_auc(col):
    num = den = 0.0
    for _, g in B.groupby(["album", "sid"]):
        pos = g.loc[g.key, col].to_numpy(float); neg = g.loc[~g.key, col].to_numpy(float)
        pos = pos[~np.isnan(pos)]; neg = neg[~np.isnan(neg)]
        if len(pos) and len(neg):
            cmp = pos[:, None] - neg[None, :]
            num += (cmp > 0).sum() + .5 * (cmp == 0).sum(); den += cmp.size
    return num / den if den else np.nan


num_cols = ["size", "gap_in", "dt_in", "gap_sum", "dur", "gap_max_inside", "nvariant", "frac_variant", "ndistinct_gist",
            "title_len", "gist_len_mean", "nrest_mean", "rel_pos", "base_repeats", "beat"]
B["first_is_variant"] = B.first_is_variant.astype(float); B["base_seen_before"] = B.base_seen_before.astype(float)
B["poi_change"] = B.poi_change.astype(float); B["is_first"] = B.is_first.astype(float); B["is_last"] = B.is_last.astype(float)
fam = {a: f for a, f in pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").groupby("album").fam.first().items()}
B["fam"] = B.album.map(fam)
res = {}
for c in num_cols + ["first_is_variant", "base_seen_before", "poi_change", "is_first", "is_last"]:
    res[c] = round(within_auc(c), 3)
print(sorted(res.items(), key=lambda a: -abs(a[1] - .5)))
for f in ["template", "plain"]:
    sub = B[B.fam == f]
    print(f, "beats", len(sub), "key rate", round(sub.key.mean(), 3))
    print(sub.groupby("gap_in_cls").key.agg(["size", "mean"]).round(3).T.to_dict())
    print("size->key rate", sub.groupby(sub["size"].clip(upper=12)).key.mean().round(2).to_dict())
