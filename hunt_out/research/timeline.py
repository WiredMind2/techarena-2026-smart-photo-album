"""Per album: does the Gap_from_prev string match the published timestamp delta? Key rate by match status."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
UNIT = {"s": 1, "m": 60, "h": 3600, "d": 86400}
fam = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").groupby("album").fam.first()


def gap_sec(s):
    m = re.fullmatch(r"(\d+)([smhd])", str(s))
    return (float(m.group(1)) * UNIT[m.group(2)], m.group(2)) if m else (np.nan, "-")


out = []
allrows = []
for p in sorted((ROOT / "train").glob("*.txt")):
    df = pd.read_csv(p, sep="\t")
    ts = np.array([pd.Timestamp(v).value for v in df.timestamp]) / 1e9
    dt = np.r_[np.nan, np.diff(ts)]
    g = df.Gap_from_prev.map(gap_sec)
    gs = np.array([a for a, _ in g]); unit = np.array([b for _, b in g])
    # tolerance: the string rounds to its unit
    tol = np.select([unit == "s", unit == "m", unit == "h", unit == "d"], [1.5, 60, 3600, 86400], np.nan)
    match = np.abs(dt - gs) <= tol
    key = (df.key_photo == "Y").to_numpy()
    out.append({"album": p.stem, "fam": fam[p.stem], "rows": len(df), "match": np.nanmean(match[1:]),
                "s_match": np.nanmean(match[unit == "s"]), "m_match": np.nanmean(match[unit == "m"]),
                "noise_frac": (df.story_id == "Noise").mean()})
    allrows.append(pd.DataFrame({"album": p.stem, "key": key, "match": match, "unit": unit, "dt": dt, "gs": gs,
                                 "noise": (df.story_id == "Noise").to_numpy()}))
o = pd.DataFrame(out)
print(o.round(3).to_string())
a = pd.concat(allrows)
a = a[~a.noise]
print(a.groupby(["unit", "match"]).key.agg(["size", "mean"]).round(3))
