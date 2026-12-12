# Structural probe: what does Gap_from_prev actually measure?
# Candidate definitions vs observed string:
#   d1: dt to previous ALBUM row
#   d2: dt to previous SAME-STORY row
#   d3: dt to previous SAME-POI row
#   d4: dt to previous KEY photo (album-wide)
#   d5: dt to previous same-STORY key
#   d6: dt from story start
# Also: gap_dt_diff decomposition by story-boundary / key / burst status.
from __future__ import annotations

import glob
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "train"


def parse_gap(raw):
    if not isinstance(raw, str):
        return (np.nan, "none")
    raw = raw.strip()
    if raw in ("-", ""):
        return (np.nan, "none")
    m = re.match(r"^(\d+(?:\.\d+)?)([smhd])$", raw)
    if m is None:
        return (np.nan, "bad")
    v = float(m.group(1))
    sec = v * {"s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]
    return (sec, m.group(2))


def main() -> int:
    rows = []
    for p in sorted(glob.glob(str(TRAIN / "*.txt"))):
        df = pd.read_csv(p, sep="\t", dtype=str)
        n = len(df)
        epoch = (pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
                 .astype("int64") // 1_000_000_000).to_numpy(dtype=np.float64)
        gap = np.array([parse_gap(g)[0] for g in df["Gap_from_prev"]])
        gap_cls = [parse_gap(g)[1] for g in df["Gap_from_prev"]]
        sid = df["story_id"].to_numpy()
        poi = df["POI"].to_numpy()
        keys = (df["key_photo"].to_numpy() == "Y")
        cap = df["Caption"].tolist()
        titles = []
        for c in cap:
            t = ""
            if isinstance(c, str):
                mm = re.search(r'"<TITLE>"\s*:\s*"((?:[^"\\]|\\.)*)"', c)
                if mm:
                    t = mm.group(1)
            titles.append(t)

        # hypothesis deltas
        d_album = np.full(n, np.nan); d_album[1:] = epoch[1:] - epoch[:-1]
        d_story = np.full(n, np.nan)
        d_poi = np.full(n, np.nan)
        d_key = np.full(n, np.nan)
        d_key_story = np.full(n, np.nan)
        d_story_start = np.full(n, np.nan)
        last_story_row = {}
        last_poi_row = {}
        last_key_row = -1
        last_key_story = {}
        story_start = {}
        for i in range(n):
            g = str(sid[i])
            if g in last_story_row:
                d_story[i] = epoch[i] - epoch[last_story_row[g]]
            else:
                story_start[g] = i
                d_story_start[i] = 0.0
            if g in story_start:
                d_story_start[i] = epoch[i] - epoch[story_start[g]]
            if poi[i] in last_poi_row:
                d_poi[i] = epoch[i] - epoch[last_poi_row[poi[i]]]
            if last_key_row >= 0:
                d_key[i] = epoch[i] - epoch[last_key_row]
            if g in last_key_story:
                d_key_story[i] = epoch[i] - epoch[last_key_story[g]]
            last_story_row[g] = i
            last_poi_row[poi[i]] = i
            if keys[i]:
                last_key_row = i
                last_key_story[g] = i

        for i in range(n):
            rows.append(dict(
                album=Path(p).stem, i=i, key=float(keys[i]), gap=gap[i],
                gcls=gap_cls[i], dt_album=d_album[i], dt_story=d_story[i],
                dt_poi=d_poi[i], dt_key=d_key[i], dt_key_story=d_key_story[i],
                dt_story_start=d_story_start[i],
                story_first=1.0 if str(sid[i]) not in last_key_story and i == story_start.get(str(sid[i]), -1) else 0.0,
                new_story=1.0 if i == story_start.get(str(sid[i]), -1) else 0.0,
                new_poi=1.0 if i > 0 and poi[i] != poi[i - 1] else 0.0,
                title=titles[i], sid=str(sid[i]),
            ))

    t = pd.DataFrame(rows)
    t.to_pickle(ROOT / "eval_out" / "lane_artifact_gap_probe.pkl")

    out = []
    def w(s=""):
        out.append(s)
        print(s)

    w("=== Gap_from_prev definition probe ===")
    # Which candidate reproduces gap exactly (within rounding of the class unit)?
    for name in ("dt_album", "dt_story", "dt_poi", "dt_key", "dt_key_story", "dt_story_start"):
        d = t[name].to_numpy()
        g = t["gap"].to_numpy()
        m = np.isfinite(d) & np.isfinite(g)
        dv, gv = d[m], g[m]
        exact = np.abs(dv - gv) < 0.5
        # rounding-aware: exact within half the unit implied by the string class
        cls = t.loc[m, "gcls"].to_numpy()
        unit = np.where(cls == "s", 1, np.where(cls == "m", 60, np.where(cls == "h", 3600, 86400)))
        # value implied by the string = gv; the string value rounded from dv?
        # string shows round(dv / unit) * unit -> compare
        implied = np.round(dv / unit) * unit
        round_match = np.abs(dv - implied) < 0.5 * unit
        same_cls = np.where(cls == "s", dv < 60, np.where(cls == "m", (dv >= 60) & (dv < 3600),
                            np.where(cls == "h", (dv >= 3600) & (dv < 86400), dv >= 86400)))
        w(f"{name:15s} n={m.sum():6d}  |d-g|<0.5s: {exact.mean():.4f}  "
          f"round-to-class-unit match: {round_match.mean():.4f}  class match: {np.mean(same_cls):.4f}")

    w("")
    w("=== gap_dt_diff (dt_album - gap) by structure ===")
    diff = t["dt_album"] - t["gap"]
    grp_new = t["new_story"] == 1
    grp_poi = t["new_poi"] == 1
    for name, mask in (("all", pd.Series(True, index=t.index)),
                       ("new_story", grp_new), ("same_story", ~grp_new),
                       ("new_poi", grp_poi), ("same_poi", ~grp_poi),
                       ("key", t["key"] == 1), ("nonkey", t["key"] == 0)):
        v = diff[mask & np.isfinite(diff)]
        w(f"{name:11s} n={len(v):6d} mean={v.mean():10.1f} p10={v.quantile(.1):10.1f} "
          f"p50={v.median():10.1f} p90={v.quantile(.9):10.1f}")

    w("")
    w("=== gap string class vs candidate class-mismatch rates (keys vs nonkeys) ===")
    # is gap string class = class(dt to prev story row)?
    d = t["dt_story"].to_numpy()
    g = t["gap"].to_numpy()
    m = np.isfinite(d) & np.isfinite(g)
    cls = t.loc[m, "gcls"].to_numpy().astype(object)
    dv, gv, ky = d[m], g[m], t.loc[m, "key"].to_numpy()
    comp = np.where(dv < 60, "s", np.where(dv < 3600, "m", np.where(dv < 86400, "h", "d")))
    mis = comp != cls
    w(f"story-dt class mismatch rate: all={mis.mean():.4f} keys={mis[ky==1].mean():.4f} nonkeys={mis[ky==0].mean():.4f}")

    # gap vs dt_story: exact equality?
    w(f"gap == dt_story exactly: {(np.abs(dv-gv)<1e-6).mean():.4f}")
    w(f"gap == dt_album exactly: {(np.abs((t['dt_album']-t['gap']).dropna())<1e-6).mean():.4f}")

    # ratio structure: gap / dt_story by class
    sub = t[np.isfinite(t["dt_story"]) & np.isfinite(t["gap"])].copy()
    sub["comp_cls"] = np.where(sub["dt_story"] < 60, "s",
                       np.where(sub["dt_story"] < 3600, "m",
                       np.where(sub["dt_story"] < 86400, "h", "d")))
    for cl in ("s", "m", "h", "d"):
        s2 = sub[sub["gcls"] == cl]
        if len(s2):
            ratio = s2["gap"] / s2["dt_story"]
            w(f"strclass {cl}: n={len(s2):6d} gap/dt_story p10={np.quantile(ratio,.1):.3f} "
              f"p50={np.quantile(ratio,.5):.3f} p90={np.quantile(ratio,.9):.3f}  "
              f"dt_story p50={s2['dt_story'].median():.0f}")

    w("")
    w("=== string class vs dt_story magnitude (the generator's class rule) ===")
    ct = pd.crosstab(pd.cut(sub["dt_story"], [0, 30, 45, 60, 90, 120, 300, 600, 1800, 3600, 7200, 86400, 1e9]),
                     sub["gcls"], normalize="index")
    w(ct.round(3).to_string())

    w("")
    w("=== story-start rows: what is their gap string? ===")
    ns = t[t["new_story"] == 1]
    w(f"new_story rows: {len(ns)}, gap-isnone: {(ns['gcls']=='none').mean():.3f}")
    v2 = ns["dt_album"] - ns["gap"]
    w(f"new_story dt_album-gap: p10={np.nanquantile(v2,.1):.0f} p50={np.nanquantile(v2,.5):.0f} p90={np.nanquantile(v2,.9):.0f}")
    # dt to previous row vs dt to previous story start (inter-story start cadence)
    t["story_ordinal"] = t.groupby("album").cumcount()
    w(f"new_story gap vs dt_album equal-count: {(np.abs(ns['dt_album']-ns['gap'])<1).sum()}/{len(ns)}")

    w("")
    w("=== keys by story position: are keys story-starts? ===")
    w(f"P(key | story start) = {ns['key'].mean():.4f}  vs base 0.0839")


    w("")
    w("=== examples (same_story rows, largest |diff|) ===")
    ss = t[~grp_new & np.isfinite(diff)].copy()
    ss["diff"] = diff[~grp_new & np.isfinite(diff)]
    ex = ss.reindex(ss["diff"].abs().sort_values(ascending=False).index).head(8)
    for _, r in ex.iterrows():
        w(f"album={r['album']} i={int(r['i'])} key={int(r['key'])} gap={r['gap']:.0f} "
          f"dt_album={r['dt_album']:.0f} dt_story={r['dt_story']:.0f} dt_poi={r['dt_poi']:.0f} "
          f"dt_key={r['dt_key']:.0f} title={r['title'][:40]!r}")

    w("")
    w("=== is gap the cadence BEFORE jitter? check gap vs NEXT dt (dt to following row) ===")
    # if timestamps were jittered after gap was written, gap should straddle
    # dt_album with symmetric error; asymmetric error = different definition
    nxt = t.groupby("album")["dt_album"].shift(-1)
    dnext = -nxt  # dt_album of the next row is prev->next; sign handled below
    # dt to next row:
    dt_next = np.full(len(t), np.nan)
    # rebuild quickly: dt_album shifted -1 within album = t[i+1]-t[i]
    dt_next_series = t.groupby("album")["dt_album"].shift(-1)
    diff_next = dt_next_series - t["gap"]
    v = diff_next[np.isfinite(diff_next)]
    w(f"dt_next - gap: mean={v.mean():.1f} p10={v.quantile(.1):.1f} p50={v.median():.1f} p90={v.quantile(.9):.1f}")

    (ROOT / "eval_out" / "lane_artifact_gap_probe.txt").write_text("\n".join(out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
