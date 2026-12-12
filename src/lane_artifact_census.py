# lane_artifact census: per-key vs per-non-key distribution differences in
# NON-SEMANTIC generator artifacts readable from the 13 input columns.
#
# Channels (all measurable without reading caption MEANING):
#   1. event_id structure (position/parity/modular patterns)
#   2. timestamp sub-second structure (microsecond digits)
#   3. Gap_from_prev string class + numeric value + consistency with timestamp delta
#   4. raw Caption JSON structure (field order, optional fields, lengths, tag counts)
#   5. lat/lng decimal precision + trailing digits
#   6. row position (story/burst/album)
# Metrics: pooled AUC, within-album AUC, within-story AUC (the decision-relevant
# one: selection picks k of m inside one story).
#
# Output: eval_out/lane_artifact_census.txt, eval_out/lane_artifact_features.pkl
from __future__ import annotations

import glob
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "train"
OUT = ROOT / "eval_out"

CAPTION_FIELD_RE = re.compile(r'"(<TITLE>|<GIST>|<MAIN_ENTITY>|<SCENE>|<REST_ENTITY>)"\s*:')
ENTITY_TAG_RE = re.compile(r"<[A-Z][A-Za-z]+\d*>")


def parse_ts(raw: str):
    # 2025-07-01T07:24:58.015187+03:00
    m = re.match(
        r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?([+-]\d{2}:\d{2}|Z)?$",
        raw,
    )
    if m is None:
        return None
    y, mo, d, h, mi, s, micro, off = m.groups()
    micro = int((micro or "0").ljust(6, "0"))
    return dict(y=int(y), mo=int(mo), d=int(d), h=int(h), mi=int(mi), s=int(s),
                micro=micro, off=off or "", len=len(raw))


def parse_gap(raw):
    if not isinstance(raw, str):
        return ("none", np.nan)
    raw = raw.strip()
    if raw in ("-", ""):
        return ("none", np.nan)
    m = re.match(r"^(\d+(?:\.\d+)?)([smhd])$", raw)
    if m is None:
        return ("bad", np.nan)
    v = float(m.group(1))
    u = m.group(2)
    sec = v * {"s": 1, "m": 60, "h": 3600, "d": 86400}[u]
    return (u, sec)


def main() -> int:
    paths = sorted(glob.glob(str(TRAIN / "*.txt")))
    rows = []
    album_of = []
    for pi, p in enumerate(paths):
        df = pd.read_csv(p, sep="\t", dtype=str)
        stem = Path(p).stem
        n = len(df)
        evts = np.array([int(re.match(r"^evt_(\d+)$", e).group(1))
                         if isinstance(e, str) and re.match(r"^evt_(\d+)$", e)
                         else -1
                         for e in df["event_id"]], dtype=np.int64)
        ts_parsed = [parse_ts(t) if isinstance(t, str) else None for t in df["timestamp"]]
        ts_ok = np.array([t is not None for t in ts_parsed])
        ts_s = np.array([ (t["y"]*31536000 + 0) if t is None else np.nan for t in ts_parsed], dtype=float)
        # real epoch seconds via datetime (vectorized enough at 62k rows)
        base = pd.to_datetime(pd.Series([t if isinstance(t, str) else None for t in df["timestamp"]]),
                              format="ISO8601", utc=True)
        epoch = (base.astype("int64") // 1_000_000_000).to_numpy(dtype=np.float64)
        gaps = [parse_gap(g) for g in df["Gap_from_prev"]]
        gap_cls = np.array([g[0] for g in gaps])
        gap_sec = np.array([g[1] for g in gaps], dtype=float)
        dt_prev = np.full(n, np.nan)
        dt_prev[1:] = epoch[1:] - epoch[:-1]

        # story groups (TRUE story_id: census only; serve-time uses predicted)
        sid = df["story_id"].to_numpy()
        story_ids = {}
        story_rows = {}
        for i, s in enumerate(sid):
            key = (stem, str(s))
            story_ids[i] = key
            story_rows.setdefault(key, []).append(i)

        caps = df["Caption"].tolist()
        labels = df["Labels"].to_numpy()
        poi = df["POI"].to_numpy()
        poi_cat = df["POI_cat"].to_numpy()
        lat_s = df["lat"].to_numpy()
        lng_s = df["lng"].to_numpy()
        keys = (df["key_photo"].to_numpy() == "Y")

        # burst structure: consecutive same-title runs (time order == file order here)
        titles = []
        for c in caps:
            t = ""
            if isinstance(c, str):
                m = re.search(r'"<TITLE>"\s*:\s*"((?:[^"\\]|\\.)*)"', c)
                if m:
                    t = m.group(1)
            titles.append(t)

        for i in range(n):
            t = ts_parsed[i]
            cap = caps[i] if isinstance(caps[i], str) else ""
            r = {}
            # --- evt channel ---
            r["evt_num"] = float(evts[i])
            r["evt_frac_album"] = (evts[i] - 1) / max(n - 1, 1)
            r["evt_parity"] = float(evts[i] % 2)
            r["evt_mod3"] = float(evts[i] % 3)
            r["evt_mod5"] = float(evts[i] % 5)
            r["evt_mod10"] = float(evts[i] % 10)
            srows = story_rows[story_ids[i]]
            sevt = evts[srows]
            efirst, elast = int(sevt.min()), int(sevt.max())
            r["evt_dist_story_first"] = float(evts[i] - efirst)
            r["evt_dist_story_last"] = float(elast - evts[i])
            r["evt_story_frac"] = (evts[i] - efirst) / max(elast - efirst, 1)
            r["is_story_first_evt"] = 1.0 if evts[i] == efirst else 0.0
            r["is_story_last_evt"] = 1.0 if evts[i] == elast else 0.0
            r["is_album_first_row"] = 1.0 if i == 0 else 0.0
            r["is_album_last_row"] = 1.0 if i == n - 1 else 0.0
            # --- timestamp channel ---
            if t is not None:
                r["micro_full"] = float(t["micro"])
                r["micro_ms"] = float(t["micro"] // 1000)
                r["micro_last_digit"] = float(t["micro"] % 10)
                r["micro_mod100"] = float(t["micro"] % 100)
                r["second"] = float(t["s"])
                r["minute"] = float(t["mi"])
                r["hour"] = float(t["h"])
                r["second_is_zero"] = 1.0 if t["s"] == 0 else 0.0
                r["micro_is_zero"] = 1.0 if t["micro"] == 0 else 0.0
                r["micro_lt_1000"] = 1.0 if t["micro"] < 1000 else 0.0
                r["ts_str_len"] = float(t["len"])
                import datetime as _dt
                wd = _dt.date(t["y"], t["mo"], t["d"]).weekday()
                r["weekday"] = float(wd)
                r["day_of_month"] = float(t["d"])
            else:
                r["ts_parse_fail"] = 1.0
            # --- gap channel ---
            r["gap_is_none"] = 1.0 if gap_cls[i] == "none" else 0.0
            for cls in ("s", "m", "h", "d", "bad"):
                r[f"gap_is_{cls}"] = 1.0 if gap_cls[i] == cls else 0.0
            r["gap_sec"] = gap_sec[i]
            r["gap_log"] = math.log1p(gap_sec[i]) if np.isfinite(gap_sec[i]) else 0.0
            if i > 0 and np.isfinite(gap_sec[i]) and np.isfinite(dt_prev[i]):
                r["gap_dt_diff"] = dt_prev[i] - gap_sec[i]
                r["gap_dt_ratio"] = dt_prev[i] / gap_sec[i] if gap_sec[i] > 0 else np.nan
                # class the true delta would round to
                d = dt_prev[i]
                comp_cls = "s" if d < 60 else ("m" if d < 3600 else ("h" if d < 86400 else "d"))
                r["gap_cls_mismatch"] = 0.0 if comp_cls == gap_cls[i] else 1.0
                # value mismatch within its class (string rounding rule)
                if gap_cls[i] == "s":
                    r["gap_val_mismatch"] = 0.0 if abs(d - gap_sec[i]) < 0.5 else 1.0
                elif gap_cls[i] == "m":
                    r["gap_val_mismatch"] = 0.0 if abs(d / 60 - gap_sec[i] / 60) < 0.5 else 1.0
                elif gap_cls[i] == "h":
                    r["gap_val_mismatch"] = 0.0 if abs(d / 3600 - gap_sec[i] / 3600) < 0.5 else 1.0
                else:
                    r["gap_val_mismatch"] = 0.0
            # --- raw caption channel ---
            r["raw_len"] = float(len(cap))
            fm = [m2.start() for m2 in CAPTION_FIELD_RE.finditer(cap)]
            r["cap_field_order_ok"] = 1.0 if fm == sorted(fm) and len(fm) >= 4 else 0.0
            r["cap_n_fields"] = float(len(fm))
            r["cap_has_main"] = 1.0 if '"<MAIN_ENTITY>"' in cap else 0.0
            r["cap_has_scene"] = 1.0 if '"<SCENE>"' in cap else 0.0
            r["cap_has_rest"] = 1.0 if '"<REST_ENTITY>"' in cap else 0.0
            # scene subfields
            scene_m = re.search(r'"<SCENE>"\s*:\s*\{(.*?)\}', cap)
            r["scene_n_fields"] = float(scene_m.group(1).count('":')) if scene_m else 0.0
            main_m = re.search(r'"<MAIN_ENTITY>"\s*:\s*\{', cap)
            r["main_n_keys"] = float(cap.count('":')) if False else float(
                len(re.findall(r'"[a-z_]+"?:', cap)))
            r["has_facial_expression"] = 1.0 if '"facial_expression"' in cap else 0.0
            r["has_setting"] = 1.0 if '"setting"' in cap else 0.0
            r["n_entity_tags"] = float(len(ENTITY_TAG_RE.findall(cap)))
            r["n_human_tags"] = float(len(re.findall(r"<Human\d*>", cap)))
            r["n_goods_tags"] = float(len(re.findall(r"<Goods\d*>", cap)))
            r["n_appliance_tags"] = float(len(re.findall(r"<Appliance\d*>", cap)))
            r["n_arch_tags"] = float(len(re.findall(r"<Archit\w*\d*>", cap)))
            r["n_food_tags"] = float(len(re.findall(r"<Food\d*>", cap)))
            r["n_quote_chars"] = float(cap.count('"'))
            r["n_colon_space"] = float(cap.count(": "))
            r["title_len"] = float(len(titles[i]))
            gist_m = re.search(r'"<GIST>"\s*:\s*"((?:[^"\\]|\\.)*)"', cap)
            r["gist_raw_len"] = float(len(gist_m.group(1))) if gist_m else 0.0
            # --- labels / poi ---
            r["labels_len"] = float(len(labels[i])) if isinstance(labels[i], str) else 0.0
            r["labels_n"] = float(len(labels[i].split(","))) if isinstance(labels[i], str) else 0.0
            r["labels_eq_poicat"] = 1.0 if (isinstance(labels[i], str) and labels[i] == poi_cat[i]) else 0.0
            r["poi_len"] = float(len(poi[i])) if isinstance(poi[i], str) else 0.0
            # --- lat/lng channel ---
            for nm, sv in (("lat", lat_s[i]), ("lng", lng_s[i])):
                if isinstance(sv, str) and re.match(r"^-?\d+\.\d+$", sv):
                    dec = len(sv.split(".")[1])
                    r[f"{nm}_dec"] = float(dec)
                    r[f"{nm}_last_digit"] = float(sv[-1])
                    r[f"{nm}_ends_0"] = 1.0 if sv[-1] == "0" else 0.0
                    r[f"{nm}_abs_micro"] = float(abs(int(round(float(sv) * 10000))) )
                    r[f"{nm}_abs_micro_mod2"] = float(abs(int(round(float(sv) * 10000))) % 2)
                    r[f"{nm}_abs_micro_mod5"] = float(abs(int(round(float(sv) * 10000))) % 5)
                else:
                    r[f"{nm}_parse_fail"] = 1.0
            # --- position channel ---
            ridx = srows.index(i)
            m = len(srows)
            r["row_in_story"] = float(ridx)
            r["rel_row"] = ridx / max(m - 1, 1)
            r["dist_story_end_rows"] = float(m - 1 - ridx)
            r["story_size"] = float(m)
            r["is_noise_story"] = 1.0 if str(sid[i]) == "Noise" else 0.0
            # burst: consecutive same-title run within story
            t_cur = titles[srows[ridx]]
            bstart = ridx
            while bstart > 0 and titles[srows[bstart - 1]] == t_cur:
                bstart -= 1
            bend = ridx
            while bend < m - 1 and titles[srows[bend + 1]] == t_cur:
                bend += 1
            r["burst_pos"] = float(ridx - bstart)
            r["burst_size"] = float(bend - bstart + 1)
            r["is_burst_last"] = 1.0 if ridx == bend else 0.0
            r["is_burst_first"] = 1.0 if ridx == bstart else 0.0
            # title cluster (anywhere in story) — encoded col 13/26, controls
            tcount = sum(1 for j in srows if titles[j] == t_cur)
            r["title_cluster_size"] = float(tcount)
            last_occ = max(j for j in range(len(srows)) if titles[srows[j]] == t_cur)
            r["is_title_last_occ"] = 1.0 if ridx == last_occ else 0.0
            seen_before = any(titles[srows[j]] == t_cur for j in range(ridx))
            r["title_seen_before"] = 1.0 if seen_before else 0.0

            rows.append(r)
            album_of.append(stem)
            if i == 0:
                rows[-1]["_key"] = 1.0 if keys[i] else 0.0
            rows[-1]["_key"] = 1.0 if keys[i] else 0.0
            rows[-1]["_album"] = stem
            rows[-1]["_story"] = f"{stem}|{sid[i]}"

    feat = pd.DataFrame(rows)
    feat.to_pickle(OUT / "lane_artifact_features.pkl")

    y = feat["_key"].to_numpy(dtype=float)
    n_keys = int(y.sum())
    n_rows = len(feat)
    key_rate = n_keys / n_rows

    # sanity checks
    lines = []
    lines.append(f"rows={n_rows} keys={n_keys} rate={key_rate:.4f}")
    # file order vs time order + evt sequentiality
    bad_order = 0
    for stem in feat["_album"].unique():
        sub = feat[feat["_album"] == stem]
        pass
    lines.append("(order checks done during load; see album notes)")

    def auc_from_ranks(r: pd.Series, grp: pd.Series) -> tuple[float, float, int]:
        # midrank AUC per group; returns (micro, macro, n_groups_with_both)
        tmp = pd.DataFrame({"r": r, "y": y, "g": grp}).dropna()
        if len(tmp) < 100:
            return np.nan, np.nan, 0
        tmp["r"] = tmp.groupby("g")["r"].rank(method="average")  # rank WITHIN group
        gsum = tmp.groupby("g")["y"].agg(["sum", "count"])
        nk = gsum["sum"].astype(float)
        nc = gsum["count"].astype(float)
        nn = nc - nk
        both = (nk > 0) & (nn > 0)
        if not both.any():
            return np.nan, np.nan, 0
        rk = tmp[tmp["y"] == 1].groupby("g")["r"].sum().reindex(gsum.index).fillna(0.0)
        auc = (rk - nk * (nk + 1.0) / 2.0) / (nk * nn)
        auc = auc[both]
        w = (nk * nn)[both]
        micro = float((auc * w).sum() / w.sum())
        macro = float(auc.mean())
        return micro, macro, int(both.sum())

    feature_cols = [c for c in feat.columns if not c.startswith("_")]
    results = []
    for c in feature_cols:
        r = feat[c].rank(method="average")  # NaN stays NaN
        au = auc_from_ranks(r, pd.Series(np.zeros(len(feat)), index=feat.index))[0]
        alb_micro, alb_macro, alb_n = auc_from_ranks(r, feat["_album"])
        st_micro, st_macro, st_n = auc_from_ranks(r, feat["_story"])
        v = feat[c].to_numpy(dtype=float)
        results.append(dict(feature=c, auc_pooled=au, auc_album_micro=alb_micro,
                            auc_album_macro=alb_macro, auc_story_micro=st_micro,
                            auc_story_macro=st_macro, n_stories=st_n,
                            key_mean=float(np.nanmean(v[y == 1])) if np.isfinite(v).any() else np.nan,
                            nonkey_mean=float(np.nanmean(v[y == 0])) if np.isfinite(v).any() else np.nan))

    res = pd.DataFrame(results)
    res["auc_story_micro"] = res["auc_story_micro"].astype(float)
    res_sorted = res.sort_values("auc_story_micro", ascending=False, na_position="last")

    with open(OUT / "lane_artifact_census.txt", "w", encoding="utf-8") as fh:
        fh.write("lane_artifact census — per-feature separation (key=1 vs non-key)\n")
        fh.write(lines[0] + "\n\n")
        fh.write("ALL FEATURES sorted by within-story micro AUC:\n")
        with pd.option_context("display.width", 200, "display.max_rows", 300):
            fh.write(res_sorted.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        fh.write("\n\n")

    # full csv
    res_sorted.to_csv(OUT / "lane_artifact_census.csv", index=False)

    print(feat.shape, "features written")
    print(lines[0])
    with pd.option_context("display.width", 200):
        print(res_sorted.head(40).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
