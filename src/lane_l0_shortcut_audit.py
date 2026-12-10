"""Lane L0 — key-photo shortcut audit: everything NON-caption-text.

Question: top teams sit at implied highlights 74-81 vs our 46.5 — what signal
that is NOT caption text could they be exploiting for key_photo selection?

Audits (per brief):
  1. Position (album row order, in-story position, in-ts-order position)
  2. event_id lexical/numeric patterns, modulo buckets
  3. timestamp sub-second values, round-second, time-of-day, dow, Gap_from_prev
  4. lat/lng decimal patterns, clustering, POI/AOI category vs key rate
  5. Caption JSON STRUCTURE (fields present, key order, entity counts, byte
     length, whitespace, <HumanN> tag counts, facial_expression presence)
  6. Labels full key-rate table
  7. Combination check: HGB on structure-only features (no caption text),
     GroupKFold-by-album, pooled in-story AUC + per-feature lift table
  8. Manual 20-key vs 20-sibling-non-key GIST diff + vocabulary lift

Gates (from brief):
  - any feature cell with key-rate lift >= 3x base on >= 5% of photos
  - structure-only in-story AUC >= 0.65
    => PIVOT to that signal.

Run:  .venv/Scripts/python.exe -I -X utf8 src/lane_l0_shortcut_audit.py
Diagnostics only; writes nothing outside stdout.
"""

import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "train")

KEY = "Y"
SEC = {"s": 1, "m": 60, "h": 3600}


def banner(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


# ----------------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------------

def load_corpus():
    frames = []
    for f in sorted(os.listdir(TRAIN)):
        if not f.endswith(".txt"):
            continue
        d = pd.read_csv(
            os.path.join(TRAIN, f), sep="\t", dtype=str,
            keep_default_na=False, na_values=[],
        )
        d["album"] = f[:-4]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["is_key"] = (df["key_photo"] == KEY)
    df["story_key"] = df["album"] + "|" + df["story_id"]
    df["in_story"] = df["story_id"] != "Noise"
    return df


# ----------------------------------------------------------------------------
# Feature builders (all computed once, shared by univariate + HGB sections)
# ----------------------------------------------------------------------------

_TS_RE_CACHE = {}


def parse_ts(v):
    # Element-wise pd.Timestamp (pandas 3 mixed-resolution trap — AGENTS.md).
    try:
        return pd.Timestamp(v.strip())
    except Exception:
        return None


GAP_RE = re.compile(r"^(\d+)([smh])$")


def build_features(df):
    n = len(df)

    # --- event_id ----------------------------------------------------------
    m = df["event_id"].str.extract(r"^evt_(\d+)$", expand=False)
    df["evt_num"] = pd.to_numeric(m, errors="coerce")

    # --- timestamp ---------------------------------------------------------
    ts = [parse_ts(v) for v in df["timestamp"]]
    ok = [t is not None for t in ts]
    print(f"[ts] parsed {sum(ok)}/{n} timestamps")
    df["ts_ok"] = ok
    df["hour"] = [t.hour if t else np.nan for t in ts]
    df["dow"] = [t.dayofweek if t else np.nan for t in ts]
    df["sec"] = [t.second if t else np.nan for t in ts]
    df["minute"] = [t.minute if t else np.nan for t in ts]
    df["frac_us"] = [t.microsecond if t else np.nan for t in ts]
    df["tz_off_h"] = [
        (t.utcoffset().total_seconds() / 3600.0) if (t and t.utcoffset()) else np.nan
        for t in ts
    ]
    df["ns"] = [
        t.value if t else np.iinfo(np.int64).min for t in ts
    ]
    df["round_sec"] = (df["frac_us"] == 0)
    df["round_min"] = (df["frac_us"] == 0) & (df["sec"] == 0)
    df["frac_mod1000_0"] = (df["frac_us"] % 1000 == 0)
    df["frac_last_digit"] = (df["frac_us"] % 10).astype("Int64")

    # file-order delta vs stated gap (album-blocked; file order == evt order)
    delta_s = np.full(n, np.nan)
    ns = df["ns"].to_numpy()
    alb = df["album"].to_numpy()
    for i in range(1, n):
        if alb[i] == alb[i - 1] and ns[i - 1] != np.iinfo(np.int64).min \
                and ns[i] != np.iinfo(np.int64).min:
            delta_s[i] = (ns[i] - ns[i - 1]) / 1e9
    df["delta_prev_s"] = delta_s

    def gap_parse(v):
        if v == "-":
            return np.nan, "first"
        mm = GAP_RE.match(v)
        if mm:
            return int(mm.group(1)) * SEC[mm.group(2)], mm.group(2)
        return np.nan, "other"

    gp = [gap_parse(v) for v in df["Gap_from_prev"]]
    df["gap_s"] = [a for a, _ in gp]
    df["gap_unit"] = [b for _, b in gp]
    df["gap_log"] = np.log1p(df["gap_s"].fillna(0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = df["gap_s"] / df["delta_prev_s"]
    df["gap_mismatch"] = (
        df["gap_s"].notna() & df["delta_prev_s"].notna()
        & ((ratio < 0.8) | (ratio > 1.25))
    )

    # --- position ----------------------------------------------------------
    df["row_pos_frac"] = df.groupby("album").cumcount() / (
        df.groupby("album")["event_id"].transform("size") - 1
    )
    # position within timestamp-sorted album
    df["_ts_rank"] = df.groupby("album")["ns"].rank(method="first")
    asize = df.groupby("album")["event_id"].transform("size")
    df["ts_pos_frac"] = (df["_ts_rank"] - 1) / (asize - 1)
    df["row_eq_ts"] = (df["row_pos_frac"] == df["ts_pos_frac"])

    # in-story position (file order == ts order verified corpus-wide below)
    srows = df["in_story"].to_numpy()
    pos = np.full(n, np.nan)
    ssize = np.zeros(n, dtype=int)
    sdf = pd.DataFrame({
        "g": df["story_key"].to_numpy(), "i": np.arange(n),
    })
    for g, idx in sdf.groupby("g")["i"]:
        k = len(idx)
        for r, i in enumerate(idx):
            pos[i] = r / max(k - 1, 1)
            ssize[i] = k
    df["story_pos_frac"] = pos
    df["story_size"] = ssize
    df["story_pos_dec"] = np.floor(df["story_pos_frac"].fillna(-1) * 10).clip(-1, 9)
    df["story_first"] = df["story_pos_frac"] == 0.0
    df["story_last"] = df["story_pos_frac"] == 1.0
    # story position by story size (small vs large stories differ)
    df["story_small"] = df["story_size"] <= 10

    # --- location ----------------------------------------------------------
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lng"] = pd.to_numeric(df["lng"], errors="coerce")
    lat_raw = df["lat"].astype(str)
    lng_raw = df["lng"].astype(str)
    df["lat_dec"] = [
        len(v.split(".")[-1]) if "." in v else 0 for v in lat_raw
    ]
    df["lng_dec"] = [
        len(v.split(".")[-1]) if "." in v else 0 for v in lng_raw
    ]
    # grid rounding: multiple of 1e-4?
    df["lat_grid4"] = np.isclose((df["lat"] * 10000) % 1, 0, atol=1e-6)
    df["lng_grid4"] = np.isclose((df["lng"] * 10000) % 1, 0, atol=1e-6)

    def hav_km(lat1, lng1, lat2, lng2):
        R = 6371.0
        p1 = np.radians(lat1); p2 = np.radians(lat2)
        dp = p2 - p1; dl = np.radians(lng2 - lng1)
        a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
        return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    d_prev = np.full(n, np.nan)
    latv = df["lat"].to_numpy(); lngv = df["lng"].to_numpy()
    for i in range(1, n):
        if alb[i] == alb[i - 1]:
            d_prev[i] = hav_km(latv[i], lngv[i], latv[i - 1], lngv[i - 1])
    df["dist_prev_km"] = d_prev

    # distance to story centroid and POI centroid (oracle: true story)
    d_story = np.full(n, np.nan)
    d_poi = np.full(n, np.nan)
    for col_out, grp_col in ((d_story, "story_key"), (d_poi, "POI")):
        gdf = pd.DataFrame({"g": df[grp_col].to_numpy(), "la": latv, "lo": lngv})
        gdf = gdf[gdf["la"].notna()]
        cm = gdf.groupby("g")[["la", "lo"]].transform("mean")
        dd = hav_km(gdf["la"].to_numpy(), gdf["lo"].to_numpy(),
                    cm["la"].to_numpy(), cm["lo"].to_numpy())
        idx = gdf.index.to_numpy()
        col_out[idx] = dd
    df["dist_story_cent_km"] = d_story
    df["dist_poi_cent_km"] = d_poi

    # --- caption STRUCTURE -------------------------------------------------
    cap = df["Caption"].tolist()
    parsed = []
    nbad = 0
    for c in cap:
        try:
            parsed.append(json.loads(c))
        except Exception:
            parsed.append(None)
            nbad += 1
    print(f"[caption] json parsed {len(cap) - nbad}/{len(cap)}")

    top_orders = []
    n_top = []
    n_main = []
    n_human_main = []
    n_main_subkeys = []
    has_face = []
    n_scene = []
    n_rest = []
    rest_human_val = []
    gist = []
    title = []
    n_gist_human = []
    n_gist_goods = []
    canon_eq = []
    dbl_space = []
    cap_bytes = []
    for c, j in zip(cap, parsed):
        if j is None:
            for lst in (top_orders, n_top, n_main, n_human_main, n_main_subkeys,
                        has_face, n_scene, n_rest, rest_human_val, gist, title,
                        n_gist_human, n_gist_goods, canon_eq, dbl_space, cap_bytes):
                lst.append(np.nan)
            continue
        keys = list(j.keys())
        top_orders.append("|".join(keys))
        n_top.append(len(keys))
        me = j.get("<MAIN_ENTITY>", {})
        n_main.append(len(me))
        nh = 0
        nsub = 0
        face = 0
        for ek, ev in me.items():
            if re.match(r"^<Human\d+>$", str(ek)):
                nh += 1
            if isinstance(ev, dict):
                nsub += len(ev)
                if "facial_expression" in ev:
                    face += 1
        n_human_main.append(nh)
        n_main_subkeys.append(nsub)
        has_face.append(face)
        sc = j.get("<SCENE>", {})
        n_scene.append(len(sc) if isinstance(sc, dict) else 0)
        re_ = j.get("<REST_ENTITY>", {})
        re_ = re_ if isinstance(re_, dict) else {}
        n_rest.append(len(re_))
        rest_human_val.append(
            int(any(str(v).startswith("<Human") for v in re_.values()))
        )
        g = str(j.get("<GIST>", ""))
        t = str(j.get("<TITLE>", ""))
        gist.append(g)
        title.append(t)
        n_gist_human.append(len(re.findall(r"<Human\d+>", g)))
        n_gist_goods.append(len(re.findall(r"<Goods\d*>", g)))
        canon_eq.append(int(json.dumps(j) == c))
        dbl_space.append(int("  " in c))
        cap_bytes.append(len(c.encode("utf-8")))

    df["cap_key_order"] = top_orders
    df["cap_n_top"] = n_top
    df["cap_n_main"] = n_main
    df["cap_n_human_main"] = n_human_main
    df["cap_n_subkeys"] = n_main_subkeys
    df["cap_has_face"] = np.where(np.isnan(np.array(has_face, dtype=float)),
                                  np.nan, np.array(has_face, dtype=float) > 0)
    df["cap_n_scene"] = n_scene
    df["cap_n_rest"] = n_rest
    df["cap_rest_human"] = np.array(rest_human_val, dtype=float)
    df["cap_canon_eq"] = np.array(canon_eq, dtype=float)
    df["cap_dbl_space"] = np.array(dbl_space, dtype=float)
    df["cap_bytes"] = cap_bytes
    df["cap_gist_len"] = [len(g) if isinstance(g, str) else np.nan for g in gist]
    df["cap_title_len"] = [len(t) if isinstance(t, str) else np.nan for t in title]
    df["cap_n_gist_human"] = n_gist_human
    df["cap_n_gist_goods"] = n_gist_goods
    df["cap_title"] = title

    # title-group structure: first occurrence flag within story (oracle) and
    # within album (available at inference). NOTE: event_id strings collide
    # across albums (evt numbering restarts per album) — key on the row index.
    df["_title_grp_story"] = df["story_key"] + "||" + df["cap_title"].fillna("")
    df["_title_grp_album"] = df["album"] + "||" + df["cap_title"].fillna("")
    for out, grp in (("title_first_story", "_title_grp_story"),
                     ("title_first_album", "_title_grp_album")):
        first_idx = set()
        for _g, sub in df.groupby(grp, sort=False):
            first_idx.add(sub.index[0])
        df[out] = df.index.isin(first_idx).astype(float)
    df["title_dup_story"] = (
        df.groupby("_title_grp_story")["event_id"].transform("size") > 1
    ).astype(float)
    df["title_last_story"] = (
        df.groupby("_title_grp_story").cumcount()
        == df.groupby("_title_grp_story")["event_id"].transform("size") - 1
    ).astype(float)
    df["title_rank_frac"] = (
        df.groupby("_title_grp_story").cumcount()
        / df.groupby("_title_grp_story")["event_id"].transform("size").clip(lower=1)
    )
    df["title_dup_album"] = (
        df.groupby("_title_grp_album")["event_id"].transform("size") > 1
    ).astype(float)

    return df


# ----------------------------------------------------------------------------
# Univariate tables
# ----------------------------------------------------------------------------

def rate_table(df, col, min_n=60, base=None, gate_list=None, label=""):
    """Key-rate per value of a (categorical or binned) column."""
    d = df[df[col].notna()]
    g = d.groupby(col, observed=True).agg(
        n=("is_key", "size"), keys=("is_key", "sum"))
    g["rate"] = g["keys"] / g["n"]
    base = base if base is not None else df["is_key"].mean()
    g["lift"] = g["rate"] / base
    g["cov_pct"] = 100 * g["n"] / len(df)
    g = g[g["n"] >= min_n].sort_values("rate", ascending=False)
    print(f"\n--- key rate by {col} (base {base:.4f}, cells n>={min_n}) {label}")
    print(g.to_string(float_format=lambda v: f"{v:7.4f}"))
    hits = g[(g["lift"] >= 3.0) & (g["cov_pct"] >= 5.0)]
    if gate_list is not None and len(hits):
        for v, r in hits.iterrows():
            gate_list.append(f"{col}={v}: rate {r['rate']:.3f} "
                             f"lift {r['lift']:.2f}x cov {r['cov_pct']:.1f}%")
    return g


def numeric_decile_table(df, col, base=None, gate_list=None, q=10):
    d = df[df[col].notna()].copy()
    if d[col].nunique() < q:
        print(f"\n--- {col}: fewer than {q} distinct values, skipped deciles")
        return
    try:
        d["bin"] = pd.qcut(d[col], q, duplicates="drop")
    except Exception:
        print(f"\n--- {col}: qcut failed, skipped")
        return
    g = d.groupby("bin", observed=True).agg(
        n=("is_key", "size"), keys=("is_key", "sum"))
    g["rate"] = g["keys"] / g["n"]
    base = base if base is not None else df["is_key"].mean()
    g["lift"] = g["rate"] / base
    g["cov_pct"] = 100 * g["n"] / len(df)
    print(f"\n--- key rate by {col} deciles (base {base:.4f})")
    print(g.to_string(float_format=lambda v: f"{v:7.4f}"))
    hits = g[(g["lift"] >= 3.0) & (g["cov_pct"] >= 5.0)]
    if gate_list is not None and len(hits):
        for v, r in hits.iterrows():
            gate_list.append(f"{col}[{v}]: rate {r['rate']:.3f} "
                             f"lift {r['lift']:.2f}x cov {r['cov_pct']:.1f}%")


# ----------------------------------------------------------------------------
# In-story AUC
# ----------------------------------------------------------------------------

def instory_auc(score, is_key, group):
    """Pooled AUC over within-story (key, non-key) pairs, ties = 0.5."""
    d = pd.DataFrame({"s": np.asarray(score, dtype=float),
                      "k": np.asarray(is_key, dtype=bool),
                      "g": np.asarray(group)})
    if d["s"].isna().any():
        lo = d["s"].min()
        d["s"] = d["s"].fillna(lo - 1.0 if not math.isnan(lo) else 0.0)
    num = 0.0
    den = 0
    for _, sub in d.groupby("g", sort=False):
        k = sub["k"].to_numpy()
        if k.sum() == 0 or (~k).sum() == 0:
            continue
        r = sub["s"].rank(method="average").to_numpy()
        nk = int(k.sum())
        nn = int((~k).sum())
        num += (r[k].sum() - nk * (nk + 1) / 2.0)
        den += nk * nn
    return num / den if den else float("nan"), den


# ----------------------------------------------------------------------------
# HGB structure-only models
# ----------------------------------------------------------------------------

def hgb_audit(df, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import OrdinalEncoder

    base = df["is_key"].mean()

    num_avail = [
        "row_pos_frac", "ts_pos_frac", "gap_log", "hour", "dow", "frac_us",
        "round_sec", "round_min", "evt_num", "lat", "lng", "lat_dec",
        "lng_dec", "dist_prev_km", "dist_poi_cent_km", "cap_bytes",
        "cap_gist_len", "cap_title_len", "cap_n_top", "cap_n_main",
        "cap_n_human_main", "cap_n_subkeys", "cap_n_scene", "cap_n_rest",
        "cap_rest_human", "cap_canon_eq", "cap_dbl_space", "cap_n_gist_human",
        "cap_n_gist_goods", "title_first_album", "title_dup_album",
    ]
    cat_avail = ["Labels", "POI_cat", "AOI_cat", "gap_unit", "cap_key_order"]

    num_oracle = [
        "story_pos_frac", "story_size", "story_first", "story_last",
        "dist_story_cent_km", "title_first_story", "title_dup_story",
        "title_last_story", "title_rank_frac", "gap_mismatch",
    ]
    cat_oracle = ["story_type"]

    def run_model(name, num_cols, cat_cols, eval_mask):
        X = df[num_cols].astype(float).copy()
        for c in cat_cols:
            X[c] = df[c].astype(str)
        enc = OrdinalEncoder(handle_unknown="use_encoded_value",
                             unknown_value=np.nan,
                             encoded_missing_value=np.nan)
        cat_idx = [X.columns.get_loc(c) for c in cat_cols]
        groups = df["album"].to_numpy()
        y = df["is_key"].to_numpy()
        oof = np.full(len(df), np.nan)
        gk = GroupKFold(n_splits=5)
        for tr, te in gk.split(X, y, groups):
            Xtr = X.iloc[tr].copy()
            Xte = X.iloc[te].copy()
            if cat_cols:
                Xtr_c = enc.fit_transform(Xtr[cat_cols])
                Xte_c = enc.transform(Xte[cat_cols])
                Xtr = np.column_stack([
                    Xtr.drop(columns=cat_cols).to_numpy(), Xtr_c])
                Xte = np.column_stack([
                    Xte.drop(columns=cat_cols).to_numpy(), Xte_c])
            else:
                Xtr = Xtr.to_numpy(); Xte = Xte.to_numpy()
            clf = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.1, random_state=seed,
                categorical_features=(cat_idx if cat_cols else None),
            )
            clf.fit(Xtr, y[tr])
            oof[te] = clf.predict_proba(Xte)[:, 1]
        m = eval_mask.to_numpy()
        auc, npairs = instory_auc(oof[m], y[m], df["story_key"].to_numpy()[m])
        print(f"\n[{name}] structure-only HGB: pooled in-story AUC = "
              f"{auc:.4f}  ({npairs} pairs, eval rows {int(m.sum())})")
        # permutation importance on in-story AUC, single-feature sweep
        rows = []
        for c in num_cols:
            auc1, _ = instory_auc(df[c].to_numpy()[m], y[m],
                                  df["story_key"].to_numpy()[m])
            rows.append((c, auc1))
        for c in cat_cols:
            codes = df[c].astype("category").cat.codes.to_numpy().astype(float)
            auc1, _ = instory_auc(codes[m], y[m], df["story_key"].to_numpy()[m])
            rows.append((c, auc1))
        rows.sort(key=lambda r: -(r[1] if not math.isnan(r[1]) else -1))
        print(f"[{name}] single-feature in-story AUC (top 15):")
        for c, a in rows[:15]:
            print(f"    {c:24s} {a:.4f}")
        return auc, oof

    story_mask = df["in_story"]
    auc_avail, _ = run_model("AVAIL(no true-story, no story_type)",
                             num_avail, cat_avail, story_mask)
    all_num = num_avail + num_oracle
    all_cat = cat_avail + cat_oracle
    auc_oracle, oof_or = run_model("ORACLE(+ true story pos/size, story_type)",
                                   all_num, all_cat, story_mask)
    return auc_avail, auc_oracle, oof_or, base


# ----------------------------------------------------------------------------
# Manual GIST diff
# ----------------------------------------------------------------------------

STOP = set("""a an the and or of in on at to with for from by is are was were
be been being this that these those it its as her his their there here into
up down out over under while during through about against between she he
they them who whom which what when where why how all any both each few more
most other some such no nor not only own same so than too very can will just
s its' one two three""".split())

CAMERA_WORDS = [
    "blur", "blurry", "zoom", "zoomed", "wide", "close-up", "closeup",
    "close up", "close", "focus", "focused", "sharp", "pose", "posing",
    "smiling", "laughs", "laughing", "center", "centered", "middle",
    "crowd", "group", "camera", "phone", "screen", "mirror", "selfie",
    "candid", "mid-", "raises", "raising", "holding", "holds", "toast",
    "toasting", "cheers", "clap", "applause", "cake", "candles", "blows",
]


def gist_text(g):
    return re.sub(r"</?[A-Za-z]+\d*>", "", g)


def manual_gist_diff(df, n_pairs=20, seed=7):
    rng = np.random.RandomState(seed)
    d = df[df["in_story"] & df["cap_gist_len"].notna()]
    stories = d[d["is_key"]].groupby("story_key").size()
    stories = stories[stories >= 2].index.to_numpy().copy()
    rng.shuffle(stories)
    pairs = []
    seen = set()
    for g in stories:
        if len(pairs) >= n_pairs:
            break
        sub = d[d["story_key"] == g]
        kidx = sub.index[sub["is_key"]].to_numpy()
        nidx = sub.index[~sub["is_key"]].to_numpy()
        if len(kidx) == 0 or len(nidx) == 0:
            continue
        ki = rng.choice(kidx)
        ni = rng.choice(nidx)
        if ki in seen or ni in seen:
            continue
        seen.add(ki); seen.add(ni)
        pairs.append((ki, ni))
    print(f"\n--- manual diff: {len(pairs)} key vs sibling non-key "
          f"(TITLE | GIST, tags stripped)")
    for ki, ni in pairs:
        for tag, i in (("KEY  ", ki), ("sibl ", ni)):
            st = df.at[i, "story_key"]
            print(f"  [{tag}] {st} pos={df.at[i, 'story_pos_frac']:.2f} "
                  f"title={df.at[i, 'cap_title']!r}")
            print(f"        gist={gist_text(df.at[i, 'cap_gist'] or '')[:240]!r}")
        print()
    return pairs


def vocab_lift(df, min_count=25):
    from collections import Counter
    d = df[df["in_story"] & df["cap_gist"].notna()]
    ck, cn = Counter(), Counter()
    for g, k in zip(d["cap_gist"], d["is_key"]):
        toks = set(re.findall(r"[a-z']+", gist_text(str(g)).lower()))
        toks -= STOP
        (ck if k else cn).update(toks)
    nk, nn = sum(1 for v in d["is_key"] if v), int((~d["is_key"]).sum())
    rows = []
    for w, a in ck.items():
        b = cn.get(w, 0)
        if a + b < min_count:
            continue
        rk = (a + 1) / (nk + 2)
        rn = (b + 1) / (nn + 2)
        rows.append((w, a, b, rk / rn))
    rows.sort(key=lambda r: -r[3])
    print(f"\n--- GIST vocabulary: words over-represented in KEY gists "
          f"(min count {min_count}; doc-level presence)")
    for w, a, b, l in rows[:25]:
        print(f"    {w:18s} keys {a:4d}  nonkeys {b:4d}  lift {l:5.2f}x")
    print("    ... and over-represented in NON-KEY gists:")
    for w, a, b, l in sorted(rows, key=lambda r: r[3])[:25]:
        print(f"    {w:18s} keys {a:4d}  nonkeys {b:4d}  lift {l:5.2f}x")
    return rows


def camera_words(df):
    d = df[df["in_story"] & df["cap_gist"].notna()].copy()
    gt = d["cap_gist"].map(lambda g: gist_text(str(g)).lower())
    base = d["is_key"].mean()
    print(f"\n--- camera/quality/narrative words in GIST (base {base:.4f})")
    for w in CAMERA_WORDS:
        has = gt.str.contains(re.escape(w), regex=True)
        nk = int(has.sum())
        if nk < 30:
            continue
        rate = d["is_key"][has].mean()
        print(f"    {w:14s} n {nk:5d} ({100*nk/len(d):4.1f}%)  "
              f"key rate {rate:.4f}  lift {rate/base:5.2f}x")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    df = load_corpus()
    n = len(df)
    base_all = df["is_key"].mean()
    print(f"rows {n}  albums {df['album'].nunique()}  "
          f"stories {df.loc[df['in_story'], 'story_key'].nunique()}  "
          f"base key rate ALL {base_all:.4f}")
    ds = df[df["in_story"]]
    base_story = ds["is_key"].mean()
    print(f"story rows {len(ds)}  base key rate IN-STORY {base_story:.4f}")
    kps = ds[ds["is_key"]].groupby("story_key").size()
    print(f"stories with >=1 key: {len(kps)}; keys/story "
          f"mean {kps.mean():.2f} max {kps.max()} "
          f"(stories with keys / all stories {len(kps)}/"
          f"{ds['story_key'].nunique()})")

    df = build_features(df)

    # order-consistency checks
    print("\n--- order consistency")
    print("row order == ts order (album):",
          int(df["row_eq_ts"].sum()), "/", n)
    inv = 0
    for _, sub in df.groupby("album"):
        ns = sub["ns"].to_numpy()
        inv += int((np.diff(ns) < 0).sum())
    print("timestamp inversions within album file order:", inv)
    print("story_id reuse across albums:",
          int(df.groupby("story_id")["album"].nunique().max() > 1))

    gates = []

    # ---- 6. Labels + story_type -------------------------------------------
    banner("SECTION 6  Labels & story_type key-rate tables")
    rate_table(df, "Labels", gate_list=gates)
    rate_table(df, "story_type", gate_list=gates)
    rate_table(df, "POI_cat", gate_list=gates)
    rate_table(df, "AOI_cat", gate_list=gates)
    rate_table(df, "city", min_n=400, gate_list=gates)

    # ---- 1. Position --------------------------------------------------------
    banner("SECTION 1  Position features")
    numeric_decile_table(df, "row_pos_frac", gate_list=gates)
    numeric_decile_table(df, "ts_pos_frac", gate_list=gates)
    d = df[df["in_story"]]
    g = d.groupby("story_pos_dec", observed=True).agg(
        n=("is_key", "size"), keys=("is_key", "sum"))
    g["rate"] = g["keys"] / g["n"]
    g["lift"] = g["rate"] / base_story
    g["cov_pct"] = 100 * g["n"] / n
    print("\n--- key rate by in-story position DECILE (base "
          f"{base_story:.4f})")
    print(g.to_string(float_format=lambda v: f"{v:7.4f}"))
    for v, r in g.iterrows():
        if r["lift"] >= 3 and r["cov_pct"] >= 5:
            gates.append(f"story_pos_dec={v}: lift {r['lift']:.2f}x "
                         f"cov {r['cov_pct']:.1f}%")
    for col in ("story_first", "story_last", "story_small"):
        rate_table(df, col, min_n=200, gate_list=gates)
    numeric_decile_table(df, "story_size", gate_list=gates)
    rate_table(df, "title_first_story", min_n=200, gate_list=gates)
    rate_table(df, "title_first_album", min_n=200, gate_list=gates)
    rate_table(df, "title_dup_story", min_n=200, gate_list=gates)
    rate_table(df, "title_dup_album", min_n=200, gate_list=gates)
    rate_table(df, "title_last_story", min_n=200, gate_list=gates)
    dd = df[(df["title_dup_story"] == 1.0) & df["in_story"]]
    kd = dd["is_key"]
    nf = (dd["title_first_story"] == 1.0)
    nl = (dd["title_last_story"] == 1.0)
    print(f"\n--- within dup-title story rows (n={len(dd)}): key rate "
          f"first-occ {kd[nf].mean():.4f} (n={int(nf.sum())})  "
          f"middle {kd[~nf & ~nl].mean():.4f} (n={int((~nf & ~nl).sum())})  "
          f"last-occ {kd[nl].mean():.4f} (n={int(nl.sum())})")

    # ---- 2. event_id --------------------------------------------------------
    banner("SECTION 2  event_id patterns")
    numeric_decile_table(df, "evt_num", gate_list=gates)
    df["evt_last_digit"] = df["evt_num"] % 10
    rate_table(df, "evt_last_digit", min_n=300, gate_list=gates)
    for mod in (2, 3, 5, 7):
        df[f"evt_mod{mod}"] = df["evt_num"] % mod
        rate_table(df, f"evt_mod{mod}", min_n=300, gate_list=gates)

    # ---- 3. timestamp -------------------------------------------------------
    banner("SECTION 3  timestamp patterns")
    numeric_decile_table(df, "frac_us", gate_list=gates)
    df["frac_decile"] = pd.cut(df["frac_us"], bins=np.arange(0, 1e6 + 1, 1e5))
    rate_table(df, "frac_decile", min_n=300, gate_list=gates)
    df["frac_ld"] = df["frac_last_digit"].astype("float")
    rate_table(df, "frac_ld", min_n=300, gate_list=gates)
    rate_table(df, "round_sec", min_n=200, gate_list=gates)
    rate_table(df, "round_min", min_n=200, gate_list=gates)
    rate_table(df, "frac_mod1000_0", min_n=200, gate_list=gates)
    rate_table(df, "hour", min_n=300, gate_list=gates)
    rate_table(df, "dow", min_n=300, gate_list=gates)
    rate_table(df, "tz_off_h", min_n=300, gate_list=gates)
    rate_table(df, "gap_unit", min_n=200, gate_list=gates)
    numeric_decile_table(df, "gap_log", gate_list=gates)
    rate_table(df, "gap_mismatch", min_n=200, gate_list=gates)
    # microsecond drift fingerprint: corr(frac_us, row order) per album
    try:
        from scipy.stats import spearmanr
        cors = []
        for _, sub in df.groupby("album"):
            if len(sub) > 100:
                r = spearmanr(np.arange(len(sub)), sub["frac_us"].to_numpy())
                cors.append(float(r.statistic))
        cor_txt = (f"median {np.nanmedian(cors):+.4f}  "
                   f"min {np.nanmin(cors):+.4f}  max {np.nanmax(cors):+.4f}")
    except Exception as e:
        cor_txt = f"unavailable ({e})"
    print("\nfrac_us vs row-order Spearman per album: " + cor_txt)

    # ---- 4. location --------------------------------------------------------
    banner("SECTION 4  location patterns")
    rate_table(df, "lat_dec", min_n=300, gate_list=gates)
    rate_table(df, "lng_dec", min_n=300, gate_list=gates)
    rate_table(df, "lat_grid4", min_n=200, gate_list=gates)
    rate_table(df, "lng_grid4", min_n=200, gate_list=gates)
    numeric_decile_table(df, "dist_prev_km", gate_list=gates)
    numeric_decile_table(df, "dist_poi_cent_km", gate_list=gates)
    numeric_decile_table(df, "dist_story_cent_km", gate_list=gates)

    # ---- 5. caption structure ----------------------------------------------
    banner("SECTION 5  caption JSON STRUCTURE (not content)")
    print("top-level key orders (count):")
    print(df["cap_key_order"].value_counts().head(10).to_string())
    rate_table(df, "cap_key_order", min_n=200, gate_list=gates)
    rate_table(df, "cap_n_top", min_n=200, gate_list=gates)
    for col in ("cap_n_main", "cap_n_human_main", "cap_n_subkeys",
                "cap_n_scene", "cap_n_rest", "cap_rest_human",
                "cap_has_face", "cap_canon_eq", "cap_dbl_space"):
        rate_table(df, col, min_n=200, gate_list=gates)
    for col in ("cap_bytes", "cap_gist_len", "cap_title_len",
                "cap_n_gist_human", "cap_n_gist_goods"):
        numeric_decile_table(df, col, gate_list=gates)

    # ---- 8. manual GIST diff -------------------------------------------------
    banner("SECTION 8  manual GIST diff (20 key vs 20 sibling non-key)")
    df["cap_gist"] = [
        json.loads(c).get("<GIST>") if isinstance(c, str) else None
        for c in df["Caption"]
    ]
    manual_gist_diff(df)
    vocab_lift(df)
    camera_words(df)

    # ---- 7. HGB combination --------------------------------------------------
    banner("SECTION 7  structure-only HGB (no caption text), "
           "GroupKFold by album")
    try:
        auc_avail, auc_or, _, _ = hgb_audit(df)
    except ImportError as e:
        print("sklearn/scipy unavailable:", e)
        auc_avail = auc_or = float("nan")

    # ---- gates ----------------------------------------------------------------
    banner("GATE CHECK")
    print("base key rate (in-story): "
          f"{df.loc[df['in_story'], 'is_key'].mean():.4f}")
    print("\n[Gate A] feature cells with lift >= 3x on >= 5% of photos:")
    if gates:
        for g_ in gates:
            print("  PIVOT-CANDIDATE:", g_)
    else:
        print("  none")
    print("\n[Gate B] structure-only in-story AUC:")
    print(f"  AVAIL  model: {auc_avail:.4f}  "
          f"{'PIVOT (>=0.65)' if auc_avail >= 0.65 else 'below gate'}")
    print(f"  ORACLE model: {auc_or:.4f}  "
          f"{'PIVOT (>=0.65)' if auc_or >= 0.65 else 'below gate'}")


if __name__ == "__main__":
    main()
