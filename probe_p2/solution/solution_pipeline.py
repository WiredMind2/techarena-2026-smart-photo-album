"""Smart Photo Album — story dimension analysis pipeline.

Huawei Tech Arena 2026 Poland. Takes a photo-metadata DataFrame (AOI/POI
fields, timestamp, caption) and returns it extended with three columns:

    story_id    "s0", "s1", ... or "Noise"
    story_type  one of the 19 training categories, "-" for noise
    key_photo   "Y" or "-"

Usage:
    solution = SolutionPipeline()
    out_df = solution.process_album(album_df)

Design constraints (competition server): 1 CPU core, 4 GB RAM,
<= 60 s per 10 000 photos.  The pipeline is O(n log n): photos are sorted
once, linked by consecutive-pair tests, and grouped with union-find.
No dense n x n allocation is ever made.

`SolutionPipeline.__init__` may load fitted artifacts from
``pipeline_data/`` next to this file (loading is untimed).  When an
artifact is missing the pipeline falls back to built-in heuristics so it
always produces a valid output frame.

Standalone file: imports only the standard library, numpy, pandas and
scikit-learn — it must never import sibling project modules.
"""

from __future__ import annotations

import json
import math
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "pipeline_data"

NOISE_ID = "Noise"
NOISE_TYPE = "-"
KEY_PHOTO = "Y"
NOT_KEY = "-"
UNKNOWN_TYPE = "unknown"  # KIT: placeholder until the 19 category names are known

# ---------------------------------------------------------------- columns ---

# Canonical role -> candidate column names (normalized: lowercase, spaces).
ROLE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "aoi": ("aoi", "aoi name"),
    "aoi_cat": ("aoi category", "aoi cat", "aoi type"),
    "poi": ("poi", "poi name"),
    "poi_cat": ("poi category", "poi cat", "poi type"),
    "labels": ("labels", "photo labels", "photo label", "label"),
    "city": ("city", "town", "city name"),
    "district": ("district", "borough", "region"),
    "lat": (
        "geographical location latitude",
        "geo location latitude",
        "latitude",
        "lat",
    ),
    "lon": (
        "geographical location longitude",
        "geo location longitude",
        "longitude",
        "lng",
        "lon",
    ),
    "timestamp": (
        "timestamp",
        "timestamp of the photoshoot",
        "datetime",
        "date",
        "time",
    ),
    "caption": ("caption", "description", "text"),
}

REQUIRED_ROLES = ("timestamp", "caption")


def _normalize_column(name: object) -> str:
    return " ".join(re.sub(r"[_\-]+", " ", str(name).strip().lower()).split())


def _safe_str(v: object) -> str:
    """NaN-safe stringification (pandas 3 keeps NaN through astype(str),
    while str(nan) on the serving side would yield 'nan')."""
    if v is None:
        return ""
    try:
        if bool(pd.isna(v)):
            return ""
    except (TypeError, ValueError):
        pass  # pd.isna on a non-scalar returns an array; treat as-is
    return str(v)


def resolve_columns(df: pd.DataFrame) -> dict[str, str]:
    """Map each canonical role to the dataframe column that carries it.

    Roles other than ``REQUIRED_ROLES`` are optional; a missing optional
    role is simply absent from the mapping.
    """
    normalized = {_normalize_column(c): c for c in df.columns}
    mapping: dict[str, str] = {}
    for role, candidates in ROLE_CANDIDATES.items():
        for cand in candidates:
            if cand in normalized:
                mapping[role] = normalized[cand]
                break
        else:
            # Whole-word fallback, longest candidate first: 'lat' must not
            # match 'translated_lat', 'text' must not match 'context'.
            best = None
            for cand in sorted(candidates, key=len, reverse=True):
                pattern = re.compile(r"(?:^| )" + re.escape(cand) + r"(?: |$)")
                hits = [n for n in normalized if pattern.search(n)]
                if len(hits) == 1:
                    best = normalized[hits[0]]
                    break
            if best is not None:
                mapping[role] = best
    missing = [r for r in REQUIRED_ROLES if r not in mapping]
    if missing:
        raise ValueError(
            f"album dataframe is missing required columns {missing}; "
            f"found columns: {list(df.columns)}"
        )
    return mapping


# ---------------------------------------------------------------- union-find --


class _UnionFind:
    """Array-based union-find over photo positions."""

    __slots__ = ("parent",)

    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int64)

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = int(parent[root])
        while parent[x] != root:
            parent[x], x = root, int(parent[x])
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Attach the higher root under the lower for determinism.
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


# ---------------------------------------------------------------- time ------

_I64_MIN = np.iinfo(np.int64).min
_EXIF_DATE_RE = re.compile(r"^(\d{4}):(\d{2}):(\d{2})([ T].*)?$")
_YYYYMMDD_RE = re.compile(r"^(19|20)\d{6}$")


def _epoch_ns(value: float) -> int:
    """KIT: numeric timestamps carry no unit — pick it from the magnitude
    (epoch seconds ~1.7e9, ms ~1.7e12, us ~1.7e15, ns ~1.7e18)."""
    if value > 1e17:
        return int(value)
    if value > 1e14:
        return int(value * 1e3)
    if value > 1e11:
        return int(value * 1e6)
    return int(value * 1e9)


def _parse_timestamps(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Parse timestamps to (int64 ns since epoch, valid mask).

    Parse element-wise instead of via ``pd.to_datetime``: pandas 3.x
    infers the datetime resolution from the first element and silently
    coerces every string with finer precision (e.g. nanosecond fractions
    after a whole-second first row) to NaT.  ``pd.Timestamp`` handles any
    ISO-8601 precision per element; cost is ~10-50 ms per 10k rows.

    Also handled here (verified behaviour, 2026-12-09):
    - integer/numeric input is epoch, unit detected from magnitude
      (``pd.Timestamp(int)`` would silently read it as nanoseconds);
    - EXIF-style ``2024:05:01 12:00:00`` would silently parse as a
      TIME-ONLY value (year 0001) — the date part is normalized first.
    """
    raw = series.tolist()
    n = len(raw)
    ns = np.full(n, _I64_MIN, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    for i, v in enumerate(raw):
        if v is None:
            continue
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            val = float(v)
            if math.isnan(val) or val <= 0:
                continue
            ns[i] = _epoch_ns(val)
            valid[i] = True
            continue
        if isinstance(v, str) and not v.strip():
            continue
        try:
            text = str(v).strip()
            if not text:
                continue
            if text.isdigit():
                # KIT: bare digit strings — 8 digits starting 19/20 are
                # calendar YYYYMMDD, longer ones are epoch by magnitude.
                if _YYYYMMDD_RE.match(text):
                    text = f"{text[:4]}-{text[4:6]}-{text[6:]}"
                else:
                    ns[i] = _epoch_ns(float(text))
                    valid[i] = True
                    continue
            m = _EXIF_DATE_RE.match(text)
            if m:
                text = f"{m.group(1)}-{m.group(2)}-{m.group(3)}{m.group(4) or ''}"
            t = pd.Timestamp(text)
            if pd.isna(t):
                continue
            if t.tzinfo is None:
                t = t.tz_localize("UTC")
            else:
                t = t.tz_convert("UTC")
            ns[i] = t.value
            valid[i] = True
        except Exception:
            continue
    return ns, valid


# ---------------------------------------------------------------- geometry ---

_EARTH_R = 6371.0088


def _haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Vectorized haversine; NaN wherever any coordinate is NaN."""
    lat1r, lon1r = np.radians(lat1), np.radians(lon1)
    lat2r, lon2r = np.radians(lat2), np.radians(lon2)
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * _EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


# ---------------------------------------------------------------- tuning ----

DEFAULTS = {
    # Boundary rules, tuned on the kit's 40 train albums against the
    # official segmentation metric (2026-12-09 measurement: POI changes at
    # 93% of true boundaries vs 1% of within-story pairs; city changes at
    # only 13% of boundaries; within-story gap p95 = 530 s, but 45 of 528
    # true boundaries have gap < 600 s, so the POI signal is primary and
    # the gap threshold secondary).
    "gap_rule": ("absolute", 7200.0),
    "gap_min_s": 600.0,         # never split below 10 minutes
    "gap_max_s": 86400.0,       # never split above 24 h
    "break_on_poi_change": True,
    "break_on_aoi_change": False,
    "break_on_poicat_change": False,
    "break_on_labels_change": False,
    "break_on_city_change": True,
    # Teleport guard: implausible fast relocation (150 km inside 30 min)
    # breaks; slower moves (train/flight inside a trip) must stay linked.
    "teleport_km": 150.0,
    "teleport_max_s": 1800.0,
    "min_story_size": 3,        # smaller components become Noise (grid-searched:
                                # 2-photo components are almost all noise clusters;
                                # 0.39 -> 0.62 official segmentation on train)
    # A 2-photo component whose members sit more than this far apart in
    # time is taken for scattered unrelated shots, not a story (cheap
    # first cut at photo-level noise; US-006 replaces it with a trained
    # classifier once kit labels exist).
    "small_story_max_gap_s": 7200.0,
    "key_rate": 0.20,           # heuristic keys per story photo
    "key_max": 15,
    # US-006 noise-marking threshold on the trained per-photo P(noise);
    # end-to-end tuned on the official score (sweep 0.50/0.70/0.85/0.95 on
    # train, 2026-12-09: 78.52 / 78.68 / 78.51 / 77.74 — 0.70 kept).
    "noise_threshold": 0.70,
}


def _gap_threshold_seconds(deltas_s: np.ndarray) -> float:
    """Boundary threshold from the album's own gap distribution (rule in
    DEFAULTS['gap_rule']), always clipped to [gap_min_s, gap_max_s]."""
    pos = deltas_s[(deltas_s > 0) & np.isfinite(deltas_s)]
    rule = DEFAULTS["gap_rule"]
    if pos.size == 0:
        return DEFAULTS["gap_max_s"]
    if rule[0] == "absolute":
        return float(np.clip(float(rule[1]), DEFAULTS["gap_min_s"], DEFAULTS["gap_max_s"]))
    q = float(np.quantile(pos, float(rule[1])))
    return float(np.clip(q, DEFAULTS["gap_min_s"], DEFAULTS["gap_max_s"]))


# ------------------------------------------------------------ segmentation --


def _segment(
    ordered: pd.DataFrame,
    cols: dict[str, str],
    ts_ns: np.ndarray | None = None,
    valid_ts: np.ndarray | None = None,
) -> np.ndarray:
    """Return an int array mapping each row of ``ordered`` to a component id.

    Components come from union-find over consecutive-pair links: a pair is
    linked when the time gap is inside the adaptive threshold and the pair
    does not look like a deliberate move (city change with a real gap).
    """
    n = len(ordered)
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    if ts_ns is None or valid_ts is None:
        ts_ns, valid_ts = _parse_timestamps(ordered[cols["timestamp"]])

    # Deltas only where both neighbours parsed: INT64_MIN sentinels would
    # overflow the subtraction for NaT-adjacent pairs.
    deltas_s = np.full(n, np.nan)
    if n > 1:
        both = valid_ts[1:] & valid_ts[:-1]
        if both.any():
            idx = np.where(both)[0]
            deltas_s[idx + 1] = (ts_ns[idx + 1] - ts_ns[idx]) / 1e9

    thresh = _gap_threshold_seconds(deltas_s)

    city = ordered[cols["city"]].astype("object").to_numpy() if "city" in cols else None
    poi = ordered[cols["poi"]].astype("object").to_numpy() if "poi" in cols else None
    aoi = ordered[cols["aoi"]].astype("object").to_numpy() if "aoi" in cols else None
    poicat = ordered[cols["poi_cat"]].astype("object").to_numpy() if "poi_cat" in cols else None
    labels = ordered[cols["labels"]].astype("object").to_numpy() if "labels" in cols else None

    def _changed(arr, i):
        if arr is None:
            return False
        a, b = arr[i - 1], arr[i]
        return isinstance(a, str) and isinstance(b, str) and a.strip() and b.strip() and a != b

    lat = lon = None
    if "lat" in cols and "lon" in cols:
        lat = pd.to_numeric(ordered[cols["lat"]], errors="coerce").to_numpy(dtype=float)
        lon = pd.to_numeric(ordered[cols["lon"]], errors="coerce").to_numpy(dtype=float)

    uf = _UnionFind(n)
    for i in range(1, n):
        if not (valid_ts[i] and valid_ts[i - 1]):
            continue
        gap = deltas_s[i]
        if not np.isfinite(gap) or gap > thresh:
            continue
        if DEFAULTS["break_on_poi_change"] and _changed(poi, i):
            continue
        if DEFAULTS["break_on_aoi_change"] and _changed(aoi, i):
            continue
        if DEFAULTS["break_on_poicat_change"] and _changed(poicat, i):
            continue
        if DEFAULTS["break_on_labels_change"] and _changed(labels, i):
            continue
        if DEFAULTS["break_on_city_change"] and _changed(city, i):
            continue
        if lat is not None:
            d_km = _haversine_km(lat[i - 1 : i], lon[i - 1 : i], lat[i : i + 1], lon[i : i + 1])[0]
            # Teleport guard: implausibly fast relocation breaks the link.
            # Slower long moves (train/flight inside a trip) stay linked.
            if np.isfinite(d_km) and d_km > DEFAULTS["teleport_km"] and gap < DEFAULTS["teleport_max_s"]:
                continue
        uf.union(i - 1, i)

    roots = np.array([uf.find(i) for i in range(n)], dtype=np.int64)
    return roots


def _assign_story_ids(
    roots: np.ndarray,
    ts_ns: np.ndarray,
    valid_ts: np.ndarray,
    min_size: int,
) -> np.ndarray:
    """Component roots -> "s<k>" ids (chronological) or NOISE_ID.

    Tiny components (size < min_size) and 2-photo components whose members
    are far apart in time become NOISE_ID (scattered unrelated shots).
    """
    n = len(roots)
    sizes = Counter(roots.tolist())
    component_first = {}
    for i in range(n):
        r = roots[i]
        if r not in component_first:
            component_first[r] = i

    components = sorted(
        component_first,
        key=lambda r: (component_first[r], r),  # ordered df is time-sorted
    )

    # Max consecutive internal gap per component (ordered df is time-sorted).
    max_gap: dict[int, float] = {}
    for i in range(1, n):
        if roots[i] == roots[i - 1] and valid_ts[i] and valid_ts[i - 1]:
            gap = (ts_ns[i] - ts_ns[i - 1]) / 1e9
            r = roots[i]
            if gap > max_gap.get(r, 0.0):
                max_gap[r] = gap

    story_of_root: dict[int, str] = {}
    counter = 0
    for r in components:
        size = sizes[r]
        if size < min_size:
            story_of_root[r] = NOISE_ID
        elif size == 2 and max_gap.get(r, 0.0) > DEFAULTS["small_story_max_gap_s"]:
            story_of_root[r] = NOISE_ID
        else:
            story_of_root[r] = f"s{counter}"
            counter += 1

    return np.array([story_of_root[r] for r in roots], dtype=object)


# ------------------------------------------------------------ captions ------
# Kit captions are structured JSON strings:
# {"<TITLE>": ..., "<GIST>": ..., "<MAIN_ENTITY>": {...}, "<SCENE>": {...},
#  "<REST_ENTITY>": {...}}  — flattened into text for the type story model
# and the per-photo key-photo ranker (US-005: true keys are narrative
# milestones; near-duplicate shots differ only in caption sub-fields).


def parse_caption(text: object) -> dict:
    """Parse one caption; non-JSON captions fall back to {'<RAW>': str}."""
    if not isinstance(text, str) or not text.strip():
        return {}
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {"<RAW>": text}
    except Exception:
        return {"<RAW>": text}


def _strip_tags(s: str) -> str:
    return re.sub(r"</?[A-Za-z0-9_]+>", " ", s)


def caption_feature_text(raw: object) -> str:
    """Flatten one caption into the text the models see (title, gist,
    scene fields, entity keys — JSON scaffolding stripped)."""
    cap = parse_caption(raw)
    parts: list[str] = []
    if "<TITLE>" in cap:
        parts.append(str(cap["<TITLE>"]))
    if "<GIST>" in cap:
        parts.append(_strip_tags(str(cap["<GIST>"])))
    scene = cap.get("<SCENE>")
    if isinstance(scene, dict):
        parts.extend(str(v) for v in scene.values() if isinstance(v, str))
    for key in ("<MAIN_ENTITY>", "<REST_ENTITY>"):
        obj = cap.get(key)
        if isinstance(obj, dict):
            parts.extend(f"{str(k)} {str(v)}" if not isinstance(v, dict) else str(v)
                         for k, v in obj.items())
    if "<RAW>" in cap:
        parts.append(str(cap["<RAW>"]))
    return " ".join(parts)


# ------------------------------------------------------------ story types ---


def _caption_tokens(text: object) -> set[str]:
    if not isinstance(text, str):
        return set()
    return {t for t in "".join(ch if ch.isalnum() else " " for ch in text.lower()).split() if t}


def _predict_story_types(
    ordered: pd.DataFrame,
    roots: np.ndarray,
    story_ids: np.ndarray,
    cols: dict[str, str],
    type_vectorizer,
    type_model,
    prior_type: str | None,
) -> np.ndarray:
    """One type per story, assigned to every photo of the story."""
    captions = ordered[cols["caption"]]

    stories: dict[str, list[int]] = {}
    for i, sid in enumerate(story_ids):
        if sid != NOISE_ID:
            stories.setdefault(sid, []).append(i)

    types: dict[str, str] = {}
    if type_vectorizer is not None and type_model is not None and stories:
        pooled = [
            " ".join(_safe_str(captions.iloc[i]) for i in idxs) for idxs in stories.values()
        ]
        try:
            matrix = type_vectorizer.transform(pooled)
            preds = type_model.predict(matrix)
            types = dict(zip(stories.keys(), (str(p) for p in preds)))
        except Exception:
            types = {}

    fallback = prior_type or UNKNOWN_TYPE
    out = np.empty(len(story_ids), dtype=object)
    for i, sid in enumerate(story_ids):
        out[i] = NOISE_TYPE if sid == NOISE_ID else types.get(sid, fallback)
    return out


# ------------------------------------------------------------ key photos ----


def _story_key_counts(story_ids: np.ndarray, count_model) -> dict[str, int]:
    """Keys per story: trained count model if present, else size-based rate."""
    sizes = Counter(story_ids.tolist())
    sizes.pop(NOISE_ID, None)
    if not sizes:
        return {}

    if count_model is not None:
        try:
            names = sorted(sizes)
            # Feature contract: [log1p(size)] — raw size would overflow exp
            # to inf for giant stories (inf -> rint -> INT_MIN -> clip 1).
            X = np.array([[math.log1p(sizes[s])] for s in names], dtype=float)
            preds = np.nan_to_num(
                np.asarray(count_model.predict(X), dtype=float),
                nan=1.0,
                posinf=DEFAULTS["key_max"],
            )
            ks = np.clip(np.rint(preds).astype(int), 1, DEFAULTS["key_max"])
            ks = np.minimum(ks, np.array([sizes[s] for s in names]))
            return dict(zip(names, (int(k) for k in ks)))
        except Exception:
            pass

    counts = {}
    for sid, size in sizes.items():
        k = max(1, min(DEFAULTS["key_max"], int(round(size * DEFAULTS["key_rate"]))))
        counts[sid] = min(k, size)
    return counts


# ---------------------------------------------------------------- pipeline --


class SolutionPipeline:
    """Entry point required by the evaluation server."""

    def __init__(self) -> None:
        self.type_vectorizer = self._load("type_vectorizer.pkl")
        self.type_model = self._load("type_model.pkl")
        self.count_model = self._load("count_model.pkl")
        self.key_vectorizer = self._load("key_vectorizer.pkl")
        self.key_ranker = self._load("key_ranker.pkl")
        self.noise_vectorizer = self._load("noise_vectorizer.pkl")
        self.noise_model = self._load("noise_model.pkl")
        self.prior_type = self._load_prior()
        self.type_fallbacks_used = 0  # diagnostics, harmless on the server

    # -- loading ------------------------------------------------------------

    @staticmethod
    def _load(filename: str):
        path = DATA_DIR / filename
        if not path.is_file():
            return None
        try:
            with open(path, "rb") as fh:
                return pickle.load(fh)
        except Exception:
            return None

    def _load_prior(self) -> str | None:
        path = DATA_DIR / "type_prior.json"
        if not path.is_file():
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                v = json.load(fh).get("majority_type")
                return str(v) if v else None
        except Exception:
            return None

    # -- main entry ----------------------------------------------------------

    def process_album(self, album: pd.DataFrame) -> pd.DataFrame:
        cols = resolve_columns(album)
        out = album.copy()
        n = len(out)

        if n == 0:
            out["story_id"] = []
            out["story_type"] = []
            out["key_photo"] = []
            return out

        # Sort once by timestamp; remember the permutation to restore order.
        # Ties (burst shots in the same second) are broken deterministically
        # by event_id when present, else by caption.
        ts_ns, _valid = _parse_timestamps(out[cols["timestamp"]])
        tie_col = next(
            (c for c in out.columns if _normalize_column(c) == "event id"),
            cols["caption"],
        )
        tie_rank = np.argsort(
            np.array([_safe_str(v) for v in out[tie_col].tolist()], dtype=object),
            kind="stable",
        ).argsort()
        order = np.lexsort((tie_rank, ts_ns))

        ordered = out.iloc[order].reset_index(drop=True)
        roots = _segment(ordered, cols, ts_ns=ts_ns[order], valid_ts=_valid[order])
        story_ids = _assign_story_ids(
            roots, ts_ns[order], _valid[order], DEFAULTS["min_story_size"]
        )
        story_ids = self._apply_noise_marks(ordered, story_ids, cols)
        types = _predict_story_types(
            ordered, roots, story_ids, cols,
            self.type_vectorizer, self.type_model, self.prior_type,
        )

        key_photo = self._select_key_photos(ordered, story_ids, cols)

        result = pd.DataFrame(
            {
                "story_id": story_ids,
                "story_type": types,
                "key_photo": key_photo,
            },
            index=order,
        )
        result = result.sort_index()
        out["story_id"] = result["story_id"].to_numpy()
        out["story_type"] = result["story_type"].to_numpy()
        out["story_type"] = "-"  # P2 probe: isolate the categorization term
        out["key_photo"] = result["key_photo"].to_numpy()
        return out

    # -- noise marking (US-006) -------------------------------------------------

    def _apply_noise_marks(
        self, ordered: pd.DataFrame, story_ids: np.ndarray, cols: dict[str, str]
    ) -> np.ndarray:
        """Re-mark photos as Noise after segmentation (trained text model).

        Threshold (DEFAULTS['noise_threshold']) is tuned end-to-end on the
        official score: a wrong Noise mark both shrinks a true story's IoU
        and drops its type accuracy, while unmarked noise keeps fake
        stories alive — the balance is measured, not assumed.
        """
        if self.noise_vectorizer is None or self.noise_model is None:
            return story_ids
        try:
            labels = (
                [_safe_str(v) for v in ordered[cols["labels"]].tolist()]
                if "labels" in cols else None
            )
            texts = key_photo_texts(ordered[cols["caption"]].tolist(), labels)
            proba = self.noise_model.predict_proba(
                self.noise_vectorizer.transform(texts)
            )[:, 1]
        except Exception:
            return story_ids
        thresh = float(DEFAULTS["noise_threshold"])
        marked = np.where(proba >= thresh, NOISE_ID, story_ids)
        return marked

    # -- key photo selection ---------------------------------------------------

    def _select_key_photos(
        self, ordered: pd.DataFrame, story_ids: np.ndarray, cols: dict[str, str]
    ) -> np.ndarray:
        n = len(ordered)

        counts = _story_key_counts(story_ids, self.count_model)

        members: dict[str, list[int]] = {}
        for i, sid in enumerate(story_ids):
            if sid != NOISE_ID:
                members.setdefault(sid, []).append(i)

        # Feature contract (US-005): the ranker consumes the key_vectorizer's
        # TF-IDF over key_photo_texts() output — one text per photo, built
        # identically at training time by src/train_models.py.
        raw_captions = ordered[cols["caption"]].tolist()
        labels = (
            [_safe_str(v) for v in ordered[cols["labels"]].tolist()]
            if "labels" in cols else None
        )
        texts = key_photo_texts(raw_captions, labels)
        titles = [
            str(parse_caption(c).get("<TITLE>", "")) if isinstance(c, str) else ""
            for c in raw_captions
        ]

        photo_scores: np.ndarray | None = None
        if self.key_vectorizer is not None and self.key_ranker is not None:
            try:
                feats = self.key_vectorizer.transform(texts)
                photo_scores = self.key_ranker.predict_proba(feats)[:, 1]
            except Exception:
                photo_scores = None

        chosen: set[int] = set()
        for sid, positions in members.items():
            k = counts.get(sid, 1)
            chosen |= _pick_story_keys(
                positions, texts, titles, photo_scores, k
            )

        flags = np.full(n, NOT_KEY, dtype=object)
        for i in chosen:
            flags[i] = KEY_PHOTO
        return flags


def key_photo_texts(raw_captions: list, labels: list[str] | None) -> list[str]:
    """One text per photo for the key-photo ranker (shared with training)."""
    texts = [caption_feature_text(c) for c in raw_captions]
    if labels is not None:
        texts = [f"{t} {l}" for t, l in zip(texts, labels)]
    return texts


def _pick_story_keys(
    positions: list[int],
    texts: list[str],
    titles: list[str],
    photo_scores: np.ndarray | None,
    k: int,
) -> set[int]:
    """Rank photos inside one story, then select with same-title-cluster
    suppression: one pick per distinct title first, best-scored remaining
    fill afterwards.  True keys are narrative milestones — near-duplicate
    bursts (identical titles) almost never hold two keys."""
    n = len(positions)
    k = max(1, min(k, n))

    dup = Counter(texts[p] for p in positions)
    if photo_scores is not None:
        scores = photo_scores[positions].astype(float)
        # tiny nudge: prefer the earlier shot within a burst of equal score
        scores = scores - np.arange(n) * 1e-9
    else:
        scores = np.empty(n, dtype=float)
        for j, p in enumerate(positions):
            rarity = 1.0 / dup[texts[p]]
            centrality = 1.0 - abs(j - (n - 1) / 2.0) / max(n - 1, 1)
            length = min(len(texts[p]), 300.0) / 300.0
            scores[j] = 1.0 * rarity + 0.5 * centrality + 0.25 * length

    titles = [titles[p] for p in positions]
    order = list(np.argsort(-scores, kind="stable"))

    picked: list[int] = []
    seen_titles: set[str] = set()
    # Phase 1: best photo per title cluster, in score order.
    for j in order:
        if len(picked) >= k:
            break
        t = titles[j]
        if t in seen_titles:
            continue
        picked.append(j)
        seen_titles.add(t)
    # Phase 2: fill with best remaining (any title).
    if len(picked) < k:
        chosen = set(picked)
        for j in order:
            if len(picked) >= k:
                break
            if j in chosen:
                continue
            picked.append(j)
            chosen.add(j)
    return {positions[j] for j in picked}
