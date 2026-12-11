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
import hashlib
import time
import unicodedata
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


def _stable_ordinal(text: str, buckets: int) -> float:
    """Deterministic category hash -> ordinal in [0, buckets).  Identical at
    training and serving without a shared vocabulary file."""
    if not text:
        return 0.0
    h = int(hashlib.md5(text.strip().lower().encode("utf-8")).hexdigest(), 16)
    return float(h % buckets)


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
    "min_story_size": 4,        # smaller components become Noise (grid-searched:
                                # 2-3 photo components are almost all noise clusters;
                                # 3: 0.39->0.62 seg on train; 4: +0.93 ± 0.18 paired
                                # held-out total, > 2 SE — adopted 2026-12-09)
    # A 2-photo component whose members sit more than this far apart in
    # time is taken for scattered unrelated shots, not a story (cheap
    # first cut at photo-level noise; US-006 replaces it with a trained
    # classifier once kit labels exist).
    "small_story_max_gap_s": 7200.0,
    "key_rate": 0.20,           # heuristic keys per story photo
    "key_max": 15,
    # Global multiplier on the predicted per-story key counts (US-008):
    # selected by GroupKFold paired deltas against the official scorer.
    "key_count_mult": 1.0,
    # US-006 noise-marking threshold on the trained per-photo P(noise);
    # end-to-end tuned on the official score (sweep 0.50/0.70/0.85/0.95 on
    # train, 2026-12-09: 78.52 / 78.68 / 78.51 / 77.74 — 0.70 kept).
    "noise_threshold": 0.70,
    # Opus fix-first round (2026-12-09), each flag measured by paired CV
    # before adoption:
    "serve_flattened_type_text": False,  # True = fix the train/serve text skew
    "redissolve_after_noise": False,     # True = re-apply min_story_size after marking
    "noise_aware_keys": False,           # True = key score *= (1 - P(noise))
    # Album-level Dice-optimal key selection (US-009): with calibrated
    # probabilities, pick the top-m photos maximizing 2·Σp_top/(m+Σp_all)
    # instead of per-story counts. Requires the ranker fit WITHOUT
    # class_weight (see train_models.fit_key_ranker).
    "dice_optimal_keys": False,
    # Two-stage key ranker (US-009 item 6): stage 2 is an HGB over
    # story-relative features (stage-1 score, position, burst structure,
    # change flags, entity counts, noise proba).  Trained with OOF stage-1
    # scores (nested CV); serving uses the shipped stage-1 probabilities.
    "two_stage_keys": True,
    # Per-photo type classifier + soft vote per story (US-010); trained by
    # train_models.fit_type_photo_model (artifacts type_photo_*.pkl).
    "type_photo_voting": False,
    # Context-window key-ranker text (US-013): per-photo text gains the
    # previous/next photo's TITLE within the story — narrative milestones
    # are sequence-dependent and per-photo text is blind to that.
    "context_window_text": True,
    # Delta-text stage-2 features (US-013): tokens of this photo's GIST not
    # shared by its title-cluster siblings — the sibling-comparison signal
    # TF-IDF cannot express.  When False the columns are zeros (same width).
    "delta_text_features": True,
    # Burst-hierarchical key selection (US-011, Opus re-plan H1): stage-A
    # ranks title-bursts by P(burst holds a key) (burst_model.pkl), the
    # count model picks k bursts per story, and the shot within each chosen
    # burst is its LAST photo (measured 2x key lift, 2026-12-09).
    "burst_selection": False,
    # Learned boundary model + noise-first ordering (US-012 / E2): noise
    # marked BEFORE segmentation, links predicted by an HGB over
    # consecutive-pair features of the NON-NOISE SUBSEQUENCE (pairs span
    # marked rows).  Adopted 2026-12-09: +7.44 ± 0.84 paired CV,
    # seg 73.3 -> 95.84 (threshold sweep 0.5/0.35/0.65 all >2 SE, 0.5 kept).
    "learned_boundaries": True,
    "noise_first": True,
    "boundary_threshold": 0.5,
    # Lane FORENSIC adopted rule (2026-12-11, sharp_all_l025): soft bump on
    # stage-2 for rows whose TITLE/GIST contains a pre-registered
    # milestone-vocabulary token.  Paired CV +0.748 +/- 0.193 (>2 SE, 5/5
    # folds positive) — but the SERVER verdict was 76.1 vs 76.2 (P12,
    # Submission 58315): the bump is reverted to 0 by default per the
    # transfer-failure pattern (three consecutive CV-pass/serve-fail at
    # these margins).  Knob kept for the ledger; do not re-enable without
    # server evidence.
    "lex_sharp_bump": 0.0,
    # Lane T2 (2026-12-11/12): the cross-fitted column PASSED locally twice
    # (xfit +2.62, final-column re-gate +0.965) but P14 (Submission 58400)
    # scored 75.9 vs 76.2 on the server — the FOURTH transfer failure.  The
    # tf primary is disabled; the seam stays (the 31-column fallback is the
    # shipped behavior, byte-identical to the 76.2 build).  Do not re-enable
    # without server evidence.
    "tf_column": False,
}


class _TfSkip(RuntimeError):
    """Raised by _tf_scores when the projected transformer cost would not
    fit the album's serving budget — the caller falls back to the 31-column
    model instead of risking a latency DNF (which scores 0)."""

_LEX_TOKEN_RE = re.compile(r"[a-z0-9]+")
_LEX_SHARP = ("overexposed", "laughing", "smiles", "landscape", "orientation",
              "portrait", "detailed", "clapping", "pose", "selfie", "strings",
              "together", "toast")


def _lex_sharp_hit(title: str, gist: str) -> bool:
    ws = set(_LEX_TOKEN_RE.findall((gist or "").lower())) | set(
        _LEX_TOKEN_RE.findall((title or "").lower()))
    return any(w in ws for w in _LEX_SHARP)


# -- transformer seam (US-015, Lane T2) ---------------------------------------
# Pure-Python BERT WordPiece tokenizer — byte-identical logic to the parity-
# verified src/tf_tokenizer_py.py (100.00% id parity vs HF on all 57,784 real
# texts + adversarial extras; string parity vs the trainer's builder
# 52,374/52,374).  stdlib only; embedded so the zip stays standalone.

_TF_MAX_LEN = 96
_TF_BATCH = 32
_TF_CLS = "[CLS]"
_TF_SEP = "[SEP]"
_TF_PAD = "[PAD]"
_TF_UNK = "[UNK]"


def _tf_is_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(ch).startswith("C")


def _tf_is_whitespace(ch: str) -> bool:
    if ch in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(ch) == "Zs"


def _tf_is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _tf_is_cjk(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF or 0x2A700 <= cp <= 0x2B73F
        or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F
    )


def _tf_basic_tokenize(text: str) -> list[str]:
    cleaned = []
    for ch in text:
        if ch in ("\t", "\n", "\r") or _tf_is_whitespace(ch):
            cleaned.append(" ")
        elif _tf_is_control(ch):
            continue
        else:
            cleaned.append(ch)
    text = "".join(cleaned)
    text = unicodedata.normalize("NFD", text)
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if _tf_is_cjk(cp):
            out.extend([" ", ch, " "])
        elif ch == "\t" or ch == "\n" or ch == "\r":
            out.append(" ")
        elif _tf_is_control(ch):
            continue
        elif _tf_is_whitespace(ch):
            out.append(" ")
        else:
            out.append(ch)
    text = "".join(out).lower()
    text = "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )
    tokens: list[str] = []
    for split in text.split(" "):
        if not split:
            continue
        buf: list[str] = []
        for ch in split:
            if _tf_is_punctuation(ch):
                if buf:
                    tokens.append("".join(buf))
                    buf = []
                tokens.append(ch)
            else:
                buf.append(ch)
        if buf:
            tokens.append("".join(buf))
    return tokens


def _tf_wordpiece(word: str, vocab: dict[str, int]) -> list[str]:
    if len(word) > 100:
        return [_TF_UNK]
    pieces: list[str] = []
    start = 0
    while start < len(word):
        end = len(word)
        piece = None
        while start < end:
            sub = word[start:end]
            if start > 0:
                sub = "##" + sub
            if sub in vocab:
                piece = sub
                break
            end -= 1
        if piece is None:
            return [_TF_UNK]
        pieces.append(piece)
        start = end
    return pieces


class PyWordPieceTokenizer:
    """encode_batch(texts) -> (input_ids, attention_mask, token_type_ids)
    matching BertTokenizer(padding='max_length', truncation=True,
    max_length=96) for the uncased bert-tiny vocab."""

    def __init__(self, vocab_lines: list[str]):
        self.vocab = {tok: i for i, tok in enumerate(vocab_lines)}
        # memoized word -> piece ids (captions repeat vocabulary heavily;
        # behavior-identical to the parity-verified uncached version)
        self._word_ids: dict[str, list[int]] = {}

    def _word_to_ids(self, word: str) -> list[int]:
        cached = self._word_ids.get(word)
        if cached is None:
            cached = [self.vocab[p] for p in _tf_wordpiece(word, self.vocab)]
            self._word_ids[word] = cached
        return cached

    def encode(self, text: str) -> list[int]:
        ids = [self.vocab[_TF_CLS]]
        for word in _tf_basic_tokenize(text):
            ids.extend(self._word_to_ids(word))
        ids = ids[: _TF_MAX_LEN - 1]
        ids.append(self.vocab[_TF_SEP])
        ids += [self.vocab[_TF_PAD]] * (_TF_MAX_LEN - len(ids))
        return ids

    def encode_batch(self, texts: list[str]):
        rows = [self.encode(t) for t in texts]
        mask = [[1 if i != self.vocab[_TF_PAD] else 0 for i in r] for r in rows]
        tt = [[0] * _TF_MAX_LEN for _ in rows]
        return rows, mask, tt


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


def _redissolve_small_stories(story_ids: np.ndarray, min_size: int) -> np.ndarray:
    """Re-apply the size rule after noise marking: a story that lost members
    to Noise marking can drop below min_story_size — those dissolve."""
    counts = Counter(story_ids.tolist())
    counts.pop(NOISE_ID, None)
    dead = {sid for sid, n in counts.items() if n < min_size}
    if not dead:
        return story_ids
    return np.array([NOISE_ID if s in dead else s for s in story_ids], dtype=object)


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


# Lexicons from the L0 shortcut audit (2026-12-10, src/lane_l0_REPORT.md):
# defect words strongly anti-correlate with keys (0.04-0.22x), emotion/interaction
# words strongly mark keys (2.3-5.6x).  Counts feed the stage-2 ranker.
_DEFECT_WORDS = ("blurred", "tilted", "grainy", "focus", "screen", "blur")
_EMOTION_WORDS = ("laughing", "smiling", "pose", "toast", "selfie", "clap",
                  "laugh", "smile", "waving", "cheering")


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
    type_photo_vectorizer=None,
    type_photo_model=None,
    type_char_vectorizer=None,
) -> np.ndarray:
    """One type per story, assigned to every photo of the story."""
    captions = ordered[cols["caption"]]
    labels_col = (
        [_safe_str(v) for v in ordered[cols["labels"]].tolist()]
        if "labels" in cols else None
    )

    stories: dict[str, list[int]] = {}
    for i, sid in enumerate(story_ids):
        if sid != NOISE_ID:
            stories.setdefault(sid, []).append(i)

    types: dict[str, str] = {}
    if DEFAULTS["type_photo_voting"] and type_photo_vectorizer is not None \
            and type_photo_model is not None and stories:
        try:
            for sid, idxs in stories.items():
                photo_texts = [
                    f"{caption_feature_text(captions.iloc[i])} {labels_col[i]}"
                    if labels_col is not None else caption_feature_text(captions.iloc[i])
                    for i in idxs
                ]
                X = type_photo_vectorizer.transform(photo_texts)
                proba = type_photo_model.predict_proba(X)
                best = type_photo_model.classes_[int(np.argmax(proba.sum(axis=0)))]
                types[sid] = str(best)
        except Exception:
            types = {}
    if type_vectorizer is not None and type_model is not None and stories and \
            all(sid not in types for sid in stories):
        if DEFAULTS["serve_flattened_type_text"]:
            # Match training (train_models.fit_type_model pools flattened text).
            pooled = [
                " ".join(caption_feature_text(captions.iloc[i]) for i in idxs)
                for idxs in stories.values()
            ]
        else:
            pooled = [
                " ".join(_safe_str(captions.iloc[i]) for i in idxs) for idxs in stories.values()
            ]
        try:
            matrix = type_vectorizer.transform(pooled)
            if type_char_vectorizer is not None:
                from scipy.sparse import hstack as _hstack

                matrix = _hstack([matrix, type_char_vectorizer.transform(pooled)]).tocsr()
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


def _story_key_counts(story_ids: np.ndarray, count_model, ordered=None,
                      cols=None, ts_ns=None, valid_ts=None, noise_proba=None,
                      titles=None) -> dict[str, int]:
    """Keys per story: the trained count model (HGB-Poisson on the 6-feature
    contract, fit_count_model docstring) when the context is available, else
    the size-based rate.  The 6-feature contract needs the story context
    (POI/duration/type/noise/titles) — the call sites pass what they have;
    when absent, the rate fallback keeps the selection valid."""
    sizes = Counter(story_ids.tolist())
    sizes.pop(NOISE_ID, None)
    if not sizes:
        return {}

    counts = {}
    if count_model is not None and ordered is not None and cols is not None             and ts_ns is not None and valid_ts is not None and noise_proba is not None             and titles is not None:
        try:
            members: dict[str, list[int]] = {}
            for i, sid in enumerate(story_ids):
                if sid != NOISE_ID:
                    members.setdefault(sid, []).append(i)
            names = sorted(members)
            rows = []
            for sid in names:
                pos = members[sid]
                size = len(pos)
                poi_vals = (ordered[cols["poi"]].iloc[pos].astype(str)
                            if "poi" in cols else pd.Series([""] * size))
                poi_n = len(set(poi_vals) - {""})
                vts = [int(ts_ns[j]) for j in pos if valid_ts[j]]
                dur = (max(vts) - min(vts)) / 1e9 if len(vts) >= 2 else 0.0
                modal = (ordered[cols["labels"]].iloc[pos].astype(str).mode()
                         if "labels" in cols else pd.Series([""] * size))
                t_ord = int(hashlib.md5(
                    (modal.iloc[0] if len(modal) else "").lower().encode()
                ).hexdigest(), 16) % 19
                n_titles = len({titles[j] for j in pos} - {""})
                rows.append([
                    np.log1p(size),
                    float(poi_n),
                    np.log1p(max(dur, 0.0)),
                    float(t_ord),
                    float(np.mean(noise_proba[pos])),
                    float(n_titles),
                ])
            preds = np.nan_to_num(
                np.asarray(count_model.predict(np.array(rows, dtype=float)),
                           dtype=float),
                nan=1.0, posinf=DEFAULTS["key_max"],
            )
            preds = preds * float(DEFAULTS["key_count_mult"])
            ks = np.clip(np.rint(preds).astype(int), 1, DEFAULTS["key_max"])
            ks = np.minimum(ks, np.array([sizes[s] for s in names]))
            return dict(zip(names, (int(k) for k in ks)))
        except Exception:
            pass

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
        self.type_photo_vectorizer = self._load("type_photo_vectorizer.pkl")
        self.type_photo_model = self._load("type_photo_model.pkl")
        self.type_char_vectorizer = self._load("type_char_vectorizer.pkl")
        self.boundary_vectorizer = self._load("boundary_vectorizer.pkl")
        self.prior_type = self._load_prior()
        self.type_fallbacks_used = 0  # diagnostics, harmless on the server
        # eager init (Opus, 2026-12-12): the scorer times process_album only —
        # the ONNX session, vocab and boundary model must not land in the
        # first album's timed window.  The ORT import stays inside _tf_state's
        # try block (the standalone rule).
        self.boundary_model = self._load("boundary_model.pkl")
        self._tf_state()
        self.tf_skip_reason = ""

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
        self._album_t0 = time.perf_counter()  # the latency guard's album clock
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
        pre_marked = np.zeros(n, dtype=bool)
        if DEFAULTS["noise_first"] and self.noise_vectorizer is not None and self.noise_model is not None:
            try:
                raw_texts = ordered[cols["caption"]].tolist()
                sub_labels = ([_safe_str(v) for v in ordered[cols["labels"]].tolist()]
                              if "labels" in cols else None)
                noise_proba = self.noise_model.predict_proba(
                    self.noise_vectorizer.transform(key_photo_texts(raw_texts, sub_labels))
                )[:, 1]
                pre_marked = noise_proba >= float(DEFAULTS["noise_threshold"])
            except Exception:
                pre_marked = np.zeros(n, dtype=bool)

        boundary_model = getattr(self, "boundary_model", None)
        if boundary_model is False:
            boundary_model = None  # disabled sentinel: fall through to the rule path
        if boundary_model is None:
            boundary_model = self._load("boundary_model.pkl")
        if DEFAULTS["learned_boundaries"] and boundary_model is not None:
            roots = self._segment_learned(
                ordered, cols, ts_ns[order], _valid[order], pre_marked,
                boundary_model, self.type_vectorizer,
            )
        else:
            roots = _segment(ordered, cols, ts_ns=ts_ns[order], valid_ts=_valid[order])
        story_ids = _assign_story_ids(
            roots, ts_ns[order], _valid[order], DEFAULTS["min_story_size"]
        )
        story_ids[pre_marked] = NOISE_ID
        story_ids = self._apply_noise_marks(ordered, story_ids, cols)
        if DEFAULTS["redissolve_after_noise"]:
            story_ids = _redissolve_small_stories(story_ids, DEFAULTS["min_story_size"])
        types = _predict_story_types(
            ordered, roots, story_ids, cols,
            self.type_vectorizer, self.type_model, self.prior_type,
            getattr(self, "type_photo_vectorizer", None),
            getattr(self, "type_photo_model", None),
            getattr(self, "type_char_vectorizer", None),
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

        ts_cnt, valid_cnt = _parse_timestamps(ordered[cols["timestamp"]])
        sub_labels_cnt = ([_safe_str(v) for v in ordered[cols["labels"]].tolist()]
                          if "labels" in cols else None)
        noise_proba_cnt = None
        if self.noise_vectorizer is not None and self.noise_model is not None:
            try:
                noise_proba_cnt = self.noise_model.predict_proba(
                    self.noise_vectorizer.transform(
                        key_photo_texts(ordered[cols["caption"]].tolist(),
                                        sub_labels_cnt)))[:, 1]
            except Exception:
                noise_proba_cnt = None
        titles_cnt = [str(parse_caption(c).get("<TITLE>", "")) if isinstance(c, str) else ""
                      for c in ordered[cols["caption"]].tolist()]
        counts = _story_key_counts(
            story_ids, self.count_model, ordered=ordered, cols=cols,
            ts_ns=ts_cnt, valid_ts=valid_cnt, noise_proba=noise_proba_cnt,
            titles=titles_cnt)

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
        if DEFAULTS["context_window_text"]:
            texts = self._add_story_context(texts, titles, story_ids)

        photo_scores: np.ndarray | None = None
        s1_scores: np.ndarray | None = None
        if self.key_vectorizer is not None and self.key_ranker is not None:
            try:
                feats = self.key_vectorizer.transform(texts)
                photo_scores = self.key_ranker.predict_proba(feats)[:, 1]
                s1_scores = photo_scores.copy()
                if DEFAULTS["noise_aware_keys"] and self.noise_vectorizer is not None and self.noise_model is not None:
                    noise_proba = self.noise_model.predict_proba(
                        self.noise_vectorizer.transform(texts)
                    )[:, 1]
                    photo_scores = photo_scores * (1.0 - noise_proba)
            except Exception:
                photo_scores = None
        if DEFAULTS["two_stage_keys"] and photo_scores is not None:
            stage2 = self._stage2_scores(ordered, cols, story_ids, photo_scores)
            if stage2 is not None:
                photo_scores = stage2

        chosen: set[int] = set()
        s1_scores = photo_scores if photo_scores is not None else None
        if DEFAULTS["lex_sharp_bump"] > 0.0 and photo_scores is not None:
            bump = np.zeros(n)
            for j in range(n):
                if story_ids[j] == NOISE_ID:
                    continue
                gist = (str(parse_caption(raw_captions[j]).get("<GIST>", ""))
                        if isinstance(raw_captions[j], str) else "")
                if _lex_sharp_hit(titles[j], gist):
                    bump[j] = DEFAULTS["lex_sharp_bump"]
            if bump.any():
                photo_scores = photo_scores + bump
        if DEFAULTS["burst_selection"] and s1_scores is not None:
            chosen |= self._select_burst_keys(ordered, cols, story_ids, s1_scores)
        elif DEFAULTS["dice_optimal_keys"] and photo_scores is not None:
            chosen |= self._pick_dice_optimal(members, titles, photo_scores)
        else:
            for sid, positions in members.items():
                k = counts.get(sid, 1)
                chosen |= _pick_story_keys(
                    positions, texts, titles, photo_scores, k
                )

        flags = np.full(n, NOT_KEY, dtype=object)
        for i in chosen:
            flags[i] = KEY_PHOTO
        return flags


    # -- burst-hierarchical selection (US-011) -----------------------------------

    def _burst_feature_matrix(
        self,
        ordered: pd.DataFrame,
        cols: dict[str, str],
        story_ids: np.ndarray,
        s1_scores: np.ndarray,
    ) -> tuple[list[list[int]], np.ndarray]:
        """Bursts (title runs within predicted stories, time-ordered) and
        their feature rows.  MUST stay in sync with
        ``train_models.fit_burst_model`` (same order, same meaning)."""
        n = len(ordered)
        ts_ns, valid_ts = _parse_timestamps(ordered[cols["timestamp"]])
        raw = ordered[cols["caption"]].tolist()
        labels = ([_safe_str(v) for v in ordered[cols["labels"]].tolist()]
                  if "labels" in cols else [""] * n)

        try:
            noise_proba = self.noise_model.predict_proba(
                self.noise_vectorizer.transform(key_photo_texts(raw, labels))
            )[:, 1]
        except Exception:
            noise_proba = np.zeros(n)

        members: dict[str, list[int]] = {}
        for i, sid in enumerate(story_ids):
            if sid != NOISE_ID:
                members.setdefault(sid, []).append(i)

        all_bursts: list[list[int]] = []
        all_feats: list[list[float]] = []
        for sid, positions in members.items():
            pos = sorted(positions, key=lambda j: int(ts_ns[j]))
            m = len(pos)
            caps = [parse_caption(raw[j]) if isinstance(raw[j], str) else {} for j in pos]
            t_ids = [str(c.get("<TITLE>", "")) for c in caps]
            n_humans = [
                sum(1 for k in (c.get("<MAIN_ENTITY>") or {})
                    if str(k).startswith("<Human"))
                for c in caps
            ]
            # title runs = bursts
            bursts: list[list[int]] = []  # LOCAL story indices (0..m-1)
            for r in range(m):
                if bursts and t_ids[r] == t_ids[bursts[-1][-1]]:
                    bursts[-1].append(r)
                else:
                    bursts.append([r])
            n_bursts = len(bursts)
            seen_titles: set[str] = set()
            burst_start_ts = ts_ns[pos[bursts[0][0]]] if bursts else 0

            for b_idx, burst in enumerate(bursts):
                size = len(burst)
                first_j, last_j = pos[burst[0]], pos[burst[-1]]
                duration = (ts_ns[last_j] - ts_ns[first_j]) / 1e9 if valid_ts[first_j] and valid_ts[last_j] else 0.0
                prev_burst_last = pos[bursts[b_idx - 1][-1]] if b_idx > 0 else None
                next_burst_first = pos[bursts[b_idx + 1][0]] if b_idx + 1 < n_bursts else None
                gap_prev = (ts_ns[first_j] - ts_ns[prev_burst_last]) / 1e9 if prev_burst_last is not None and valid_ts[first_j] and valid_ts[prev_burst_last] else 0.0
                gap_next = (ts_ns[next_burst_first] - ts_ns[last_j]) / 1e9 if next_burst_first is not None and valid_ts[last_j] and valid_ts[next_burst_first] else 0.0
                s_vals = s1_scores[[pos[r] for r in burst]]
                modal_label = Counter(labels[pos[r]] for r in burst).most_common(1)[0][0]
                seen_before = 1.0 if t_ids[burst[0]] in seen_titles else 0.0
                seen_titles.add(t_ids[burst[0]])

                all_bursts.append([pos[r] for r in burst])  # global row indices
                all_feats.append([
                    math.log1p(size),
                    math.log1p(max(duration, 0.0)),
                    math.log1p(max(gap_prev, 0.0)),
                    math.log1p(max(gap_next, 0.0)),
                    b_idx / max(n_bursts - 1, 1),
                    1.0 if b_idx == 0 else 0.0,
                    1.0 if b_idx == n_bursts - 1 else 0.0,
                    float(s_vals.max()),
                    float(s_vals.mean()),
                    float(s_vals.std() or 0.0),
                    float(np.mean([n_humans[r] for r in burst])),
                    float(noise_proba[[pos[r] for r in burst]].mean()),
                    _stable_ordinal(modal_label, 16),
                    seen_before,
                    math.log1p(max((ts_ns[first_j] - burst_start_ts) / 1e9, 0.0)) if valid_ts[first_j] else 0.0,
                ])
        return all_bursts, np.array(all_feats, dtype=float) if all_feats else np.zeros((0, 15))

    def _select_burst_keys(
        self,
        ordered: pd.DataFrame,
        cols: dict[str, str],
        story_ids: np.ndarray,
        s1_scores: np.ndarray,
    ) -> set[int]:
        """Burst-hierarchical selection: top-k bursts per story by
        P(burst holds a key), the shot within each chosen burst is its
        LAST photo (measured 2x key lift)."""
        model = getattr(self, "burst_model", None)
        if model is False:
            return set()  # disabled sentinel
        if model is None:
            path = DATA_DIR / "burst_model.pkl"
            if not path.is_file():
                return set()
            try:
                with open(path, "rb") as fh:
                    model = pickle.load(fh)
            except Exception:
                return set()

        bursts, feats = self._burst_feature_matrix(ordered, cols, story_ids, s1_scores)
        if not bursts:
            return set()
        proba = model.predict_proba(feats)[:, 1]

        story_of_burst = []
        for burst in bursts:
            story_of_burst.append(story_ids[burst[0]])
        chosen: set[int] = set()
        per_story: dict[str, list[int]] = {}
        for b_idx, sid in enumerate(story_of_burst):
            per_story.setdefault(sid, []).append(b_idx)
        ts_cnt, valid_cnt = _parse_timestamps(ordered[cols["timestamp"]])
        sub_labels_cnt = ([_safe_str(v) for v in ordered[cols["labels"]].tolist()]
                          if "labels" in cols else None)
        noise_proba_cnt = None
        if self.noise_vectorizer is not None and self.noise_model is not None:
            try:
                noise_proba_cnt = self.noise_model.predict_proba(
                    self.noise_vectorizer.transform(
                        key_photo_texts(ordered[cols["caption"]].tolist(),
                                        sub_labels_cnt)))[:, 1]
            except Exception:
                noise_proba_cnt = None
        titles_cnt = [str(parse_caption(c).get("<TITLE>", "")) if isinstance(c, str) else ""
                      for c in ordered[cols["caption"]].tolist()]
        counts = _story_key_counts(
            story_ids, self.count_model, ordered=ordered, cols=cols,
            ts_ns=ts_cnt, valid_ts=valid_cnt, noise_proba=noise_proba_cnt,
            titles=titles_cnt)
        for sid, b_idxs in per_story.items():
            k = counts.get(sid, 1)
            b_idxs_sorted = sorted(b_idxs, key=lambda b: -proba[b])
            for b in b_idxs_sorted[:k]:
                chosen.add(bursts[b][-1])  # the LAST shot of the chosen burst
        return chosen

    def _add_story_context(
        self,
        texts: list[str],
        titles: list[str],
        story_ids: np.ndarray,
    ) -> list[str]:
        """Append the previous/next photo's TITLE within the story to each
        photo's text (narrative context for the key ranker).  ``story_ids``
        and ``texts``/``titles`` follow the same (time-sorted) row order."""
        members: dict[str, list[int]] = {}
        for i, sid in enumerate(story_ids):
            if sid != NOISE_ID:
                members.setdefault(sid, []).append(i)
        out = list(texts)
        for positions in members.values():
            for r, j in enumerate(positions):
                prev_t = titles[positions[r - 1]] if r > 0 else ""
                next_t = titles[positions[r + 1]] if r + 1 < len(positions) else ""
                out[j] = f"{texts[j]} | PREV {prev_t} | NEXT {next_t}"
        return out

    # -- transformer ranker input builder (US-014 / L1) ---------------------------

    def build_ranker_inputs(
        self,
        ordered: pd.DataFrame,
        cols: dict[str, str],
        story_ids: np.ndarray,
    ) -> list[str]:
        """Per-shot transformer input strings.  Train and serve MUST share
        this.  Format: "{TITLE} . {GIST} | ctx prev: {prev burst title} ;
        next: {next burst title} ; diff: {GIST tokens not shared by the
        shot's title-cluster siblings}" — the sibling-delta clause is where
        burst shots differ (siblings differ by one GIST clause; keys are the
        sole key of their burst)."""
        n = len(ordered)
        ts_ns, valid_ts = _parse_timestamps(ordered[cols["timestamp"]])
        raw = ordered[cols["caption"]].tolist()
        caps = [parse_caption(c) if isinstance(c, str) else {} for c in raw]
        titles = [str(c.get("<TITLE>", "")) for c in caps]
        gists = [str(c.get("<GIST>", "")) for c in caps]
        # Training parity (Opus finding, tf-text parity check): the trainer
        # tokenizes gists with the ASCII regex below — _caption_tokens
        # (unicode isalnum) diverges on non-ASCII gists ("café" → {café}
        # vs {caf}) and would skew the diff: clause at serve.
        gist_tokens = [set(re.findall(r"[a-z0-9]+", g.lower())) for g in gists]

        members: dict[str, list[int]] = {}
        for i, sid in enumerate(story_ids):
            if sid != NOISE_ID:
                members.setdefault(sid, []).append(i)

        result = [""] * n
        for sid, positions in members.items():
            pos = sorted(positions, key=lambda j: int(ts_ns[j]))
            # bursts: runs of consecutive same-title shots (time order)
            bursts: list[list[int]] = []
            burst_title: list[str] = []
            for j in pos:
                if bursts and burst_title[-1] == titles[j]:
                    bursts[-1].append(j)
                else:
                    bursts.append([j])
                    burst_title.append(titles[j])
            burst_idx_of = {}
            for b_idx, b in enumerate(bursts):
                for j in b:
                    burst_idx_of[j] = b_idx
            rows_by_title: dict[str, set[int]] = {}
            for j in pos:
                rows_by_title.setdefault(titles[j], set()).add(j)

            for b_idx, b in enumerate(bursts):
                prev_t = burst_title[b_idx - 1] if b_idx > 0 else ""
                next_t = burst_title[b_idx + 1] if b_idx + 1 < len(bursts) else ""
                for j in b:
                    siblings: set[str] = set()
                    for other_j in rows_by_title.get(titles[j], ()):
                        if other_j != j:
                            siblings |= gist_tokens[other_j]
                    delta = sorted(gist_tokens[j] - siblings)[:12]
                    ctx = (f"prev: {prev_t} ; next: {next_t} ; "
                           f"diff: {' '.join(delta)}")
                    result[j] = f"{titles[j]} . {gists[j]} | ctx {ctx}"
        # Noise rows: bare body (no context)
        for j in range(n):
            if not result[j]:
                result[j] = f"{titles[j]} . {gists[j]}"
        return result

    # -- album-level Dice-optimal selection (US-009) ----------------------------    # -- album-level Dice-optimal selection (US-009) ----------------------------

    def _pick_dice_optimal(
        self,
        members: dict[str, list[int]],
        titles: list[str],
        photo_scores: np.ndarray,
    ) -> set[int]:
        """Pick the top-m photos maximizing expected album Dice
        2·Σp_top/(m+Σp_all), then enforce ≥1 key per story and
        same-title suppression.  Probabilities must be calibrated
        (ranker fit without class_weight)."""
        cand = [(p, float(photo_scores[p])) for positions in members.values() for p in positions]
        total_p = sum(s for _, s in cand)
        order = sorted(cand, key=lambda x: -x[1])

        best_m, best_dice = len(members), -1.0
        cum = 0.0
        for m, (_p, s) in enumerate(order, start=1):
            cum += s
            dice = 2.0 * cum / (m + total_p)
            if dice > best_dice:
                best_m, best_dice = m, dice
        best_m = max(best_m, len(members))

        picked: list[int] = []
        seen_titles: set[str] = set()
        for p, _s in order:
            if len(picked) >= best_m:
                break
            t = titles[p]
            if t in seen_titles:
                continue
            picked.append(p)
            seen_titles.add(t)
        picked_set = set(picked)
        for positions in members.values():
            if not any(p in picked_set for p in positions):
                best_p = max(positions, key=lambda p: photo_scores[p])
                picked.append(best_p)
                picked_set.add(best_p)
        return picked_set


    # -- learned boundary model (US-012 / E2) -------------------------------------

    def _segment_learned(
        self,
        ordered: pd.DataFrame,
        cols: dict[str, str],
        ts_ns: np.ndarray,
        valid_ts: np.ndarray,
        pre_marked: np.ndarray,
        boundary_model,
        caption_vectorizer,
    ) -> np.ndarray:
        """Segmentation via a learned link model over consecutive non-marked
        pairs.  Union-find over links with P(link) >= boundary_threshold."""
        n = len(ordered)
        uf = _UnionFind(n)
        eligible = []
        last_kept = None
        for i in range(n):
            if pre_marked[i] or not valid_ts[i]:
                continue  # marked/invalid rows: no pair, chain skips across them
            if last_kept is not None:
                eligible.append((last_kept, i))
            last_kept = i
        if not eligible:
            return np.array([uf.find(i) for i in range(n)], dtype=np.int64)

        raw = ordered[cols["caption"]].tolist()
        texts = [caption_feature_text(c) for c in raw]
        boundary_vectorizer = getattr(self, "boundary_vectorizer", None) or caption_vectorizer
        caption_vecs = boundary_vectorizer.transform(texts)  # L2-normalized rows

        city = (ordered[cols["city"]].astype("object").to_numpy()
                if "city" in cols else None)
        poi = (ordered[cols["poi"]].astype("object").to_numpy()
               if "poi" in cols else None)
        aoi = (ordered[cols["aoi"]].astype("object").to_numpy()
               if "aoi" in cols else None)
        poicat = (ordered[cols["poi_cat"]].astype("object").to_numpy()
                  if "poi_cat" in cols else None)
        district = (ordered[cols["district"]].astype("object").to_numpy()
                    if "district" in cols else None)
        labels_col = (ordered[cols["labels"]].astype("object").to_numpy()
                      if "labels" in cols else None)
        lat = (pd.to_numeric(ordered[cols["lat"]], errors="coerce").to_numpy(dtype=float)
               if "lat" in cols else None)
        lon = (pd.to_numeric(ordered[cols["lon"]], errors="coerce").to_numpy(dtype=float)
               if "lon" in cols else None)

        prev = np.array([pair[0] for pair in eligible], dtype=np.int64)
        cur = np.array([pair[1] for pair in eligible], dtype=np.int64)
        gap_s = (ts_ns[cur] - ts_ns[prev]) / 1e9

        def change_rate(arr):
            if arr is None:
                return np.zeros(len(cur))
            a, b = arr[prev], arr[cur]
            return np.array([(isinstance(x, str) and isinstance(y, str) and x != y)
                             for x, y in zip(a, b)], dtype=float)

        d_km = (np.zeros(len(cur)) if lat is None else
                _haversine_km(lat[prev], lon[prev], lat[cur], lon[cur]))
        d_km = np.where(np.isfinite(d_km), d_km, 0.0)
        cos = np.asarray(caption_vecs[prev].multiply(caption_vecs[cur]).sum(axis=1)).ravel()

        proba = boundary_model.predict_proba(np.column_stack([
            np.log1p(np.clip(gap_s, 0.0, None)),
            change_rate(poi), change_rate(aoi), change_rate(poicat),
            change_rate(district), change_rate(city), change_rate(labels_col),
            np.log1p(np.clip(d_km, 0.0, None)),
            cos,
        ]))[:, 1]
        thresh = float(DEFAULTS["boundary_threshold"])
        for (i_prev, i), pr in zip(eligible, proba):
            if pr >= thresh:
                uf.union(i_prev, i)
        return np.array([uf.find(i) for i in range(n)], dtype=np.int64)

    # -- stage-2 features (US-009 item 6) -----------------------------------------

    def _stage2_scores(
        self,
        ordered: pd.DataFrame,
        cols: dict[str, str],
        story_ids: np.ndarray,
        photo_scores: np.ndarray,
    ) -> np.ndarray | None:
        """Stage-2 P(key) per photo; None only when no path is available
        (the pipeline then falls back to stage-1 scores).

        Two serving paths (US-015, Opus-reviewed):
        primary   — the 32-column model over the base matrix + the
                    cross-fitted transformer column (`_tf_scores`);
        fallback  — the shipped 31-column model on the base matrix alone
                    (the pre-T2 build).  ANY failure in the transformer seam
                    (ORT import/load, tokenizer, text builder) lands here —
                    never on stage-1.  `self.stage2_path` records the path
                    that produced the returned scores (engagement proof for
                    the build gates)."""
        self.stage2_path = "stage1"
        explicit = getattr(self, "stage2_model", None)
        if explicit is False:
            return None  # disabled sentinel: fold-fitted runs turn stage-2 off
        try:
            base = self._stage2_feature_matrix(ordered, cols, story_ids, photo_scores)
        except Exception:
            return None
        w = base.shape[1]

        # resolve the models FIRST — the transformer column (tokenization +
        # ONNX) is expensive and is computed only when a 32-column primary
        # can actually consume it
        primary = None
        fallback = None
        explicit_is_fold = False
        if explicit is not None:
            ew = getattr(explicit, "n_features_in_", 0)
            if ew == w + 1:
                primary = explicit
                explicit_is_fold = True
            elif ew == w:
                fallback = explicit
                explicit_is_fold = True
        else:
            m32 = self._load_stage2_model("stage2_model.pkl")
            if m32 is not None:
                if getattr(m32, "n_features_in_", 0) == w + 1:
                    primary = m32
                elif getattr(m32, "n_features_in_", 0) == w:
                    fallback = m32
            m31 = self._load_stage2_model("stage2_model_fallback.pkl")
            if m31 is not None and getattr(m31, "n_features_in_", 0) == w:
                fallback = m31

        if primary is not None and DEFAULTS.get("tf_column", False):
            try:
                tf = self._tf_scores(ordered, cols, story_ids)
            except Exception as e:
                tf = None
                self.tf_skip_reason = f"{type(e).__name__}: {e}"[:160]
            if tf is not None:
                try:
                    out = primary.predict_proba(
                        np.hstack([base, tf.reshape(-1, 1)]))[:, 1]
                    self.stage2_path = "tf32"
                    return out
                except Exception:
                    pass
        if fallback is not None:
            try:
                out = fallback.predict_proba(base)[:, 1]
                self.stage2_path = "fold31" if explicit_is_fold else "fallback31"
                return out
            except Exception:
                pass
        return None

    def _load_stage2_model(self, name: str):
        """Lazy cached load of a stage-2 pickle; failed loads cache as False."""
        attr = "_m_" + name[:-4]
        if hasattr(self, attr):
            v = getattr(self, attr)
            return None if v is False else v
        path = DATA_DIR / name
        if not path.is_file():
            setattr(self, attr, False)
            return None
        try:
            with open(path, "rb") as fh:
                m = pickle.load(fh)
        except Exception:
            setattr(self, attr, False)
            return None
        setattr(self, attr, m)
        return m

    def _tf_state(self) -> dict | None:
        """Lazy cached ONNX session + tokenizer; None on any failure."""
        if hasattr(self, "_tf_state_cached"):
            v = getattr(self, "_tf_state_cached")
            return v if v else None
        try:
            import onnxruntime as ort  # lazy: eval env pins onnxruntime 1.31.1
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            sess = ort.InferenceSession(str(DATA_DIR / "tf_model.onnx"), so,
                                        providers=["CPUExecutionProvider"])
            vocab_lines = (DATA_DIR / "tf_vocab.txt").read_text(
                encoding="utf-8").splitlines()
            state = {"sess": sess, "tokenizer": PyWordPieceTokenizer(vocab_lines)}
            self._tf_state_cached = state
            return state
        except Exception:
            self._tf_state_cached = False
            return None

    def _tf_scores(
        self,
        ordered: pd.DataFrame,
        cols: dict[str, str],
        story_ids: np.ndarray,
    ) -> np.ndarray:
        """Transformer column: the final int8 model's P(key) per ordered row;
        0.0 exactly on Noise rows (the parity check pinned the training rule:
        the fine-tune dataset held the 52,374 non-noise rows, and the 5,402
        zero rows are the Noise rows).  Raises on any failure — _stage2_scores
        catches and falls back to the 31-column model.  `self._tf_override`
        (an array for the current album) replaces the ONNX path when set —
        the serving-exact replica harness uses it to feed fold-model scores.

        Adaptive latency guard (Opus-reviewed 2026-12-12): tokenization and
        ONNX run per-batch on the NON-NOISE rows only; from batch 8 (256 rows,
        past the ORT warm-up and the cold word memo) and until the LAST batch,
        the guard compares (album elapsed so far) + (projected remaining tf)
        against 0.75x the album's budget `max(10 s, 60 s * n/10k)` and raises
        _TfSkip on overrun — the album completes on the 31-column fallback
        instead of risking a DNF (which scores 0).  Measured: cool 10k ≈ 24 s
        (runs: 24 s < 0.75*60=45), throttled ≈ 62-73 s (skips)."""
        override = getattr(self, "_tf_override", None)
        if override is not None:
            return np.asarray(override, dtype=float)
        state = self._tf_state()
        if state is None:
            raise RuntimeError("transformer seam unavailable")
        texts = self.build_ranker_inputs(ordered, cols, story_ids)
        n = len(texts)
        noise_mask = np.asarray(story_ids) == NOISE_ID
        active = np.flatnonzero(~noise_mask)  # ONNX runs on non-Noise rows only
        budget_s = max(10.0, 60.0 * n / 10_000.0)
        limit_s = 0.75 * budget_s
        out = np.zeros(n, dtype=float)
        tok = state["tokenizer"]
        sess = state["sess"]
        b = _TF_BATCH
        n_active = len(active)
        t_tf0 = time.perf_counter()
        rows_done = 0
        n_batches = (n_active + b - 1) // b
        for bi in range(n_batches):
            s = bi * b
            rows = min(s + b, n_active) - s
            chunk = [texts[j] for j in active[s:s + rows]]
            enc = tok.encode_batch(chunk)
            xi = np.zeros((b, _TF_MAX_LEN), dtype=np.int64)
            xm = np.zeros((b, _TF_MAX_LEN), dtype=np.int64)
            xt = np.zeros((b, _TF_MAX_LEN), dtype=np.int64)
            xi[:rows] = np.asarray(enc[0], dtype=np.int64)
            xm[:rows] = np.asarray(enc[1], dtype=np.int64)
            xt[:rows] = np.asarray(enc[2], dtype=np.int64)
            logits = sess.run(None, {"input_ids": xi, "attention_mask": xm,
                                     "token_type_ids": xt})[0]
            out[active[s:s + rows]] = 1.0 / (
                1.0 + np.exp(-logits[:rows, 0].astype(float)))
            rows_done += rows
            # guard: warm-up excluded (>= 256 rows), never after the LAST batch
            if rows_done >= min(n_active, 256) and bi + 1 < n_batches:
                tf_elapsed = time.perf_counter() - t_tf0
                projected_tf_left = tf_elapsed / rows_done * (n_active - rows_done)
                album_elapsed = time.perf_counter() - getattr(
                    self, "_album_t0", t_tf0)
                if album_elapsed + projected_tf_left > limit_s:
                    raise _TfSkip(
                        f"album elapsed {album_elapsed:.1f}s + projected tf "
                        f"{projected_tf_left:.1f}s > {limit_s:.1f}s "
                        f"({n} rows, budget {budget_s:.1f}s) — falling back")
        tf = np.asarray(out, dtype=float)
        self._tf_std_last = float(np.std(tf[~noise_mask])) if (~noise_mask).any() else 0.0
        return tf

    def _stage2_feature_matrix(
        self,
        ordered: pd.DataFrame,
        cols: dict[str, str],
        story_ids: np.ndarray,
        photo_scores: np.ndarray,
    ) -> np.ndarray:
        """One numeric feature row per photo.  MUST stay in sync with
        ``train_models.build_stage2_features`` (same order, same meaning)."""
        n = len(ordered)
        ts_ns, valid_ts = _parse_timestamps(ordered[cols["timestamp"]])
        raw = ordered[cols["caption"]].tolist()
        labels = ([_safe_str(v) for v in ordered[cols["labels"]].tolist()]
                  if "labels" in cols else [""] * n)

        ts_cnt, valid_cnt = _parse_timestamps(ordered[cols["timestamp"]])
        sub_labels_cnt = ([_safe_str(v) for v in ordered[cols["labels"]].tolist()]
                          if "labels" in cols else None)
        noise_proba_cnt = None
        if self.noise_vectorizer is not None and self.noise_model is not None:
            try:
                noise_proba_cnt = self.noise_model.predict_proba(
                    self.noise_vectorizer.transform(
                        key_photo_texts(ordered[cols["caption"]].tolist(),
                                        sub_labels_cnt)))[:, 1]
            except Exception:
                noise_proba_cnt = None
        titles_cnt = [str(parse_caption(c).get("<TITLE>", "")) if isinstance(c, str) else ""
                      for c in ordered[cols["caption"]].tolist()]
        counts = _story_key_counts(
            story_ids, self.count_model, ordered=ordered, cols=cols,
            ts_ns=ts_cnt, valid_ts=valid_cnt, noise_proba=noise_proba_cnt,
            titles=titles_cnt)
        members: dict[str, list[int]] = {}
        for i, sid in enumerate(story_ids):
            if sid != NOISE_ID:
                members.setdefault(sid, []).append(i)

        try:
            noise_proba = self.noise_model.predict_proba(
                self.noise_vectorizer.transform(key_photo_texts(raw, labels))
            )[:, 1]
        except Exception:
            noise_proba = np.zeros(n)

        feats = np.zeros((n, 31), dtype=float)
        for sid, positions in members.items():
            pos = sorted(positions, key=lambda j: int(ts_ns[j]))
            m = len(pos)
            k_pred = counts.get(sid, 1)
            s_vals = photo_scores[pos]
            s_mean, s_std = float(s_vals.mean()), float(s_vals.std() or 1.0)
            s_max = float(s_vals.max())
            order_by_score = np.argsort(-s_vals, kind="stable")
            rank_of = {pos[local_j]: rank for rank, local_j in enumerate(order_by_score)}

            # parse captions once per story
            caps = [parse_caption(raw[j]) if isinstance(raw[j], str) else {} for j in pos]
            t_ids = [str(c.get("<TITLE>", "")) for c in caps]
            cluster_size = Counter(t_ids)
            # Diagnostic 2026-12-09: true keys are ~2x more likely to be the
            # LAST photo of their title-cluster (12.8% vs 6.3% key rate) —
            # the milestone is the culmination shot of a moment.
            last_occurrence: dict[str, int] = {}
            for r_local, t in enumerate(t_ids):
                last_occurrence[t] = r_local
            last_occurrence: dict[str, int] = {}
            for r_local, t in enumerate(t_ids):
                last_occurrence[t] = r_local
            # delta-text vs siblings: GIST tokens not shared by same-title shots
            gist_tokens = [_caption_tokens(str(c.get("<GIST>", ""))) for c in caps]
            rows_by_title: dict[str, set[int]] = {}
            for r_local, t in enumerate(t_ids):
                rows_by_title.setdefault(t, set()).add(r_local)
            n_delta_tokens = [0] * m
            delta_char_len = [0] * m
            if DEFAULTS["delta_text_features"]:
                for r_local, t in enumerate(t_ids):
                    siblings: set[str] = set()
                    for other_r in rows_by_title[t]:
                        if other_r != r_local:
                            siblings |= gist_tokens[other_r]
                    delta = gist_tokens[r_local] - siblings
                    n_delta_tokens[r_local] = len(delta)
                    delta_char_len[r_local] = sum(len(t2) for t2 in delta)
            gaps_prev = [np.nan] + [
                (ts_ns[pos[j]] - ts_ns[pos[j - 1]]) / 1e9
                if valid_ts[pos[j]] and valid_ts[pos[j - 1]] else np.nan
                for j in range(1, m)
            ]
            gaps_next = [
                (ts_ns[pos[j + 1]] - ts_ns[pos[j]]) / 1e9
                if valid_ts[pos[j + 1]] and valid_ts[pos[j]] else np.nan
                for j in range(m - 1)
            ] + [np.nan]

            for r, (j, c) in enumerate(zip(pos, caps)):
                seen_before = t_ids[r] in t_ids[:r]
                main = c.get("<MAIN_ENTITY>")
                rest = c.get("<REST_ENTITY>")
                scene = c.get("<SCENE>")
                n_humans = sum(1 for k in (main or {}) if str(k).startswith("<Human"))
                prev_poi = ordered[cols["poi"]].iloc[pos[r - 1]] if r > 0 else None
                cur_poi = ordered[cols["poi"]].iloc[pos[r]]
                prev_t = t_ids[r - 1] if r > 0 else None
                rel_pos = r / max(m - 1, 1)
                feats[j] = [
                    float(photo_scores[j]),
                    rank_of[j] / max(m - 1, 1),
                    (float(photo_scores[j]) - s_mean) / s_std,
                    float(photo_scores[j]) - s_max,
                    math.log1p(m),
                    float(min(k_pred, m)),
                    min(k_pred, m) / m,
                    rel_pos,
                    1.0 if r == 0 else 0.0,
                    1.0 if r == m - 1 else 0.0,
                    math.log1p(max((ts_ns[j] - ts_ns[pos[0]]) / 1e9, 0.0)) if valid_ts[j] and valid_ts[pos[0]] else 0.0,
                    math.log1p(max((ts_ns[pos[-1]] - ts_ns[j]) / 1e9, 0.0)) if valid_ts[j] and valid_ts[pos[-1]] else 0.0,
                    float(cluster_size[t_ids[r]]),
                    (sum(1 for x in t_ids[:r] if x == t_ids[r])) / max(cluster_size[t_ids[r]] - 1, 1),
                    1.0 if not seen_before else 0.0,
                    math.log1p(max(gaps_prev[r], 0.0)) if np.isfinite(gaps_prev[r]) else 0.0,
                    math.log1p(max(gaps_next[r], 0.0)) if np.isfinite(gaps_next[r]) else 0.0,
                    1.0 if (isinstance(prev_poi, str) and isinstance(cur_poi, str) and prev_poi != cur_poi) else 0.0,
                    1.0 if prev_t is not None and prev_t != t_ids[r] else 0.0,
                    float(len(main) if isinstance(main, dict) else 0),
                    float(len(rest) if isinstance(rest, dict) else 0),
                    float(n_humans),
                    float(len(str(c.get("<GIST>", "")))),
                    float(len(labels[j])),
                    float(noise_proba[j]),
                    1.0 if r == last_occurrence[t_ids[r]] else 0.0,
                    float(n_delta_tokens[r]),
                    float(delta_char_len[r]),
                    float(sum(1 for w in _DEFECT_WORDS
                              if w in gist_tokens[r])),
                    float(sum(1 for w in _EMOTION_WORDS
                              if w in gist_tokens[r])),
                    float(np.log1p(len(gist_tokens[r]))),
                ]
        return feats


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
