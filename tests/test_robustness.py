"""Adversarial robustness tests: process_album must NEVER crash on any
server-shaped input (a crash scores 0 for that album on the eval server).

Facts grounded in the code (read 2026-12-10, not assumed):
- The scorer-facing input is the 13 INPUT_COLUMNS of kit_dl/local_score.py
  (imported here via src.official_scorer), in any column order.
- resolve_columns maps roles by normalized name; only the "timestamp" and
  "caption" roles are required.
- _parse_timestamps parses element-wise: EXIF ``2024:05:01 12:00:00`` is
  normalized by _EXIF_DATE_RE (must NOT become year 0001); numeric epoch
  unit is detected from magnitude by _epoch_ns (s/ms/us/ns).
- DEFAULTS["min_story_size"] == 4: components smaller than 4 photos are
  marked Noise, so n=1 and n=2 albums must come out all-Noise.
- Lazy artifact loads inside process_album/_select_burst_keys/
  _stage2_scores read module-level DATA_DIR, so the artifact-missing
  fallback is simulated by pointing solution_pipeline.DATA_DIR at a
  nonexistent path in-process (the real pipeline_data/ is never touched).

Each test asserts crash-freedom and output shape/value sanity only
(row count, allowed values, str dtype) — never score quality.  A crash
here is a FINDING to report, not something to xfail away.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import solution_pipeline
from solution_pipeline import SolutionPipeline, _parse_timestamps
from src.official_scorer import INPUT_COLUMNS
from src.synth_data import make_album

STORY_ID_RE = re.compile(r"^s\d+$")
N_REAL = 13  # len(INPUT_COLUMNS), sanity-checked in a test


# ---------------------------------------------------------------- helpers --


def _base_real_rows(
    n: int,
    *,
    poi: str = "Old Town",
    city: str = "Krakow",
    t0: str = "2026-05-01T09:00:00+00:00",
    gap_s: float = 300.0,
    caption_fn=None,
) -> list[dict]:
    """Rows in the real server schema with JSON captions (kit caption shape:
    {"<TITLE>": ..., "<GIST>": ...})."""
    base = pd.Timestamp(t0)
    rows = []
    for i in range(n):
        ts = base + pd.Timedelta(seconds=gap_s * i)
        caption = caption_fn(i) if caption_fn is not None else json.dumps(
            {
                "<TITLE>": f"plaza view {i}",
                "<GIST>": f"photo {i} shows the plaza fountain",
                "<SCENE>": {"time_of_day": "day", "weather": "sunny"},
                "<MAIN_ENTITY>": {"<Human0>": "tour guide waving"},
            },
            ensure_ascii=False,
        )
        rows.append(
            {
                "event_id": f"p{i:06d}",
                "timestamp": ts.isoformat(),
                "Gap_from_prev": gap_s if i else 0.0,
                "Labels": "person building",
                "POI": poi,
                "POI_cat": "landmark",
                "AOI": "Downtown",
                "AOI_cat": "poi area",
                "city": city,
                "district": f"{city} Center",
                "lat": 50.0647 + (i % 7) * 1e-4,
                "lng": 19.9450 + (i % 5) * 1e-4,
                "Caption": caption,
            }
        )
    return rows


def _real_album(n: int, **kw) -> pd.DataFrame:
    """A valid server-shaped album (exact INPUT_COLUMNS)."""
    return pd.DataFrame(_base_real_rows(n, **kw))[INPUT_COLUMNS]


def _assert_sane(out: pd.DataFrame, n: int) -> None:
    """Crash-freedom + shape/value sanity contract shared by all cases."""
    assert isinstance(out, pd.DataFrame)
    assert len(out) == n, f"row count changed: {len(out)} != {n}"
    assert {"story_id", "story_type", "key_photo"} <= set(out.columns)
    sid = out["story_id"]
    assert sid.map(lambda v: isinstance(v, str)).all(), "story_id values must be str"
    assert sid.map(lambda v: v == "Noise" or STORY_ID_RE.match(v) is not None).all(), (
        f"story_id values outside contract: {sorted(set(sid))[:5]}"
    )
    assert out["key_photo"].isin(["Y", "-"]).all(), "key_photo must be Y or -"
    assert out["story_type"].map(lambda v: isinstance(v, str)).all()


@pytest.fixture(scope="module")
def pipeline() -> SolutionPipeline:
    return SolutionPipeline()


# ------------------------------------------------------------- 0. baseline --


def test_00_baseline_unmutated_make_album(pipeline):
    """Sanity of the harness itself: the untouched synth album must process
    cleanly.  If this fails, the test construction is wrong, not the pipeline."""
    df = make_album(n_stories=6, seed=3).drop(
        columns=["story_id", "story_type", "key_photo"]
    )
    out = pipeline.process_album(df)
    _assert_sane(out, len(df))


# ------------------------------------------------- 1. single-photo album ---


def test_01_single_photo_album(pipeline):
    df = _real_album(1)
    out = pipeline.process_album(df)
    _assert_sane(out, 1)
    # grounded: DEFAULTS["min_story_size"] == 4 -> a 1-photo component is Noise
    assert (out["story_id"] == "Noise").all()
    assert (out["key_photo"] == "-").all()


# --------------------------------------- 2. two-photo album (below min) ----


def test_02_two_photo_album_below_min_story_size(pipeline):
    df = _real_album(2)
    out = pipeline.process_album(df)
    _assert_sane(out, 2)
    # grounded: any component of size < 4 becomes Noise
    assert (out["story_id"] == "Noise").all()


# ---------------------------------------------------- 3. all-noise album ---


def test_03_all_noise_captions(pipeline):
    # The noise model consumes flattened caption text + Labels
    # (train_models.fit_noise_model -> key_photo_texts): plain unstructured
    # prose with no JSON scaffold is the noise-shaped input.
    rows = _base_real_rows(
        12, caption_fn=lambda i: f"random document snapshot {i} of a street with no structure"
    )
    df = pd.DataFrame(rows)[INPUT_COLUMNS]
    out = pipeline.process_album(df)
    _assert_sane(out, 12)


# ------------------------------------------- 4. EXIF-format timestamps -----


def test_04_exif_format_timestamps(pipeline):
    base = pd.Timestamp("2024-05-01 12:00:00")
    rows = _base_real_rows(8)
    for i, r in enumerate(rows):
        r["timestamp"] = (base + pd.Timedelta(seconds=45 * i)).strftime("%Y:%m:%d %H:%M:%S")
    df = pd.DataFrame(rows)[INPUT_COLUMNS]

    # Direct unit check on the known trap: EXIF must not parse as time-only
    # (year 0001).
    ns, valid = _parse_timestamps(df["timestamp"])
    assert valid.all(), "EXIF timestamps must all parse"
    years = pd.to_datetime(pd.Series(ns), utc=True).dt.year
    assert (years == 2024).all(), f"EXIF trap regressed: years={sorted(set(years))}"

    out = pipeline.process_album(df)
    _assert_sane(out, 8)


# ------------------------------ 5. integer epoch s / ms / us magnitudes ----


def test_05_integer_epoch_units_seconds_ms_us(pipeline):
    s_val = 1700000000
    ns_s, v_s = _parse_timestamps(pd.Series([s_val]))
    ns_ms, v_ms = _parse_timestamps(pd.Series([s_val * 1000]))
    ns_us, v_us = _parse_timestamps(pd.Series([s_val * 1_000_000]))
    assert v_s[0] and v_ms[0] and v_us[0], "epoch values must parse"
    assert ns_s[0] == ns_ms[0] == ns_us[0] == s_val * 1_000_000_000, (
        "unit detection wrong: s/ms/us must all resolve to the same instant"
    )
    # np.int64 input must behave like python int (pd.Timestamp(int) reads ns).
    ns_i64, _ = _parse_timestamps(pd.Series([np.int64(s_val)]))
    ns_f, _ = _parse_timestamps(pd.Series([float(s_val)]))
    assert ns_i64[0] == ns_f[0] == s_val * 1_000_000_000

    # Mixed magnitudes in one album must not crash the pipeline.
    rows = _base_real_rows(6)
    mixed = [s_val, s_val * 1000, s_val * 1_000_000]
    for i in range(3):
        rows[i]["timestamp"] = mixed[i]
    df = pd.DataFrame(rows)[INPUT_COLUMNS]
    out = pipeline.process_album(df)
    _assert_sane(out, 6)


# ------------------------------------- 6. NaT / NaN timestamps mixed in ----


def test_06_nat_nan_timestamps_mixed_with_valid(pipeline):
    rows = _base_real_rows(10)
    rows[2]["timestamp"] = pd.NaT
    rows[4]["timestamp"] = np.nan
    rows[6]["timestamp"] = None
    rows[8]["timestamp"] = ""
    df = pd.DataFrame(rows)[INPUT_COLUMNS]
    ns, valid = _parse_timestamps(df["timestamp"])
    assert valid.sum() == 6, f"expected 6 valid timestamps, got {int(valid.sum())}"
    out = pipeline.process_album(df)
    _assert_sane(out, 10)


# ------------------------------------- 7. NaN / empty-string captions ------


def test_07_nan_and_empty_captions(pipeline):
    rows = _base_real_rows(9)
    flavors = [float("nan"), "", None]
    for i, r in enumerate(rows):
        if i % 3 != 2:  # keep every third row valid
            r["Caption"] = flavors[i % 3]
    df = pd.DataFrame(rows)[INPUT_COLUMNS]
    out = pipeline.process_album(df)
    _assert_sane(out, 9)


# ------------------------------------------ 8. malformed JSON captions -----


def test_08_malformed_json_captions(pipeline):
    bad = [
        '{"<TITLE>": "abc',          # truncated
        '"unbalanced quote',         # bare string, unbalanced quotes
        'plain text with no json at all',
        '{"<TITLE>": "x", "<GIST>":',  # cut mid-object
        "[1, 2, 3",                  # truncated list
        '{"a": {"b": 1}',            # missing closing brace
    ]
    rows = _base_real_rows(9)
    for i, r in enumerate(rows):
        if i < len(bad):
            r["Caption"] = bad[i]
    df = pd.DataFrame(rows)[INPUT_COLUMNS]
    out = pipeline.process_album(df)
    _assert_sane(out, 9)


# ------------------------- 9. 10k photos, ~200 duplicate timestamps --------


def test_09_10k_photos_200_duplicate_timestamps(pipeline):
    n = 10_000
    pois = ["Old Town", "Harbour", "Market Square", "Arena Hall", "Main Stage"]
    rows = _base_real_rows(
        n,
        poi="Old Town",
        caption_fn=lambda i: json.dumps(
            {
                "<TITLE>": f"burst {i}",
                "<GIST>": f"photo {i} at {pois[(i // 1000) % len(pois)]}",
            }
        ),
    )
    for i, r in enumerate(rows):
        r["POI"] = pois[(i // 1000) % len(pois)]
    rng = np.random.default_rng(11)
    dup_idx = rng.choice(np.arange(10, n - 10), size=200, replace=False)
    for j in dup_idx:
        rows[int(j)]["timestamp"] = rows[int(j) - 1]["timestamp"]  # exact same ts
    df = pd.DataFrame(rows)[INPUT_COLUMNS]

    start = time.perf_counter()
    out = pipeline.process_album(df)
    elapsed = time.perf_counter() - start
    _assert_sane(out, n)
    assert elapsed < 60.0, f"10k album took {elapsed:.1f}s (budget 60s)"


# ---------------------- 10. same POI, timestamps spanning 30 days ----------


def test_10_same_poi_30_day_span_giant_story(pipeline):
    n = 6_000
    gap_s = 440.0  # 6000 * 440 s ~ 30.5 days; every gap far below thresholds
    df = _real_album(n, poi="Old Town", gap_s=gap_s)
    start = time.perf_counter()
    out = pipeline.process_album(df)
    elapsed = time.perf_counter() - start
    _assert_sane(out, n)
    assert elapsed < 60.0, f"30-day single-POI album took {elapsed:.1f}s (budget 60s)"


# ------------------------------------------ 11. unicode captions -----------


def test_11_unicode_and_whitespace_captions(pipeline):
    flavors = [
        "café with ☕ and 🎉 party",
        "京都の寺 🏯 清水寺で撮影",
        "combining\u0301 diacritics áéîõü",
        "   ",          # whitespace only
        "\t\n  ",       # whitespace only
        "emoji only 📸🌐🌼",
    ]
    rows = _base_real_rows(9)
    for i, r in enumerate(rows):
        if i < len(flavors):
            r["Caption"] = flavors[i]
    df = pd.DataFrame(rows)[INPUT_COLUMNS]
    out = pipeline.process_album(df)
    _assert_sane(out, 9)


# --------------------------- 12. same TITLE, different GIST ----------------


def test_12_same_title_different_gist_title_cluster(pipeline):
    rows = _base_real_rows(
        8,
        caption_fn=lambda i: json.dumps(
            {"<TITLE>": "cake with candles", "<GIST>": f"variant {i}: candle count {i}"}
        ),
    )
    df = pd.DataFrame(rows)[INPUT_COLUMNS]
    out = pipeline.process_album(df)
    _assert_sane(out, 8)


# -------------------------- 13. artifact-missing fallback ------------------


def test_13_artifact_missing_heuristic_fallback(monkeypatch):
    """Every model attribute None (mimicking _load -> None) + DATA_DIR pointed
    at a nonexistent path in-process, so the lazy boundary/stage2/burst loads
    also come up empty.  The real pipeline_data/ directory is never touched."""
    pipe = SolutionPipeline.__new__(SolutionPipeline)
    for attr in (
        "type_vectorizer", "type_model", "count_model", "key_vectorizer",
        "key_ranker", "noise_vectorizer", "noise_model",
        "type_photo_vectorizer", "type_photo_model", "type_char_vectorizer",
        "boundary_vectorizer", "prior_type",
        # lazy-load slots, set to None as a missing artifact would leave them
        "boundary_model", "burst_model", "stage2_model",
    ):
        setattr(pipe, attr, None)
    missing_dir = Path(tempfile.gettempdir()) / "robustness-missing-pipeline-data"
    monkeypatch.setattr(solution_pipeline, "DATA_DIR", missing_dir)

    df = _real_album(12)
    out = pipe.process_album(df)
    _assert_sane(out, 12)
    # heuristic keys come from the size-based rate: a real story gets >= 1 key
    for _, grp in out.loc[out["story_id"] != "Noise"].groupby("story_id"):
        assert (grp["key_photo"] == "Y").any(), "heuristic fallback gave a keyless story"


# ------------------------------------ 14. column-order permutation ---------


def test_14_column_order_permutation(pipeline):
    df = _real_album(10)
    rng = np.random.default_rng(7)
    perm = rng.permutation(df.shape[1])
    shuffled = df.iloc[:, perm]
    assert list(shuffled.columns) != INPUT_COLUMNS, "sanity: order must actually change"
    out = pipeline.process_album(shuffled)
    _assert_sane(out, 10)


# --------------------------------------------- 15. output contract ---------


def test_15_output_contract_row_count_and_value_domains(pipeline):
    df = _real_album(30)
    out = pipeline.process_album(df)
    assert len(out) == len(df)
    assert list(out.index) == list(df.index)
    sid = out["story_id"]
    assert sid.map(lambda v: isinstance(v, str)).all(), "story_id dtype must be str"
    # non-Noise ids are always s<k>; the literal Noise is reserved for noise
    non_noise = sid[sid != "Noise"]
    assert non_noise.str.match(r"^s\d+$").all()
    # noise-marked rows carry no key and no type (grounded in code: members
    # dict skips NOISE_ID; types[] maps NOISE_ID -> "-")
    noise_rows = sid == "Noise"
    assert out.loc[noise_rows, "key_photo"].eq("-").all()
    assert out.loc[noise_rows, "story_type"].eq("-").all()
    # every real story has at least one key photo
    for _, grp in out.loc[~noise_rows].groupby("story_id"):
        assert (grp["key_photo"] == "Y").any(), f"story has no key photo"


def test_input_columns_constant_is_thirteen():
    """Guard the harness assumption that the scorer-facing schema has 13 cols."""
    assert len(INPUT_COLUMNS) == N_REAL
