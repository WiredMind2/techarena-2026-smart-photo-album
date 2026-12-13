"""Hardening tests for the US-015 transformer seam (tests/test_tf_hardening.py).

Adversarial cases for the NEW code paths only, facts read from the code
(solution_pipeline.py 2026-12-11, not assumed):

- ``_tf_scores`` (l.1602): ``_tf_override`` replaces the ONNX path when set;
  the pipeline NEVER clears it (the replica sets it to None after use —
  l.1613-1617 docstring + body).  A wrong-length override therefore lands in
  ``_stage2_scores``' hstack, raises, and is swallowed into the 31-col
  fallback (l.1546-1553).
- Tokenizer ``encode`` (l.509): truncation keeps [CLS] + first 94 wordpieces
  + [SEP] at 96 tokens; padding fills the tail with [PAD]; the attention
  mask counts non-PAD positions.  Vocab ids are positional (enumerate over
  tf_vocab.txt lines): read from the tokenizer's own dict, never hardcoded.
- ``build_ranker_inputs`` (l.1296) does NOT truncate — only TITLE/GIST reach
  the tokenizer text, so unicode must sit inside those JSON fields to cross
  the full ONNX path.
- ``DEFAULTS["min_story_size"] == 4`` (l.293): any album of n <= 3 photos is
  deterministically all-Noise regardless of the learned boundary model —
  that is why the all-noise case uses n=3 instead of gap games
  (``learned_boundaries`` is True, so gap-based splitting is model behavior).
- Memory: tests/test_robustness.py has NO memory-measurement pattern (the
  task brief said it did; it only times with perf_counter).  psutil is NOT
  installed in .venv, so the 10k case runs in a fresh subprocess and reads
  PeakWorkingSetSize via ctypes psapi.GetProcessMemoryInfo (Windows).

A crash-free baseline (case 0) gates the file: if it fails the test
construction is wrong, not the pipeline.
"""

from __future__ import annotations

import ctypes
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import solution_pipeline as sp
from src.official_scorer import INPUT_COLUMNS
from src.synth_data import make_album

REPO_ROOT = Path(__file__).resolve().parents[1]
STORY_ID_RE = re.compile(r"^s\d+$")
MB = 1024 * 1024


# ---------------------------------------------------------------- helpers --


def _base_rows(
    n: int,
    *,
    poi: str = "Old Town",
    city: str = "Krakow",
    gap_s: float = 300.0,
    caption_fn=None,
    t0: str = "2026-05-01T09:00:00+00:00",
) -> list[dict]:
    """Server-shaped rows (exact INPUT_COLUMNS; proven by tests/test_robustness.py)."""
    base = pd.Timestamp(t0)
    rows = []
    for i in range(n):
        ts = base + pd.Timedelta(seconds=gap_s * i)
        caption = caption_fn(i) if caption_fn is not None else json.dumps(
            {
                "<TITLE>": f"plaza view {i}",
                "<GIST>": f"photo {i} shows the plaza fountain",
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


def _album(n: int, **kw) -> pd.DataFrame:
    return pd.DataFrame(_base_rows(n, **kw))[INPUT_COLUMNS]


def _assert_sane(out: pd.DataFrame, n: int) -> None:
    """The shared crash-freedom + shape/value sanity contract."""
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


def _assert_tf_column_shape(pipe: sp.SolutionPipeline, df: pd.DataFrame, n: int) -> np.ndarray:
    """Direct seam probe: _tf_scores must return n finite sigmoid values."""
    cols = sp.resolve_columns(df)
    story_ids = np.array(["s0"] * n, dtype=object)
    tf = pipe._tf_scores(df, cols, story_ids)
    assert isinstance(tf, np.ndarray) and tf.shape == (n,), (
        f"tf column shape {getattr(tf, 'shape', None)} != ({n},)"
    )
    assert np.isfinite(tf).all(), "tf column holds non-finite values"
    assert (tf >= 0.0).all() and (tf <= 1.0).all(), "tf column is not in [0, 1]"
    return tf


def _vocab_tokenizer() -> sp.PyWordPieceTokenizer:
    lines = (sp.DATA_DIR / "tf_vocab.txt").read_text(encoding="utf-8").splitlines()
    return sp.PyWordPieceTokenizer(lines)


@pytest.fixture(scope="module")
def pipe():
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sp.DEFAULTS, "tf_column", True)
        yield sp.SolutionPipeline()


# ------------------------------------------------------------- 0. baseline --


def test_00_baseline_unmutated_album_takes_tf32(pipe):
    """The unmutated baseline: a valid album must process cleanly and the
    seam must engage.  If THIS fails, the test harness is wrong — fix the
    test, not the pipeline."""
    df = make_album(n_stories=6, seed=3, photos_per_story=(6, 10)).drop(
        columns=["story_id", "story_type", "key_photo"]
    )
    out = pipe.process_album(df)
    _assert_sane(out, len(df))
    assert pipe.stage2_path == "tf32", f"baseline path {pipe.stage2_path!r} != 'tf32'"
    assert getattr(pipe, "_tf_std_last", 0.0) > 0.0


# ----------------------------------------- 1. very long captions, 96-token cap --


def test_01_long_captions_truncate_at_96_end_to_end(pipe):
    """300+ word gists: builder passes the full string, the tokenizer caps at
    96 tokens (CLS + 94 content + SEP), and the wired pipeline stays on tf32."""
    vocab = _vocab_tokenizer()
    cls_id, sep_id, pad_id = vocab.vocab["[CLS]"], vocab.vocab["[SEP]"], vocab.vocab["[PAD]"]

    def long_caption(i: int) -> str:
        gist = " ".join(f"w{t:03d}token" for t in range(300))
        return json.dumps({"<TITLE>": f"long caption {i}", "<GIST>": gist},
                          ensure_ascii=False)

    # tokenizer-level: truncation arithmetic pinned from the code (l.509-516)
    ids = vocab.encode(long_caption(0))
    assert len(ids) == 96, f"encode length {len(ids)} != 96"
    assert ids[0] == cls_id and ids[95] == sep_id, (
        "truncation must keep [CLS] first and [SEP] last at 96 tokens"
    )
    mask = [1 if i != pad_id else 0 for i in ids]
    assert sum(mask) == 96, "a 300-word caption must fill all 96 mask positions"
    short_ids = vocab.encode("plaza fountain")
    assert len(short_ids) == 96 and 0 < sum(
        1 if i != pad_id else 0 for i in short_ids) < 96, (
        "short captions must pad the tail"
    )

    # builder-level: build_ranker_inputs does NOT truncate (only TITLE/GIST flow)
    df = _album(4, caption_fn=long_caption)
    cols = sp.resolve_columns(df)
    texts = pipe.build_ranker_inputs(df, cols, np.array(["s0"] * 4, dtype=object))
    assert all(isinstance(t, str) and len(t) > 1000 for t in texts), (
        "builder must pass the full (untruncated) string; truncation is the tokenizer's job"
    )

    # seam-level: direct probe on the long-caption album
    _assert_tf_column_shape(pipe, df, 4)

    # end-to-end through the wired pipeline
    out = pipe.process_album(df)
    _assert_sane(out, 4)
    assert pipe.stage2_path == "tf32", f"path {pipe.stage2_path!r} != 'tf32'"


# --------------------------------------- 2. n < 32 albums, padded tail batch --


def test_02_small_albums_use_padded_tail_batches(pipe):
    """n=10 fills only 10 rows of the 32-row ONNX buffer; n=33 leaves a 1-row
    tail batch.  Both must complete on the tf32 path with a valid column."""
    for n in (10, 33):
        df = _album(n)
        _assert_tf_column_shape(pipe, df, n)
        out = pipe.process_album(df)
        _assert_sane(out, n)
        assert pipe.stage2_path == "tf32", (
            f"n={n}: path {pipe.stage2_path!r} != 'tf32'"
        )


# ---------------------------------------------------- 3. all-noise album ----


def test_03_all_noise_album_zero_tf_column_and_no_keys(pipe):
    """n=3 < min_story_size=4 -> every row Noise, deterministically (learned
    boundaries cannot rescue a 3-photo component).  tf column must be exactly
    zero, stage-2 must still predict on the zero column, tf32 engaged."""
    df = _album(3)
    out = pipe.process_album(df)
    _assert_sane(out, 3)
    assert (out["story_id"] == "Noise").all(), (
        f"n=3 must be all-Noise, got {sorted(set(out['story_id']))}"
    )
    assert (out["key_photo"] == "-").all(), "all-Noise albums must carry no key"
    assert pipe.stage2_path == "tf32", (
        f"all-noise path {pipe.stage2_path!r} != 'tf32' (stage-2 must still run)"
    )

    # direct: the zero rule on all-Noise ids (code l.1642)
    cols = sp.resolve_columns(df)
    tf = pipe._tf_scores(df, cols, np.array(["Noise"] * 3, dtype=object))
    assert (tf == 0.0).all(), f"all-Noise tf column must be exactly 0.0, got {tf}"


# ------------------------------------------- 4. non-ASCII through full ONNX --


def test_04_non_ascii_captions_through_full_onnx_path(pipe):
    """Emoji / CJK / accents / RTL / full-width must cross tokenizer AND the
    real ONNX session end-to-end (not just id parity)."""
    flavors = [
        "café with ☕ and 🎉 party",
        "京都の寺 🏯 清水寺で撮影",
        "combining\u0301 diacritics áéîõü",
        "emoji only 📸🌐🌼",
        "صورة جميلة في السوق",
        "Ｐｈｏｔｏ ＃１ 全角",
    ]

    def caption_fn(i: int) -> str:
        return json.dumps({"<TITLE>": flavors[i % len(flavors)],
                           "<GIST>": flavors[(i + 1) % len(flavors)]},
                          ensure_ascii=False)

    df = _album(12, caption_fn=caption_fn)
    tf = _assert_tf_column_shape(pipe, df, 12)
    out = pipe.process_album(df)
    _assert_sane(out, 12)
    assert pipe.stage2_path == "tf32", f"path {pipe.stage2_path!r} != 'tf32'"
    assert getattr(pipe, "_tf_std_last", 0.0) > 0.0, "ONNX column must vary"
    assert (tf >= 0.0).all() and (tf <= 1.0).all()


# ------------------------------------- 5. duplicate timestamps inside a story --


def test_05_duplicate_timestamps_burst_construction_on_ties(pipe):
    """Exact-timestamp ties feeding burst construction: one same-title tie
    group (single burst) and one mixed-title tie group (three 1-shot bursts),
    inside one story."""
    base = pd.Timestamp("2026-05-01T09:00:00+00:00")

    def caption_fn(i: int) -> str:
        titles = {
            0: "gate", 1: "gate",
            2: "burst alpha", 3: "burst alpha", 4: "burst alpha",
            5: "solo one", 6: "solo two", 7: "solo three",
        }
        t = titles.get(i, f"tail view {i}")
        return json.dumps({"<TITLE>": t, "<GIST>": f"photo {i} of the wall"},
                          ensure_ascii=False)

    rows = _base_rows(12, caption_fn=caption_fn, gap_s=300.0)
    # exact ties: rows 2,3,4 share one instant; rows 5,6,7 share another
    for j in (3, 4):
        rows[j]["timestamp"] = rows[2]["timestamp"]
    for j in (6, 7):
        rows[j]["timestamp"] = rows[5]["timestamp"]
    df = pd.DataFrame(rows)[INPUT_COLUMNS]
    cols = sp.resolve_columns(df)
    texts = pipe.build_ranker_inputs(df, cols, np.array(["s0"] * 12, dtype=object))
    assert len(texts) == 12 and all(isinstance(t, str) for t in texts)
    _assert_tf_column_shape(pipe, df, 12)
    out = pipe.process_album(df)
    _assert_sane(out, 12)
    assert pipe.stage2_path == "tf32", f"path {pipe.stage2_path!r} != 'tf32'"


# --------------------------------- 6. whitespace / punctuation / giant word --


def test_06_whitespace_punctuation_and_300_char_word_captions(pipe):
    """Degenerate caption bodies through the tokenizer and the pipeline; the
    >100-char single word must hit the [UNK] shortcut (code l.469)."""
    vocab = _vocab_tokenizer()
    unk_id = vocab.vocab["[UNK]"]
    flavors = [
        ("   ", "   "),                       # whitespace only
        ("\t\n  ", "\t\n  "),                 # control whitespace
        ("!!! ??? ...", ".,;:!!"),            # punctuation only
        ("word", "a" * 300),                  # 300-char single word
        ("📸", "🎉"),                          # emoji only (no vocab entries)
    ]

    def caption_fn(i: int) -> str:
        title, gist = flavors[i % len(flavors)]
        return json.dumps({"<TITLE>": title, "<GIST>": gist}, ensure_ascii=False)

    # tokenizer-level pins
    ids_long = vocab.encode("a" * 300)
    assert len(ids_long) == 96, "300-char word must still encode to 96 ids"
    assert unk_id in ids_long, "a >100-char word must become [UNK]"
    for title, gist in flavors:
        ids = vocab.encode(f"{title} . {gist}")
        assert len(ids) == 96, f"flavor {title!r}: encode length {len(ids)} != 96"
        assert any(i != vocab.vocab["[PAD]"] for i in ids), (
            f"flavor {title!r}: empty attention mask"
        )

    df = _album(10, caption_fn=caption_fn)
    _assert_tf_column_shape(pipe, df, 10)
    out = pipe.process_album(df)
    _assert_sane(out, 10)
    assert pipe.stage2_path == "tf32", f"path {pipe.stage2_path!r} != 'tf32'"


# --------------------------------------------------- 7. _tf_override contract --


def test_07_tf_override_wrong_length_falls_back_and_does_not_leak(pipe):
    """Contract (code l.1613-1617): _tf_override replaces the ONNX path while
    set; the replica clears it after use.  A wrong-length override must
    degrade to fallback31 (never crash), and after the replica's reset the
    next album must be byte-identical to a no-override run."""
    album_a = make_album(n_stories=5, seed=7, photos_per_story=(5, 9)).drop(
        columns=["story_id", "story_type", "key_photo"])
    album_b = make_album(n_stories=5, seed=8, photos_per_story=(5, 9)).drop(
        columns=["story_id", "story_type", "key_photo"])

    # clean run of B (no override attribute anywhere)
    assert not hasattr(pipe, "_tf_override") or pipe._tf_override is None
    b_clean = pipe.process_album(album_b.copy())
    assert pipe.stage2_path == "tf32"
    flags_b_clean = b_clean["key_photo"].to_numpy().copy()

    # wrong-length override on album A: must complete on the 31-col fallback
    pipe._tf_override = np.full(len(album_a) + 5, 0.9, dtype=float)
    out_a = pipe.process_album(album_a.copy())
    _assert_sane(out_a, len(album_a))
    assert pipe.stage2_path == "fallback31", (
        f"wrong-length override path {pipe.stage2_path!r} != 'fallback31'"
        " (hstack must fail into the fallback, never crash)"
    )
    assert np.count_nonzero(out_a["key_photo"].to_numpy() == "Y") > 0, (
        "fallback31 still owes every story a key"
    )

    # the replica's documented after-use reset, then B again
    pipe._tf_override = None
    b_after = pipe.process_album(album_b.copy())
    assert pipe.stage2_path == "tf32", (
        f"after reset path {pipe.stage2_path!r} != 'tf32' — override leaked?"
    )
    assert (b_after["key_photo"].to_numpy() == flags_b_clean).all(), (
        "album B's keys changed after an override had been set and cleared —"
        " the stale override (or fallback residue) leaked across albums"
    )
    # the ONNX path genuinely ran again (only the ONNX branch writes this)
    assert getattr(pipe, "_tf_std_last", None) is not None


# --------------------------------------------- 8. 10k album peak memory ------

_CHILD_SRC = r'''
import sys, time, json, ctypes, ctypes.wintypes as wt
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[1] + "/src")
import numpy as np, pandas as pd
from src.official_scorer import INPUT_COLUMNS
import solution_pipeline as sp

n = 10000
pois = ["Old Town", "Harbour", "Market Square", "Arena Hall", "Main Stage"]
base = pd.Timestamp("2026-05-01T09:00:00+00:00")
rows = []
for i in range(n):
    caption = json.dumps({"<TITLE>": f"burst {i}",
                          "<GIST>": f"photo {i} at {pois[(i // 1000) % len(pois)]}"})
    rows.append({
        "event_id": f"p{i:06d}",
        "timestamp": (base + pd.Timedelta(seconds=300 * i)).isoformat(),
        "Gap_from_prev": 300.0 if i else 0.0,
        "Labels": "person building",
        "POI": pois[(i // 1000) % len(pois)],
        "POI_cat": "landmark",
        "AOI": "Downtown",
        "AOI_cat": "poi area",
        "city": "Krakow",
        "district": "Krakow Center",
        "lat": 50.0647 + (i % 7) * 1e-4,
        "lng": 19.9450 + (i % 5) * 1e-4,
        "Caption": caption,
    })
df = pd.DataFrame(rows)[INPUT_COLUMNS]

sp.DEFAULTS["tf_column"] = True
pipe = sp.SolutionPipeline()
t0 = time.perf_counter()
out = pipe.process_album(df)
elapsed = time.perf_counter() - t0

kernel32 = ctypes.windll.kernel32
psapi = ctypes.windll.psapi
kernel32.GetCurrentProcess.restype = wt.HANDLE

SZ = ctypes.c_size_t  # Win32 SIZE_T (ctypes.wintypes has no SIZE_T attribute)

class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", SZ), ("WorkingSetSize", SZ),
                ("QuotaPeakPagedPoolUsage", SZ),
                ("QuotaPagedPoolUsage", SZ),
                ("QuotaPeakNonPagedPoolUsage", SZ),
                ("QuotaNonPagedPoolUsage", SZ),
                ("PagefileUsage", SZ), ("PeakPagefileUsage", SZ)]

pmc = PMC()
pmc.cb = ctypes.sizeof(PMC)
psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
psapi.GetProcessMemoryInfo.restype = wt.BOOL
if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(),
                                  ctypes.byref(pmc), pmc.cb):
    print("RESULT " + json.dumps({"error": "GetProcessMemoryInfo failed"}))
    sys.exit(1)
print("RESULT " + json.dumps({
    "peak_mb": pmc.PeakWorkingSetSize / (1024 * 1024),
    "elapsed_s": elapsed,
    "rows": len(out),
    "path": pipe.stage2_path,
}))
'''


@pytest.mark.skipif(sys.platform != "win32", reason="ctypes psapi is Windows-only")
def test_08_10k_album_peak_working_set_under_budget():
    """Peak memory of a 10k-photo album through the WIRED pipeline (fresh
    subprocess so the process high-water mark is the seam's own).  Isolated
    gate measured 371 MB; budget 1500 MB.  In-album wall time budget 60 s
    (same contract as tests/test_robustness.py::test_09)."""
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_SRC, str(REPO_ROOT)],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0:
        pytest.fail(
            "10k memory child crashed (rc=%s)\nstderr tail:\n%s"
            % (proc.returncode, proc.stderr[-2000:])
        )
    marker = proc.stdout.rfind("RESULT ")
    assert marker != -1, f"child printed no RESULT line; stdout tail: {proc.stdout[-500:]}"
    payload = json.loads(proc.stdout[marker + len("RESULT "):].splitlines()[0])
    assert "error" not in payload, payload["error"]
    assert payload["rows"] == 10000, f"child rows {payload['rows']} != 10000"
    assert payload["peak_mb"] < 1500.0, (
        f"10k album peaked at {payload['peak_mb']:.0f} MB (budget 1500 MB)"
    )
    assert payload["elapsed_s"] < 60.0, (
        f"10k album took {payload['elapsed_s']:.1f}s in-child (budget 60 s)"
    )
