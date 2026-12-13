"""Transformer-seam tests (US-015): primary engagement + mandated fallback."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import solution_pipeline as sp
from src.synth_data import make_album


@pytest.fixture(scope="module")
def pipe():
    # The server candidate opts out of this optional column. These tests
    # exercise the ONNX path and its failure modes explicitly.
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sp.DEFAULTS, "tf_column", True)
        yield sp.SolutionPipeline()


def test_release_default_uses_31_column_fallback():
    assert sp.DEFAULTS["tf_column"] is False
    album = make_album(n_stories=6, seed=3, photos_per_story=(6, 10)).drop(
        columns=["story_id", "story_type", "key_photo"])
    release = sp.SolutionPipeline()
    release.process_album(album)
    assert release.stage2_path == "fallback31"


def test_tf_primary_engages(pipe):
    album = make_album(n_stories=6, seed=3, photos_per_story=(6, 10)).drop(
        columns=["story_id", "story_type", "key_photo"])
    out = pipe.process_album(album)
    assert pipe.stage2_path == "tf32"
    # synthetic captions score near-constantly (the known false-alarm); the
    # variance gate on real captions lives in build_submission's probe
    assert getattr(pipe, "_tf_std_last", 0.0) > 0.0
    assert len(out) == len(album)


def test_tf_seam_failure_falls_back_to_31col(pipe):
    album = make_album(n_stories=6, seed=4, photos_per_story=(6, 10)).drop(
        columns=["story_id", "story_type", "key_photo"])
    pipe._tf_state_cached = False  # force the seam unavailable (cached miss)
    try:
        out = pipe.process_album(album)
        assert pipe.stage2_path == "fallback31"
        assert len(out) == len(album)
        assert set(out["key_photo"].unique()) <= {"Y", "-"}
    finally:
        if hasattr(pipe, "_tf_state_cached"):
            del pipe._tf_state_cached  # restore the uninitialized seam


def test_tf_scores_noise_rows_are_zero(pipe):
    album = make_album(n_stories=6, seed=5, photos_per_story=(6, 10)).drop(
        columns=["story_id", "story_type", "key_photo"])
    work = album.copy()
    cols = sp.resolve_columns(work)
    pred = pipe.process_album(work.copy())
    story_ids = pred["story_id"].to_numpy(str)
    tf = pipe._tf_scores(work, cols, story_ids)
    assert len(tf) == len(work)
    assert all(tf[j] == 0.0 for j, sid in enumerate(story_ids) if sid == sp.NOISE_ID)
    assert any(tf[j] > 0.0 for j, sid in enumerate(story_ids) if sid != sp.NOISE_ID)


def test_onnx_session_reuses_ort_131(pipe):
    state = pipe._tf_state()
    assert state is not None
    import onnxruntime as ort
    assert ort.__version__ == "1.31.1"
    state2 = pipe._tf_state()
    assert state2 is state  # cached per instance


def test_guard_forced_skip_matches_tf_disabled_output(pipe):
    """Forcing the guard's clock over the limit must drop to fallback31 and
    produce the same output as running with the tf column disabled."""
    album = make_album(n_stories=6, seed=6, photos_per_story=(50, 55)).drop(
        columns=["story_id", "story_type", "key_photo"])
    saved = sp.time.perf_counter
    sp.time.perf_counter = lambda: saved() * 1e6  # inflate every elapsed x1e6
    try:
        out_skip = pipe.process_album(album.copy())
        assert pipe.stage2_path == "fallback31"
        assert "TfSkip" in pipe.tf_skip_reason
    finally:
        sp.time.perf_counter = saved
    saved_default = sp.DEFAULTS["tf_column"]
    sp.DEFAULTS["tf_column"] = False
    try:
        out_disabled = pipe.process_album(album.copy())
    finally:
        sp.DEFAULTS["tf_column"] = saved_default
    assert out_skip.to_csv(sep="\t", index=False) == out_disabled.to_csv(
        sep="\t", index=False)


def test_guard_warmup_excludes_small_albums_from_checks(pipe):
    """An album with fewer than 256 active rows never reaches the guard's
    warm-up threshold, so even an absurdly inflated clock must serve tf32
    (checks only fire from batch 8 onward, and never after the last batch)."""
    album = make_album(n_stories=6, seed=7, photos_per_story=(8, 10)).drop(
        columns=["story_id", "story_type", "key_photo"])
    saved = sp.time.perf_counter
    sp.time.perf_counter = lambda: saved() * 1e6
    try:
        out = pipe.process_album(album.copy())
        assert pipe.stage2_path == "tf32"
        assert len(out) == len(album)
    finally:
        sp.time.perf_counter = saved
