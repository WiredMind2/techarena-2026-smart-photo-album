"""Transformer-seam tests (US-015): primary engagement + mandated fallback."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import solution_pipeline as sp
from src.synth_data import make_album


@pytest.fixture(scope="module")
def pipe():
    return sp.SolutionPipeline()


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
