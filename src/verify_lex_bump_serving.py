"""Verify the Lane FORENSIC adopted rule is wired serving-exact.

For all 40 kit albums, run the shipped pipeline (all artifacts loaded from
pipeline_data/) and compare its key flags against a manual reconstruction:
internals identical to src/lane_forensic_gate.py::_reconstruct, with the
frozen bump (lex_sharp_bump=0.25, TITLE/GIST token hit) applied to the
stage-2 scores before _pick_story_keys.  A 40/40 match proves the serving
edit is exactly the gate's treatment arm.

Usage:  .venv/Scripts/python.exe -I src/verify_lex_bump_serving.py
"""

from __future__ import annotations

import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import INPUT_COLUMNS  # noqa: E402

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _lex_hit(title: str, gist: str) -> bool:
    ws = set(TOKEN_RE.findall((gist or "").lower())) | set(
        TOKEN_RE.findall((title or "").lower()))
    return any(w in ws for w in sp._LEX_SHARP)


def _ordered_view(album: pd.DataFrame):
    cols = sp.resolve_columns(album)
    ts_ns, _valid = sp._parse_timestamps(album[cols["timestamp"]])
    tie_col = next(
        (c for c in album.columns if sp._normalize_column(c) == "event id"),
        cols["caption"],
    )
    tie_rank = np.argsort(
        np.array([sp._safe_str(v) for v in album[tie_col].tolist()], dtype=object),
        kind="stable",
    ).argsort()
    order = np.lexsort((tie_rank, ts_ns))
    return order, cols


def main() -> int:
    pipe = sp.SolutionPipeline()
    lam = float(sp.DEFAULTS["lex_sharp_bump"])
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    n_ok = 0
    for p in paths:
        album = pd.read_csv(p, sep="\t")
        work = album[INPUT_COLUMNS].copy()
        pred = pipe.process_album(work)

        order, cols = _ordered_view(work)
        ordered = work.iloc[order].reset_index(drop=True)
        n_rows = len(ordered)
        story_ids_o = pred["story_id"].to_numpy(str)[order]
        pick_o = np.array([1 if v == sp.KEY_PHOTO else 0
                           for v in pred["key_photo"].to_numpy(str)])
        raw = ordered[cols["caption"]].tolist()
        labels = ([sp._safe_str(v) for v in ordered[cols["labels"]].tolist()]
                  if "labels" in cols else None)
        titles = [str(sp.parse_caption(c).get("<TITLE>", ""))
                  if isinstance(c, str) else "" for c in raw]
        texts = sp.key_photo_texts(raw, labels)
        if sp.DEFAULTS.get("context_window_text"):
            texts = pipe._add_story_context(texts, titles, story_ids_o)
        s1 = pipe.key_ranker.predict_proba(pipe.key_vectorizer.transform(texts))[:, 1]
        s2 = pipe._stage2_scores(ordered, cols, story_ids_o, s1)
        if s2 is None:
            s2 = s1
        ts_cnt, valid_cnt = sp._parse_timestamps(ordered[cols["timestamp"]])
        try:
            noise_proba_cnt = pipe.noise_model.predict_proba(
                pipe.noise_vectorizer.transform(sp.key_photo_texts(raw, labels)))[:, 1]
        except Exception:
            noise_proba_cnt = np.zeros(n_rows)
        counts = sp._story_key_counts(
            story_ids_o, pipe.count_model, ordered=ordered, cols=cols,
            ts_ns=ts_cnt, valid_ts=valid_cnt, noise_proba=noise_proba_cnt,
            titles=titles)
        members: dict[str, list[int]] = {}
        for j, sid in enumerate(story_ids_o):
            if sid != sp.NOISE_ID:
                members.setdefault(sid, []).append(j)

        # frozen bump, identical to the gate's treatment arm
        bump = np.zeros(n_rows)
        for j in range(n_rows):
            if story_ids_o[j] == sp.NOISE_ID:
                continue
            gist = (str(sp.parse_caption(raw[j]).get("<GIST>", "")).lower()
                    if isinstance(raw[j], str) else "")
            if _lex_hit(titles[j], gist):
                bump[j] = lam
        s2x = s2 + bump if bump.any() else s2

        flags = np.zeros(n_rows, dtype=int)
        for sid, positions in members.items():
            for j in sp._pick_story_keys(positions, texts, titles, s2x,
                                         counts.get(sid, 1)):
                flags[j] = 1
        if (flags == pick_o).all():
            n_ok += 1
        else:
            print(f"MISMATCH {Path(p).stem}: "
                  f"{int((flags != pick_o).sum())} rows differ")
    print(f"replica match: {n_ok}/{len(paths)} albums (bump lambda={lam})")
    return 0 if n_ok == len(paths) else 1


if __name__ == "__main__":
    raise SystemExit(main())
