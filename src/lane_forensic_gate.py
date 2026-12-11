"""Lane FORENSIC — step 3: paired-CV gate for a frozen selection rule.

Serving-exact paired GroupKFold(5): base arm = pipe.process_album output;
treatment arm = the SAME reconstruction with the frozen per-row score bump
applied to the stage-2 scores inside the selection (the last pipeline step;
segmentation/types/stage-1/stage-2 are untouched, so the paired delta
isolates the rule).  Official scorer, per-album paired deltas, adopt rule
(written before measuring, same as every lane): ADOPT only if paired mean
total delta > 2 SE AND > +0.3.

FROZEN_VARIANTS must be filled (name, predicate, lambda) from the
--derive/--eval evidence BEFORE running; the script refuses to run empty.

KNOWN harness caveat (inherited from the lane_d pattern, both arms share
it): the pipe dict omits boundary_model, so process_album lazy-loads the
shipped all-40 boundary_model.pkl — held-out albums are segmented
in-sample.  Paired deltas stay internally valid; absolute levels inherit
the caveat.

Usage:  .venv/Scripts/python.exe -I -u src/lane_forensic_gate.py
Writes: eval_out/lane_forensic_gate.txt
"""

from __future__ import annotations

import glob
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model  # noqa: E402

OUT = ROOT / "eval_out" / "lane_forensic_gate.txt"
TOKEN_RE = re.compile(r"[a-z0-9]+")

# ---------------------------------------------------------------------------
# FROZEN_VARIANTS from lane_forensic_signals --eval accounting (two-sided
# counterfactual on the reconstruction records).  kind: "all" bumps every
# lexicon row; "belowcut" bumps only rows the pre-bump stage-2 ranking
# places at/after the k_pred cut (both serving-computable inside the
# selection).  LEX_SHARP: pre-registered freeze criteria (fire <=3.5%,
# album-wide lift >=2.2x, sibling net > 0 on both album halves of
# burst_dataset.pkl); 9 of the 13 tokens are absent from the shipped
# _EMOTION_WORDS lexicon.
# ---------------------------------------------------------------------------
_LEX_SHARP = ("overexposed", "laughing", "smiles", "landscape", "orientation",
              "portrait", "detailed", "clapping", "pose", "selfie", "strings",
              "together", "toast")
FROZEN_VARIANTS: list[tuple[str, float, str]] = [
    ("sharp_all_l025", 0.25, "all"),
    ("sharp_all_l035", 0.35, "all"),
]


def _lex_hit(title: str, gist: str) -> bool:
    ws = set(TOKEN_RE.findall((gist or "").lower())) | set(
        TOKEN_RE.findall((title or "").lower()))
    return any(w in ws for w in _LEX_SHARP)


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


def _reconstruct(pipe, work, pred):
    """Serving-identical internals + replica flags (asserted)."""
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
    replica = np.zeros(n_rows, dtype=int)
    for sid, positions in members.items():
        for j in sp._pick_story_keys(positions, texts, titles, s2, counts.get(sid, 1)):
            replica[j] = 1
    assert (replica == pick_o).all(), "selection replica mismatch"
    # predicted-scope occurrence flags for predicates
    occ_last_pred = np.zeros(n_rows, dtype=int)
    beat_last_pred = np.zeros(n_rows, dtype=int)
    for sid, positions in members.items():
        pos = sorted(positions, key=lambda q: int(ts_cnt[q]))
        runs: list[list[int]] = []
        for q in pos:
            if runs and titles[runs[-1][-1]] == titles[q]:
                runs[-1].append(q)
            else:
                runs.append([q])
        for b in runs:
            for r_, q in enumerate(b):
                if r_ == len(b) - 1:
                    beat_last_pred[q] = 1
        occ: dict[str, list[int]] = {}
        for q in pos:
            occ.setdefault(titles[q], []).append(q)
        for js in occ.values():
            occ_last_pred[js[-1]] = 1
    return dict(order=order, ordered=ordered, cols=cols, story_ids_o=story_ids_o,
                s2=s2, members=members, counts=counts, texts=texts, titles=titles,
                occ_last_pred=occ_last_pred, beat_last_pred=beat_last_pred)


def main() -> int:
    if not FROZEN_VARIANTS:
        print("FROZEN_VARIANTS is empty - freeze rules from --eval output first.")
        return 2
    assert len(FROZEN_VARIANTS) <= 2, "kill-rule: at most 2 gate variants"
    lines: list[str] = []
    say = lines.append
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)
    folds = list(np.array_split(np.arange(n), 5))
    names = [v[0] for v in FROZEN_VARIANTS]
    totals: dict[str, dict[str, float]] = {"base": {}}
    hls: dict[str, dict[str, float]] = {"base": {}}
    for nm in names:
        totals[nm] = {}
        hls[nm] = {}

    for f, test_idx in enumerate(folds):
        t0 = time.perf_counter()
        test_idx = [int(i) for i in test_idx]
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)
        pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0, "stage2_model": None,
        })
        pipe.stage2_model = fit_stage2_model(train_albums, arts, pipe)

        for i in test_idx:
            p, album = albums[i]
            stem = Path(p).stem
            work = album[INPUT_COLUMNS].copy()
            pred = pipe.process_album(work)
            s0 = score_album(pred, album)
            totals["base"][stem] = 100 * s0["total"]
            hls["base"][stem] = 100 * s0["highlights"]

            ctx = _reconstruct(pipe, work, pred)  # asserts replica == serving
            order = ctx["order"]
            ordered = ctx["ordered"]
            raw = ordered[ctx["cols"]["caption"]].tolist()
            gist_tokens = [TOKEN_RE.findall(
                str(sp.parse_caption(c).get("<GIST>", "")).lower()) if isinstance(c, str) else []
                for c in raw]
            title_tokens = [TOKEN_RE.findall(ctx["titles"][j].lower()) for j in range(len(raw))]

            for name, lam, kind in FROZEN_VARIANTS:
                n_rows = len(raw)
                if kind == "belowcut":
                    # pre-bump ranks per story (serving's own ordering rule)
                    rank_arr = np.full(n_rows, 10**6, dtype=int)
                    karr = np.zeros(n_rows, dtype=int)
                    for sid, positions in ctx["members"].items():
                        pos_scores = ctx["s2"][positions].astype(float) \
                            - np.arange(len(positions)) * 1e-9
                        order_by = np.argsort(-pos_scores, kind="stable")
                        for r_, local_j in enumerate(order_by):
                            rank_arr[positions[local_j]] = r_
                        kk = ctx["counts"].get(sid, 1)
                        for q in positions:
                            karr[q] = kk
                bump = np.zeros(n_rows)
                for j in range(n_rows):
                    if ctx["story_ids_o"][j] == sp.NOISE_ID:
                        continue
                    if not _lex_hit(ctx["titles"][j], " ".join(gist_tokens[j])):
                        continue
                    if kind == "belowcut" and rank_arr[j] < karr[j]:
                        continue
                    bump[j] = lam
                if bump.any():
                    s2x = ctx["s2"] + bump
                else:
                    s2x = ctx["s2"]
                flags = np.zeros(n_rows, dtype=int)
                for sid, positions in ctx["members"].items():
                    for j in sp._pick_story_keys(positions, ctx["texts"],
                                                 ctx["titles"], s2x,
                                                 ctx["counts"].get(sid, 1)):
                        flags[j] = 1
                key_out = np.full(n_rows, sp.NOT_KEY, dtype=object)
                key_out[order] = np.where(flags == 1, sp.KEY_PHOTO, sp.NOT_KEY)
                pred_x = pred.copy()
                pred_x["key_photo"] = key_out
                sx = score_album(pred_x, album)
                totals[name][stem] = 100 * sx["total"]
                hls[name][stem] = 100 * sx["highlights"]
        say(f"fold {f}: done in {time.perf_counter() - t0:.0f}s")

    stems = sorted(totals["base"])
    say("")
    say(f"albums scored: {len(stems)}   (replica asserted serving-exact per album)")
    say(f"base: mean_total={np.mean([totals['base'][s] for s in stems]):.2f}  "
        f"mean_hl={np.mean([hls['base'][s] for s in stems]):.2f}")
    for nm in names:
        d = np.array([totals[nm][s] - totals["base"][s] for s in stems])
        dh = np.array([hls[nm][s] - hls["base"][s] for s in stems])
        mean, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        hm, hse = float(dh.mean()), float(dh.std(ddof=1) / np.sqrt(len(dh)))
        say(f"{nm}: paired dTotal {mean:+.3f} SE {se:.3f} (>2SE {mean > 2 * se}, >+0.3 {mean > 0.3})  "
            f"dHl {hm:+.3f} SE {hse:.3f}")
        for ff, test_idx in enumerate(folds):
            dd = [totals[nm][Path(albums[i][0]).stem] - totals["base"][Path(albums[i][0]).stem]
                  for i in test_idx]
            say(f"  fold {ff}: {np.mean(dd):+.3f}")
        adopt = mean > 2 * se and mean > 0.3
        say(f"  DECISION: {'ADOPT' if adopt else 'REJECT'} (rule: mean > 2 SE and > +0.3)")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
