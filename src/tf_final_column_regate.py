"""Re-gate the SHIPPED configuration: stage-2 trained on the FINAL model's
own column, served with the same column.

Why: the lane's gate (+2.62) measured fold-model OOF scores, but the shipped
artifact serves the final all-40 model's scores — a different model
(measured correlation vs the fold models: 0.65, linear residual 76% of the
signal — not fixable by calibration).  The sharp/soft shift is measured
~0 (IS-mean - OOF = -0.0012 +/- 0.041), so training on the final model's
in-sample column is distribution-equivalent to serving it.  This re-gate is
the honest paired measurement of what P14 ships: per fold, stage-2 trained
on (base + final-column) over the fold's train albums, held albums served
with the same final column via _tf_override, paired vs base, official scorer.

Pre-written gate (same as every lane): paired mean dTotal > 2 SE and > +0.3.

Usage:  .venv/Scripts/python.exe -I -u src/tf_final_column_regate.py
Writes: eval_out/tf_final_column_regate.txt
"""

from __future__ import annotations

import glob
import pickle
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

COLUMN_PKL = ROOT / "eval_out" / "tf_final_column.pkl"


def compute_final_column() -> dict[str, dict[int, float]]:
    """The final int8 model's score per (album, ts) over all rows."""
    pipe = sp.SolutionPipeline()
    state = pipe._tf_state()
    assert state is not None, "ORT seam unavailable"
    tok, sess = state["tokenizer"], state["sess"]
    out: dict[str, dict[int, float]] = {}
    for p in sorted(glob.glob(str(ROOT / "train" / "*.txt"))):
        stem = Path(p).stem
        album = pd.read_csv(p, sep="\t")
        cols = sp.resolve_columns(album)
        texts = sp.key_photo_texts(
            album[cols["caption"]].tolist(),
            album[cols["labels"]].tolist() if "labels" in cols else None)
        enc = tok.encode_batch(texts)
        xids = np.asarray(enc[0], dtype=np.int64)
        xm = np.asarray(enc[1], dtype=np.int64)
        xt = np.asarray(enc[2], dtype=np.int64)
        n = len(texts)
        sig = np.empty(n, dtype=float)
        b = 32
        for s in range(0, n, b):
            rows = min(s + b, n) - s
            xi = np.zeros((b, sp._TF_MAX_LEN), dtype=np.int64)
            xmz = np.zeros((b, sp._TF_MAX_LEN), dtype=np.int64)
            xtz = np.zeros((b, sp._TF_MAX_LEN), dtype=np.int64)
            xi[:rows] = xids[s:s + rows]
            xmz[:rows] = xm[s:s + rows]
            xtz[:rows] = xt[s:s + rows]
            logits = sess.run(None, {"input_ids": xi, "attention_mask": xmz,
                                     "token_type_ids": xtz})[0]
            sig[s:s + rows] = 1.0 / (1.0 + np.exp(-logits[:rows, 0].astype(float)))
        ns, _v = sp._parse_timestamps(album[cols["timestamp"]])
        out[stem] = {int(t): float(v) for t, v in zip(ns, sig)}
        print(f"  {stem}: {n} rows", flush=True)
    return out


def main() -> int:
    if COLUMN_PKL.is_file():
        with open(COLUMN_PKL, "rb") as fh:
            final_col = pickle.load(fh)
        print(f"loaded cached final column ({len(final_col)} albums)")
    else:
        print("computing the final model's int8 column over all albums...")
        final_col = compute_final_column()
        with open(COLUMN_PKL, "wb") as fh:
            pickle.dump(final_col, fh)
        print("cached ->", COLUMN_PKL.name)

    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(Path(p).stem, pd.read_csv(p, sep="\t")) for p in paths]
    names = [s for s, _ in albums]
    folds = [names[i:i + 8] for i in range(0, 40, 8)]
    df_by = dict(albums)

    FPMAP: dict[tuple[int, tuple[int, ...]], str] = {}
    for s, df in albums:
        cols = sp.resolve_columns(df)
        ns, _v = sp._parse_timestamps(df[cols["timestamp"]])
        FPMAP[(len(df), tuple(sorted(int(t) for t in ns)))] = s

    lines: list[str] = []
    base_totals: dict[str, float] = {}
    tf_totals: dict[str, float] = {}
    base_hls: dict[str, float] = {}
    tf_hls: dict[str, float] = {}
    for f, held in enumerate(folds):
        t0 = time.time()
        train = [df for s, df in albums if s not in held]
        arts = fit_artifacts(train)
        pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "type_char_vectorizer": arts.get("type_char_vectorizer"),
            "boundary_vectorizer": arts["type_vectorizer"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0, "stage2_model": False, "burst_model": False,
            "boundary_model": False, "type_photo_vectorizer": None,
            "type_photo_model": None,
        })
        original_matrix = pipe._stage2_feature_matrix

        def matrix_with_tf(ordered, cols, story_ids, photo_scores):
            base = original_matrix(ordered, cols, story_ids, photo_scores)
            ts = [int(t) for t in sp._parse_timestamps(ordered[cols["timestamp"]])[0]]
            stem = FPMAP.get((len(ordered), tuple(sorted(ts))))
            if stem is None:
                raise SystemExit("FAIL: fingerprint")
            ns_map = final_col[stem]
            tf = np.array([ns_map.get(t, 0.0) for t in ts], dtype=float)
            if story_ids is not None:
                tf[np.asarray(story_ids) == sp.NOISE_ID] = 0.0
            return np.hstack([base, tf.reshape(-1, 1)])

        pipe._stage2_feature_matrix = matrix_with_tf
        clf = fit_stage2_model(train, arts, pipe)
        if getattr(clf, "n_features_in_", 0) != 32:
            raise SystemExit(f"FAIL: fold {f} width")
        pipe.stage2_model = clf
        pipe._stage2_feature_matrix = original_matrix  # serving uses the wired seam
        print(f"fold {f}: fitted in {time.time()-t0:.0f}s", flush=True)

        for s in held:
            df = df_by[s]
            work = df[INPUT_COLUMNS].copy()
            cols = sp.resolve_columns(work)
            pred_base = pipe.process_album(work)
            s0 = score_album(pred_base, df)
            base_totals[s] = 100 * s0["total"]
            base_hls[s] = 100 * s0["highlights"]

            # the serving tf column: the album's own final-column values in
            # the ordered view
            ns, _v = sp._parse_timestamps(work[cols["timestamp"]])
            tie_col = next((c for c in work.columns
                            if sp._normalize_column(c) == "event id"),
                           cols["caption"])
            tie_rank = np.argsort(
                np.array([sp._safe_str(v) for v in work[tie_col].tolist()],
                         dtype=object), kind="stable").argsort()
            order = np.lexsort((tie_rank, ns))
            ns_map = final_col[s]
            tf_ordered = np.array([ns_map.get(int(t), 0.0)
                                   for t in (int(x) for x in ns[order])], dtype=float)
            pred0_story = pred_base["story_id"].to_numpy(str)[order]
            tf_ordered[np.asarray(pred0_story) == sp.NOISE_ID] = 0.0
            pipe._tf_override = tf_ordered
            pred_tf = pipe.process_album(work)
            pipe._tf_override = None
            if pipe.stage2_path != "tf32":
                raise SystemExit(f"FAIL: {s} served via {pipe.stage2_path}")
            s1 = score_album(pred_tf, df)
            tf_totals[s] = 100 * s1["total"]
            tf_hls[s] = 100 * s1["highlights"]
        print(f"fold {f}: scored", flush=True)

    stems = sorted(base_totals)
    d = np.array([tf_totals[s] - base_totals[s] for s in stems])
    dh = np.array([tf_hls[s] - base_hls[s] for s in stems])
    mean, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    hm, hse = float(dh.mean()), float(dh.std(ddof=1) / np.sqrt(len(dh)))
    lines = [
        f"rows compared: {len(stems)}",
        f"base: mean_total={np.mean(list(base_totals.values())):.2f} "
        f"mean_hl={np.mean(list(base_hls.values())):.2f}",
        f"final-column arm: paired dTotal {mean:+.3f} SE {se:.3f} "
        f"(>2SE {mean > 2 * se}, >+0.3 {mean > 0.3})  dHl {hm:+.3f} SE {hse:.3f}",
    ]
    for f, held in enumerate(folds):
        dd = [tf_totals[s] - base_totals[s] for s in held]
        lines.append(f"  fold {f}: {np.mean(dd):+.3f}")
    lines.append(f"DECISION: {'ADOPT' if (mean > 2 * se and mean > 0.3) else 'REJECT'} "
                 f"(rule: mean > 2 SE and > +0.3)")
    out = ROOT / "eval_out" / "tf_final_column_regate.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if (mean > 2 * se and mean > 0.3) else 1


if __name__ == "__main__":
    raise SystemExit(main())
