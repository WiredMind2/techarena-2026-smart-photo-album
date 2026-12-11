"""Quantify the int8 quantization impact on the final metric.

Per fold: fold-fitted arts + the fold's 32-column stage-2 (same recipe as
src/tf_serving_replica.py), but the held albums' `_tf_override` carries the
SHIPPED int8 path's scores (embedded tokenizer + ORT 1.31.1 on the fold's
own build_ranker_inputs texts) instead of the cross-fitted fp32-ish scores
the lane's gate used.  Per-album totals vs the lane's xfit totals then
isolate exactly what the quantization noise does to the picks.

Also counts selection flips: key flags int8 vs the lane's harness flags are
not directly stored, so the comparison is album-total level (the scorer's
own granularity).

Usage:  .venv/Scripts/python.exe -I -u src/tf_int8_impact.py
Writes: eval_out/tf_int8_impact.txt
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


def _ordered_view(work: pd.DataFrame, cols: dict[str, str]):
    ts_ns, _v = sp._parse_timestamps(work[cols["timestamp"]])
    tie_col = next((c for c in work.columns
                    if sp._normalize_column(c) == "event id"), cols["caption"])
    tie_rank = np.argsort(
        np.array([sp._safe_str(v) for v in work[tie_col].tolist()], dtype=object),
        kind="stable").argsort()
    order = np.lexsort((tie_rank, ts_ns))
    return order


def _ts_ns_list(series) -> list[int]:
    ns, _v = sp._parse_timestamps(series)
    return [int(t) for t in ns]


def main() -> int:
    with open(ROOT / "eval_out" / "lane_t2_scores.pkl", "rb") as fh:
        table = pickle.load(fh)
    with open(ROOT / "eval_out" / "lane_t2_per_album.pkl", "rb") as fh:
        reference = {r["album"]: r for r in pickle.load(fh)["rows"]}

    # int8 scorer state (shipped seam pieces, guard bypassed)
    pipe_state = sp.SolutionPipeline()
    state = pipe_state._tf_state()
    assert state is not None, "ORT seam unavailable"
    tok, sess = state["tokenizer"], state["sess"]

    def int8_scores(texts: list[str]) -> np.ndarray:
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
        return sig

    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(Path(p).stem, pd.read_csv(p, sep="\t")) for p in paths]
    names = [s for s, _ in albums]
    folds = [names[i:i + 8] for i in range(0, 40, 8)]
    df_by = dict(albums)

    lines: list[str] = []
    deltas: list[float] = []
    for f, held in enumerate(folds):
        train = [df for s, df in albums if s not in held]
        t0 = time.time()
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
        cf = {s: table["scores_by_model"][table["fold_of_album"][s]].get(s, {})
              for s in names}
        original_matrix = pipe._stage2_feature_matrix
        FPMAP: dict[tuple[int, tuple[int, ...]], str] = {}
        for s, df in albums:
            cols = sp.resolve_columns(df)
            ts = _ts_ns_list(df[cols["timestamp"]])
            FPMAP[(len(df), tuple(sorted(ts)))] = s

        def matrix_with_tf(ordered, cols, story_ids, photo_scores):
            base = original_matrix(ordered, cols, story_ids, photo_scores)
            ts = _ts_ns_list(ordered[cols["timestamp"]])
            stem = FPMAP.get((len(ordered), tuple(sorted(ts))))
            if stem is None:
                raise SystemExit("FAIL: fingerprint")
            ns_map_raw = cf[stem]
            ns_map = {int(pd.Timestamp(k).value) if isinstance(k, str) else int(k): float(v)
                      for k, v in ns_map_raw.items()}
            tf = np.zeros(len(ordered), dtype=float)
            for j, ts in enumerate(_ts_ns_list(ordered[cols["timestamp"]])):
                tf[j] = ns_map.get(ts, 0.0)  # harness rule
            if story_ids is not None:
                tf[np.asarray(story_ids) == sp.NOISE_ID] = 0.0
            return np.hstack([base, tf.reshape(-1, 1)])

        pipe._stage2_feature_matrix = matrix_with_tf
        clf = fit_stage2_model(train, arts, pipe)
        if getattr(clf, "n_features_in_", 0) != 32:
            raise SystemExit(f"FAIL: fold {f} width")
        pipe.stage2_model = clf
        pipe._stage2_feature_matrix = original_matrix
        print(f"fold {f}: fitted in {time.time()-t0:.0f}s", flush=True)

        for s in held:
            df = df_by[s]
            work = df[INPUT_COLUMNS].copy()
            cols = sp.resolve_columns(work)
            order = _ordered_view(work, cols)
            ordered = work.iloc[order].reset_index(drop=True)
            pred0 = pipe.process_album(work)  # grouping source
            story_ids = pred0["story_id"].to_numpy(str)[order]
            texts = pipe.build_ranker_inputs(ordered, cols, story_ids)
            sig = int8_scores(texts)
            sig[np.asarray(story_ids) == sp.NOISE_ID] = 0.0
            pipe._tf_override = sig
            pred = pipe.process_album(work)
            pipe._tf_override = None
            if pipe.stage2_path != "tf32":
                raise SystemExit(f"FAIL: {s} served via {pipe.stage2_path}")
            sc = score_album(pred, df)
            got = 100 * sc["total"]
            want = float(reference[s]["xfit_total"])
            d = got - want
            deltas.append(d)
            lines.append(f"{s}: int8 {got:.3f} vs fp32-xfit {want:.3f} "
                         f"(d={d:+.3f})")
        print(f"fold {f}: done", flush=True)

    arr = np.array(deltas)
    lines.append("")
    lines.append(f"int8-vs-fp32 paired delta: mean {arr.mean():+.3f}, "
                 f"std {arr.std(ddof=1):.3f}, max |d| {np.abs(arr).max():.3f}")
    lines.append(f"albums beyond +/-0.3 of the fp32 numbers: "
                 f"{int((np.abs(arr) > 0.3).sum())}/40")
    out = ROOT / "eval_out" / "tf_int8_impact.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-4:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
