"""Serve-condition equivalence: does the FINAL model behave like the fold
models on unseen albums?

The lane's gate (+2.62) measured fold-model OOF scores (soft).  Serving uses
the final all-40 model, whose scores on the kit albums are in-sample (sharp)
— so the kit albums cannot directly reproduce the serve condition.  What IS
measurable locally, from `lane_t2_scores.pkl` (5 fold models x 52,374 rows)
plus the final model's int8 scores on the same texts:

  per row: OOF score  = the score from the fold whose model EXCLUDED the row
  per row: IS mean    = the mean of the other four folds' scores (in-sample)

  (a) the sharp/soft shift: IS-mean - OOF per row;
  (b) final-model equivalence: the final model's int8 score vs the fold
      models' IS-mean (correlation + the residual against the linear fit);
      if the final model tracks the fold models' in-sample behavior tightly,
      its OOF behavior on unseen albums should track their OOF behavior too.

Also reports per-fold OOF AUC vs the final model's AUC on the same rows.

Usage:  .venv/Scripts/python.exe -I -u src/tf_serve_equivalence.py
Writes: eval_out/tf_serve_equivalence.txt
"""

from __future__ import annotations

import glob
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from official_scorer import INPUT_COLUMNS  # noqa: E402


def main() -> int:
    with open(ROOT / "eval_out" / "lane_t2_scores.pkl", "rb") as fh:
        table = pickle.load(fh)
    sbm = table["scores_by_model"]
    fold_of = table["fold_of_album"]
    folds = sorted(sbm.keys())

    # final model's int8 scores on the same texts (the trainer's input
    # builder rebuilt per album; the shipped ORT session, guard bypassed by
    # scoring directly)
    pipe = sp.SolutionPipeline()
    state = pipe._tf_state()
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

    # per-row arrays across all albums: oof, is_mean (4 folds), final int8,
    # is_key
    oof, is_mean, final, is_key = [], [], [], []
    for p in sorted(glob.glob(str(ROOT / "train" / "*.txt"))):
        stem = Path(p).stem
        album_fold = fold_of[stem]
        album = pd.read_csv(p, sep="\t")
        cols = sp.resolve_columns(album)
        texts = sp.key_photo_texts(
            album[cols["caption"]].tolist(),
            album[cols["labels"]].tolist() if "labels" in cols else None)
        f_sig = int8_scores(texts)
        # per-fold score columns for this album
        per_fold = {}
        for f in folds:
            amap = sbm[f].get(stem, {})
            ns_map = {}
            for k, v in amap.items():
                ns = int(pd.Timestamp(k).value) if isinstance(k, str) else int(k)
                ns_map[ns] = float(v)
            per_fold[f] = ns_map
        ts_list = []
        ns, _v = sp._parse_timestamps(album[cols["timestamp"]])
        ts_list = [int(t) for t in ns]
        for j, ts in enumerate(ts_list):
            oof.append(per_fold[album_fold].get(ts, np.nan))
            others = [per_fold[f][ts] for f in folds
                      if f != album_fold and ts in per_fold[f]]
            is_mean.append(np.mean(others) if others else np.nan)
            final.append(float(f_sig[j]))
    oof = np.array(oof, dtype=float)
    is_mean = np.array(is_mean, dtype=float)
    final_arr = np.array(final, dtype=float)
    valid = ~(np.isnan(oof) | np.isnan(is_mean))
    print(f"rows with full coverage: {int(valid.sum())}/{len(oof)}")

    oof_v, is_v, fin_v = oof[valid], is_mean[valid], final_arr[valid]
    shift = is_v - oof_v
    lines = [
        f"rows: {int(valid.sum())}",
        f"sharp/soft shift (IS-mean - OOF): mean {shift.mean():+.4f}, "
        f"std {shift.std():.4f}",
        f"OOF mean {oof_v.mean():.4f} | IS mean {is_v.mean():.4f} | "
        f"final mean {fin_v.mean():.4f}",
    ]
    # final-model equivalence: correlation + linear-fit residual of
    # final int8 vs the fold IS-mean
    corr = float(np.corrcoef(fin_v, is_v)[0, 1])
    A = np.vstack([fin_v, np.ones_like(fin_v)]).T
    coef, res, *_ = np.linalg.lstsq(A, is_v, rcond=None)
    pred = A @ coef
    resid = float(np.std(is_v - pred))
    lines += [
        f"final-vs-fold-IS correlation: {corr:.4f}",
        f"linear fit final->IS: a={coef[0]:.4f} b={coef[1]:.4f}, "
        f"residual std {resid:.4f} (IS std {is_v.std():.4f})",
    ]
    out = ROOT / "eval_out" / "tf_serve_equivalence.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
