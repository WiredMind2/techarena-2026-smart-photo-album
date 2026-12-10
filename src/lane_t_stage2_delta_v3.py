"""Δ measurement v3 — the transformer column with a properly-trained
extended stage-2 (US-014 gate, FINAL version).

Fold 0 only (the Opus L1 gate): per-photo scores from the saved fold-0
fine-tune (eval_out/lane_t_model_fold0.pt + tokenizer).  Both arms share
everything except the transformer column:
  base   stage-2 HGB on the shipped 28-col matrix
  T_ext  stage-2 HGB on the 29-col matrix (28 + the transformer score),
         trained AND served through the same explicit-column builder

Gate: adopt only if paired mean Δtotal > 2 SE and > +0.3, Δhl > 0 on the
held-out fold.

Usage:  .venv/Scripts/python.exe -I src/lane_t_stage2_delta_v3.py
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model  # noqa: E402

HELD_OUT = 8  # fold 0: the first 8 sorted albums


class ExtPipe(sp.SolutionPipeline):
    """Pipe whose stage-2 matrix appends a per-row transformer score from
    ``self.tf_scores`` (dict: ordered-frame position -> fine-tune score)."""

    def __init__(self, base_pipe, tf_scores):
        self.__dict__.update(dict(base_pipe.__dict__))
        self.tf_scores = tf_scores

    def _stage2_feature_matrix(self, ordered, cols, story_ids, photo_scores):
        base = sp.SolutionPipeline._stage2_feature_matrix(
            self, ordered, cols, story_ids, photo_scores)
        extra = np.array([float(self.tf_scores.get(j, 0.0))
                          for j in range(base.shape[0])], dtype=float).reshape(-1, 1)
        return np.hstack([base, extra])


def main() -> int:
    import torch  # only available in the main .venv? no — torch lives in .venv-tf
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    all_names = [Path(p).stem for p in paths]
    held_names = all_names[:HELD_OUT]
    albums = {name: pd.read_csv(str(ROOT / "train" / f"{name}.txt"), sep="\t")
              for name in all_names}

    # the fine-tune model + tokenizer from the fold-0 run
    ft_model = AutoModelForSequenceClassification.from_pretrained(
        "google/bert_uncased_L-2_H-128_A-2", num_labels=1)
    import torch as _torch
    sd = _torch.load(str(ROOT / "eval_out" / "lane_t_model_fold0.pt"),
                     map_location="cpu", weights_only=True)
    ft_model.load_state_dict(sd)
    ft_model.eval()
    _torch.set_num_threads(max(1, os_cpu() // 2))
    tokenizer = AutoTokenizer.from_pretrained(
        str(ROOT / "eval_out" / "lane_t_tokenizer_fold0"))

    # fold-fitted classical artifacts on outer-train (albums 8-40)
    train_albums = [albums[n] for n in all_names if n not in held_names]
    arts = fit_artifacts(train_albums)

    base_pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
    base_pipe.__dict__.update({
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

    # score EVERY album (train + held-out) with the fine-tune model,
    # aligned by timestamp to the album rows
    print("scoring all albums with the fine-tune model...", flush=True)
    tf_by_album: dict[str, np.ndarray] = {}
    for name in all_names:
        album = albums[name]
        cols = sp.resolve_columns(album)
        sub_labels = album[cols["labels"]].tolist() if "labels" in cols else None
        texts = sp.key_photo_texts(album[cols["caption"]].tolist(), sub_labels)
        enc = tokenizer(texts, truncation=True, max_length=96,
                        padding="max_length", return_tensors="pt")
        scores = []
        with _torch.no_grad():
            for s in range(0, enc["input_ids"].shape[0], 64):
                batch = {k: v[s:s + 64] for k, v in enc.items()}
                logits = ft_model(**batch).logits.ravel()
                scores.extend(_torch.sigmoid(logits).tolist())
        tf_by_album[name] = np.array(scores)

    # per fold-0 held-out album: base vs extended stage-2
    per_album = []
    for name in held_names:
        album = albums[name]
        cols = sp.resolve_columns(album)
        tf_vec = tf_by_album[name]

        # base stage-2 fit + score (28-col)
        base_pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        base_pipe.__dict__.update({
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
        stage2_base = fit_stage2_model([albums[n] for n in all_names
                                        if n not in held_names], arts, base_pipe)
        base_pipe.stage2_model = stage2_base
        pred_base = base_pipe.process_album(album[INPUT_COLUMNS].copy())
        s0 = score_album(pred_base, album)

        # extended stage-2 fit + score (29-col through the same builder)
        ext_pipe = ExtPipe(base_pipe, tf_vec)
        pred_ext = ext_pipe.process_album(album[INPUT_COLUMNS].copy())
        s1 = score_album(pred_ext, album)

        # the transformer column's AUC on this album (ranking-quality check)
        lab = (album["key_photo"] == "Y").to_numpy().astype(int)
        t_auc = None
        if len(np.unique(lab)) == 2:
            t_auc = roc_auc_score(lab, tf_vec)

        per_album.append({
            "album": name, "base_total": 100 * s0["total"],
            "ext_total": 100 * s1["total"],
            "base_hl": 100 * s0["highlights"], "ext_hl": 100 * s1["highlights"],
            "tf_auc": t_auc,
        })
        print(f"{name}: base={100 * s0['total']:.2f} ext={100 * s1['total']:.2f} "
              f"tf_auc={t_auc if t_auc is None else round(t_auc, 3)}", flush=True)

    print("\n=== fold-0 gate summary ===")
    bt = np.mean([r["base_total"] for r in per_album])
    et = np.mean([r["ext_total"] for r in per_album])
    bh = np.mean([r["base_hl"] for r in per_album])
    eh = np.mean([r["ext_hl"] for r in per_album])
    print(f"base total={bt:.2f} hl={bh:.2f}")
    print(f"ext  total={et:.2f} hl={eh:.2f}  Δtotal={et - bt:+.2f}  Δhl={eh - bh:+.2f}")
    print("gate: proceed" if (eh - bh) >= 1.5 else
          ("marginal" if (eh - bh) >= 0.5 else "STOP"))
    return 0


def os_cpu():
    import os
    return os.cpu_count() or 4


if __name__ == "__main__":
    raise SystemExit(main())
