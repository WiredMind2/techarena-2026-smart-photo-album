"""Isolate the int8-vs-fp32 delta: model difference vs quantization noise.

The int8-impact run (eval_out/tf_int8_impact.txt) measured int8-FINAL-model
overrides against fp32-CROSS-FITTED (fold model) numbers — a delta mixing
(a) int8 quantization and (b) final-vs-fold model differences.  This run
replaces the override with the FINAL model's FP32 torch scores on the same
fold-fitted texts: fp32-final vs fp32-xfit isolates (b); the int8 run's
deltas minus these approximates (a).

Runs under .venv-tf (torch + HF + sklearn, which loads the 1.9.1 pickles
with a version warning — the fits are per-fold throwaways).

Usage:  .venv-tf/Scripts/python.exe -I -u src/tf_isolate_final_vs_int8.py
Writes: eval_out/tf_isolate_final_vs_int8.txt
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
    import torch
    from transformers import AutoModelForSequenceClassification, BertTokenizerFast

    torch.set_num_threads(2)
    tok = BertTokenizerFast.from_pretrained(
        str(ROOT / "eval_out" / "lane_t2_tokenizer_final"))
    model = AutoModelForSequenceClassification.from_pretrained(
        "google/bert_uncased_L-2_H-128_A-2", num_labels=1)
    sd = torch.load(str(ROOT / "eval_out" / "lane_t2_model_final.pt"),
                    map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()

    with open(ROOT / "eval_out" / "lane_t2_scores.pkl", "rb") as fh:
        table = pickle.load(fh)
    with open(ROOT / "eval_out" / "lane_t2_per_album.pkl", "rb") as fh:
        reference = {r["album"]: r for r in pickle.load(fh)["rows"]}

    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(Path(p).stem, pd.read_csv(p, sep="\t")) for p in paths]
    names = [s for s, _ in albums]
    folds = [names[i:i + 8] for i in range(0, 40, 8)]
    df_by = dict(albums)

    lines: list[str] = []
    deltas: list[float] = []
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
            ns_map = {int(pd.Timestamp(k).value) if isinstance(k, str) else int(k):
                      float(v) for k, v in ns_map_raw.items()}
            tf = np.zeros(len(ordered), dtype=float)
            for j, ts in enumerate(_ts_ns_list(ordered[cols["timestamp"]])):
                tf[j] = ns_map.get(ts, 0.0)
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
            pred0 = pipe.process_album(work)
            story_ids = pred0["story_id"].to_numpy(str)[order]
            texts = pipe.build_ranker_inputs(ordered, cols, story_ids)
            enc = tok(texts, padding="max_length", truncation=True,
                      max_length=96, return_tensors="pt")
            with torch.no_grad():
                tt = torch.zeros_like(enc["input_ids"])
                logits = model(input_ids=enc["input_ids"],
                               attention_mask=enc["attention_mask"],
                               token_type_ids=tt).logits.ravel()
            sig = torch.sigmoid(logits).numpy().astype(float)
            sig = sig[: len(ordered)]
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
            lines.append(f"{s}: fp32-final {got:.3f} vs fp32-xfit {want:.3f} "
                         f"(d={d:+.3f})")
        print(f"fold {f}: done", flush=True)

    arr = np.array(deltas)
    lines.append("")
    lines.append(f"fp32-FINAL vs fp32-xfit (the model-difference term): "
                 f"mean {arr.mean():+.3f}, std {arr.std(ddof=1):.3f}, "
                 f"max |d| {np.abs(arr).max():.3f}")
    lines.append("compare tf_int8_impact.txt (int8-final vs fp32-xfit): "
                 "the difference between the two deltas approximates the "
                 "pure quantization term.")
    out = ROOT / "eval_out" / "tf_isolate_final_vs_int8.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-4:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
