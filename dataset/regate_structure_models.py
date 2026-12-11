"""corpus-gen Stage 4 re-gate: do the corpus-trained structure models
degrade the kit performance?

Both model sets (kit-only, kit+corpus) were fitted on ALL 40 kit albums, so
the comparison is in-sample on the kit — which is exactly the point: the
corpus training must not hurt the kit distribution.  End-to-end paired
measurement: for each of the 40 kit albums, run the wired process_album
with (a) the kit-only structure artifacts and (b) the kit+corpus artifacts
(noise/boundary/count/type swapped together — the realistic deployment
unit), score both with the official scorer, and take paired deltas.

Acceptance (pre-written): paired mean dTotal >= -0.3 (the corpus models may
not help locally — the transfer rule says they can't be trusted to — but
they must not measurably hurt).

Usage:  .venv/Scripts/python.exe -I -u dataset/regate_structure_models.py
Writes: eval_out/regate_structure_models.txt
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
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402


def make_pipe(source_dir: Path) -> sp.SolutionPipeline:
    pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
    pipe.__dict__.update({
        "type_vectorizer": None, "type_model": None,
        "type_char_vectorizer": None, "prior_type": None,
        "count_model": None, "key_vectorizer": None, "key_ranker": None,
        "noise_vectorizer": None, "noise_model": None,
        "boundary_model": False, "boundary_vectorizer": None,
        "type_photo_vectorizer": None, "type_photo_model": None,
        "stage2_model": False, "burst_model": False,
        "type_fallbacks_used": 0,
        # neutral placeholder for the seam the structure models don't cover
        "_tf_state_cached": False,
    })
    for f in source_dir.glob("*.pkl"):
        name = f.stem
        if name == "type_prior":
            name = "prior_type"  # the serving attribute name
        with open(f, "rb") as fh:
            pipe.__dict__[name] = pickle.load(fh)
    if pipe.__dict__.get("type_vectorizer") is not None:
        pipe.__dict__["boundary_vectorizer"] = pipe.__dict__["type_vectorizer"]
    return pipe


def main() -> int:
    kit_dir = ROOT / "pipeline_data_corpus" / "kit"
    corpus_dir = ROOT / "pipeline_data_corpus" / "kit_corpus"
    if not kit_dir.is_dir() or not corpus_dir.is_dir():
        print("FAIL: train both sources first (train_structure_models.py)")
        return 2
    pipe_kit = make_pipe(kit_dir)
    pipe_corpus = make_pipe(corpus_dir)
    for attr in ("key_vectorizer", "key_ranker"):
        setattr(pipe_kit, attr, getattr(pipe_kit, attr, None))
        setattr(pipe_corpus, attr, getattr(pipe_corpus, attr, None))

    albums = [(Path(p).stem, pd.read_csv(p, sep="\t"))
              for p in sorted(glob.glob(str(ROOT / "train" / "*.txt")))]
    lines: list[str] = []
    deltas: list[float] = []
    for stem, album in albums:
        work = album[INPUT_COLUMNS].copy()
        pred_k = pipe_kit.process_album(work)
        s_k = score_album(pred_k, album)
        pred_c = pipe_corpus.process_album(work)
        s_c = score_album(pred_c, album)
        d = 100 * (s_c["total"] - s_k["total"])
        deltas.append(d)
        lines.append(f"{stem}: kit {100 * s_k['total']:.2f} vs "
                     f"corpus {100 * s_c['total']:.2f} (d={d:+.2f})")
    arr = np.array(deltas)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
    verdict = "PASS (non-degrading)" if mean >= -0.3 else "FAIL (degrading)"
    lines.insert(0, f"paired dTotal: mean {mean:+.3f} SE {se:.3f} -> {verdict}")
    lines.insert(1, f"albums: {len(arr)}; worst {arr.min():+.2f}; best {arr.max():+.2f}")
    out = ROOT / "eval_out" / "regate_structure_models.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4]))
    return 0 if mean >= -0.3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
