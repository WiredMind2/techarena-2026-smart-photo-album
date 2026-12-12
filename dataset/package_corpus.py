"""corpus-gen Stage 5: packaging — 320/80 splits, manifest, provenance.

Splits the corpus albums into train/eval slices (never trained/evaluated
across), writes the manifest with per-album provenance (source city, row
count, story count, noise rate, caption layer, annotator status), and the
licensing notes.

Usage:  .venv/Scripts/python.exe -I dataset/package_corpus.py
Writes: data/corpus/manifest.json, data/corpus/train.txt, data/corpus/eval.txt
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"


def main() -> int:
    files = sorted(glob.glob(str(CORPUS / "skeletons" / "*.tsv")))
    rng = np.random.default_rng(20261212)
    order = rng.permutation(len(files))
    n_eval = round(len(files) * 80 / 397)
    eval_idx = set(order[:n_eval].tolist())

    train_files, eval_files = [], []
    manifest: list[dict] = []
    for i, p in enumerate(files):
        stem = Path(p).stem
        df = pd.read_csv(p, sep="\t")
        city = str(df["city"].iloc[0])
        n_stories = int(df[df["story_id"] != "Noise"]["story_id"].nunique())
        noise = round(100 * float((df["story_id"] == "Noise").mean()), 1)
        entry = {
            "album": stem, "file": str(Path(p).name), "city": city,
            "rows": len(df), "stories": n_stories, "noise_pct": noise,
            "caption_layer": "kit-recombination-v1",
            "key_labels": "pending-stage-3",
            "slice": "eval" if i in eval_idx else "train",
        }
        manifest.append(entry)
        (eval_files if i in eval_idx else train_files).append(p)

    (CORPUS / "train.txt").write_text(
        "\n".join(str(Path(p).name) for p in sorted(train_files)) + "\n",
        encoding="utf-8")
    (CORPUS / "eval.txt").write_text(
        "\n".join(str(Path(p).name) for p in sorted(eval_files)) + "\n",
        encoding="utf-8")
    (CORPUS / "manifest.json").write_text(
        json.dumps({"albums": manifest, "provenance": {
            "skeletons": "Foursquare global check-in dataset (Yang, WWW'19) "
                         "— research use; venue categories and visit sequences",
            "captions": "kit-burst recombination v1 (competition-provided "
                        "training captions, recombined; style anchor)",
            "key_labels": "pending stage 3 (the validated LLM annotator)",
            "licensing": "research use; no personal data in the output "
                         "(user identifiers dropped at skeleton synthesis)",
        }}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"manifest: {len(manifest)} albums -> train {len(train_files)} / "
          f"eval {len(eval_files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
