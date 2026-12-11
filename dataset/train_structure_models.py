"""corpus-gen: train the STRUCTURE models on kit + corpus (no key labels).

Fits the four structure models (noise, boundary, count, type) on
kit-albums + corpus-albums and saves them under pipeline_data_corpus/ for
the stage-4 re-gate (non-degradation on the kit's held-out folds vs the
kit-only models).  The ranker/stage-2 are NOT fitted here — they need key
labels (stage 3's annotator).

Usage:
  .venv/Scripts/python.exe -I dataset/train_structure_models.py --source kit
  .venv/Scripts/python.exe -I dataset/train_structure_models.py --source kit+corpus
Writes: pipeline_data_corpus/<source>/*.pkl  + eval_out/structure_train_<source>.txt
"""

from __future__ import annotations

import argparse
import glob
import pickle
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from train_models import (  # noqa: E402
    fit_boundary_model, fit_count_model, fit_noise_model, fit_type_model,
)


def load_albums(source: str) -> list[pd.DataFrame]:
    albums: list[pd.DataFrame] = []
    for p in sorted(glob.glob(str(ROOT / "train" / "*.txt"))):
        df = pd.read_csv(p, sep="\t")
        if "key_photo" not in df.columns:
            df["key_photo"] = "-"
        albums.append(df)
    if source == "kit+corpus":
        for p in sorted(glob.glob(str(ROOT / "data" / "corpus" / "skeletons" / "*.tsv"))):
            df = pd.read_csv(p, sep="\t")
            if "key_photo" not in df.columns:
                df["key_photo"] = "-"
            if "story_type" not in df.columns:
                df["story_type"] = df.groupby("story_id")["Labels"].transform("first")
            albums.append(df)
    return albums


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["kit", "kit+corpus"], default="kit+corpus")
    args = ap.parse_args()
    tag = args.source.replace("+", "_")

    albums = load_albums(args.source)
    print(f"albums: {len(albums)} ({args.source})", flush=True)

    out_dir = ROOT / "pipeline_data_corpus" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    noise_v, noise_m = fit_noise_model(albums)
    print(f"noise model fitted ({time.time()-t0:.0f}s)", flush=True)

    count_model = fit_count_model(albums, noise_vectorizer=noise_v, noise_model=noise_m)
    print(f"count model fitted ({time.time()-t0:.0f}s)", flush=True)

    # the boundary vectorizer: fitted on the same corpus's captions (the
    # serving pattern fits the type vectorizer on the same albums)
    type_v, type_m, type_prior = fit_type_model(albums)
    print(f"type model fitted ({time.time()-t0:.0f}s)", flush=True)
    boundary_m = fit_boundary_model(albums, type_v)
    print(f"boundary model fitted ({time.time()-t0:.0f}s)", flush=True)

    for name, obj in [("noise_vectorizer", noise_v), ("noise_model", noise_m),
                      ("count_model", count_model), ("type_vectorizer", type_v),
                      ("type_model", type_m), ("type_prior", type_prior),
                      ("boundary_model", boundary_m)]:
        with open(out_dir / f"{name}.pkl", "wb") as fh:
            pickle.dump(obj, fh)
    elapsed = time.time() - t0
    (ROOT / "eval_out" / f"structure_train_{tag}.txt").write_text(
        f"source: {args.source}\nalbums: {len(albums)}\nelapsed: {elapsed:.0f}s\n",
        encoding="utf-8")
    print(f"saved -> {out_dir} ({elapsed:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
