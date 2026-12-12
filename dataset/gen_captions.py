"""corpus-gen Stage 2 (v1): caption assignment by kit-burst recombination.

The kit's captions are largely venue-agnostic scene descriptions (verified:
TITLE/GIST/SCENE describe generic scenes; venue names appear rarely), so
recombining REAL kit caption bursts into new stories is semantically coherent
and style-perfect by construction — zero drift for the v1 layer (the
YFCC/LLM diversity layer is stage 2b, after the annotator).

Burst pool: the kit's caption rows grouped by title-runs within each story
(preserving the sibling-delta structure: a burst's rows share TITLE, GIST
varies by one clause).  Each corpus story samples bursts from the pool
filtered by its Labels category until its rows are covered; Noise rows
sample from the kit's real noise-caption pool.

Usage:  .venv/Scripts/python.exe -I dataset/gen_captions.py
Writes: data/corpus/skeletons/*.tsv  (the Caption column filled in-place)
"""

from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def parse_caption(c: str) -> dict:
    return json.loads(c)


def build_burst_pool() -> tuple[list[dict], list[dict]]:
    """(burst pool by category, noise-caption pool) from the kit."""
    bursts: list[dict] = []
    noise: list[dict] = []
    for p in sorted(glob.glob(str(ROOT / "train" / "*.txt"))):
        df = pd.read_csv(p, sep="\t")
        for sid, g in df.groupby("story_id", sort=False):
            if sid == "Noise":
                for c in g["Caption"]:
                    if isinstance(c, str):
                        noise.append(c)
                continue
            cat = str(g["Labels"].iloc[0])
            caps = [json.loads(c) for c in g["Caption"] if isinstance(c, str)]
            # title runs within the story
            runs: list[list[dict]] = []
            for cap in caps:
                t = cap.get("<TITLE>", "")
                if runs and runs[-1][0].get("<TITLE>", "") == t:
                    runs[-1].append(cap)
                else:
                    runs.append([cap])
            for run in runs:
                bursts.append({"category": cat, "rows": run})
    return bursts, noise


def main() -> int:
    import random

    rng = random.Random(20261212)
    bursts, noise_pool = build_burst_pool()
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for b in bursts:
        by_cat[b["category"]].append(b)
    print(f"burst pool: {len(bursts)} bursts across {len(by_cat)} categories; "
          f"noise captions: {len(noise_pool)}")

    files = sorted(glob.glob(str(ROOT / "data" / "corpus" / "skeletons" / "*.tsv")))
    n_captions = 0
    n_no_pool = 0
    for p in files:
        df = pd.read_csv(p, sep="\t")
        caps: list[str] = [""] * len(df)
        for sid, g in df.groupby("story_id", sort=False):
            idxs = g.index.tolist()
            if sid == "Noise":
                for j in idxs:
                    caps[j] = rng.choice(noise_pool)
                    n_captions += 1
                continue
            cat = str(g["Labels"].iloc[0])
            pool = by_cat.get(cat) or bursts  # fallback: any category
            if not by_cat.get(cat):
                n_no_pool += 1
            remaining = len(idxs)
            pos = 0
            while remaining > 0:
                burst = rng.choice(pool)
                rows = burst["rows"]
                take = min(len(rows), remaining)
                for k in range(take):
                    caps[idxs[pos + k]] = json.dumps(
                        rows[k], ensure_ascii=False)
                pos += take
                remaining -= take
                n_captions += take
        df["Caption"] = caps
        if "story_type" not in df.columns:
            df["story_type"] = df.groupby("story_id")["Labels"].transform("first")
        df.to_csv(p, sep="\t", index=False)
    print(f"captions assigned: {n_captions} rows across {len(files)} albums; "
          f"stories without a category pool: {n_no_pool}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
