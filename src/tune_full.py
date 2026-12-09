"""Grid-search boundary rules on the FULL pipeline (noise marking included),
scored by the official TOTAL on all train albums (in-sample — the point is
rule selection; validate a winner by paired CV before submitting).

Usage:  .venv/Scripts/python.exe -I src/tune_full.py
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402


def score_config(albums_with_cols, pipe, override: dict) -> float:
    saved = {k: sp.DEFAULTS[k] for k in override}
    sp.DEFAULTS.update(override)
    try:
        totals = []
        for album, _cols in albums_with_cols:
            pred = pipe.process_album(album[INPUT_COLUMNS].copy())
            totals.append(100 * score_album(pred, album)["total"])
        return sum(totals) / len(totals)
    finally:
        sp.DEFAULTS.update(saved)


def main() -> int:
    albums = []
    for p in sorted(glob.glob(str(ROOT / "train" / "*.txt"))):
        df = pd.read_csv(p, sep="\t")
        albums.append((df, sp.resolve_columns(df)))
    pipe = sp.SolutionPipeline()

    base = {
        "gap_rule": ("absolute", 7200.0),
        "break_on_poi_change": True,
        "break_on_aoi_change": False,
        "break_on_poicat_change": False,
        "break_on_labels_change": False,
        "break_on_city_change": True,
        "min_story_size": 3,
        "small_story_max_gap_s": 7200.0,
    }
    print("base:", round(score_config(albums, pipe, base), 2), flush=True)

    results = []
    grid = [
        {"gap_rule": ("absolute", 3600.0)},
        {"gap_rule": ("absolute", 14400.0)},
        {"gap_rule": ("absolute", 43200.0)},
        {"break_on_poicat_change": True},
        {"break_on_labels_change": True},
        {"break_on_city_change": False},
        {"min_story_size": 2, "small_story_max_gap_s": 3600.0},
        {"min_story_size": 2, "small_story_max_gap_s": 7200.0},
        {"min_story_size": 4},
        {"gap_rule": ("absolute", 3600.0), "break_on_poicat_change": True},
        {"gap_rule": ("absolute", 14400.0), "break_on_poicat_change": True},
        {"gap_rule": ("absolute", 14400.0), "min_story_size": 4},
    ]
    for override in grid:
        s = score_config(albums, pipe, {**base, **override})
        results.append((s, override))
        print(f"{s:.2f}  {override}", flush=True)
    results.sort(key=lambda r: r[0], reverse=True)
    print("\nbest:", results[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
