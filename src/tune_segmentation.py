"""Grid-search segmentation rules against the OFFICIAL segmentation metric.

Loads all train albums, runs the pipeline's segmentation stage directly
(no key-photo work), and scores every config with the official scorer's
Hungarian-IoU segmentation.  Writes the best config to stdout so it can be
pasted into ``solution_pipeline.DEFAULTS``.

Usage:  .venv/Scripts/python.exe -I src/tune_segmentation.py
"""

from __future__ import annotations

import glob
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import segmentation  # noqa: E402


def load_albums() -> list[pd.DataFrame]:
    albums = []
    for p in sorted(glob.glob(str(ROOT / "train" / "*.txt"))):
        df = pd.read_csv(p, sep="\t")
        cols = sp.resolve_columns(df)
        keep = ["story_id"] + [c for role, c in cols.items()]
        albums.append((df[keep].drop_duplicates(), cols))
    return albums


def segment_album(df: pd.DataFrame, cols: dict[str, str]) -> np.ndarray:
    ts_ns, valid = sp._parse_timestamps(df[cols["timestamp"]])
    order = np.lexsort((np.arange(len(df)), ts_ns))
    ordered = df.iloc[order].reset_index(drop=True)
    roots = sp._segment(ordered, cols, ts_ns=ts_ns[order], valid_ts=valid[order])
    return sp._assign_story_ids(roots, ts_ns[order], valid[order], sp.DEFAULTS["min_story_size"])


def score_config(albums, override: dict) -> float:
    saved = {k: sp.DEFAULTS[k] for k in override}
    sp.DEFAULTS.update(override)
    try:
        scores = []
        for df, cols in albums:
            pred = segment_album(df, cols)
            true = df["story_id"].to_numpy(str)
            scores.append(segmentation(true, pred))
        return float(np.mean(scores))
    finally:
        sp.DEFAULTS.update(saved)


def main() -> int:
    albums = load_albums()
    print(f"{len(albums)} albums")
    base = {
        "gap_rule": ("absolute", 7200.0),
        "break_on_poi_change": True,
        "break_on_aoi_change": False,
        "break_on_poicat_change": False,
        "break_on_labels_change": False,
        "break_on_city_change": True,
        "min_story_size": 2,
        "small_story_max_gap_s": 7200.0,
    }
    print("base:", round(score_config(albums, base), 4))

    results = []
    gap_grid = [1800.0, 3600.0, 7200.0, 14400.0, 43200.0]
    flag_grid = [
        ("break_on_aoi_change", [False, True]),
        ("break_on_poicat_change", [False, True]),
        ("break_on_labels_change", [False, True]),
        ("break_on_city_change", [True, False]),
    ]
    flag_names = [f[0] for f in flag_grid]
    for gap, vals in itertools.product(gap_grid, itertools.product(*[f[1] for f in flag_grid])):
        cfg = dict(base)
        cfg["gap_rule"] = ("absolute", gap)
        flags = dict(zip(flag_names, vals))
        for name, val in flags.items():
            cfg[name] = val
        s = score_config(albums, cfg)
        results.append((s, gap, flags))
    results.sort(key=lambda r: r[0], reverse=True)
    for s, gap, flags in results[:8]:
        print(f"{s:.4f}  gap={gap:.0f}s  {flags}")

    # Second pass: noise-suppression knobs on the best gap.
    best_gap = results[0][1]
    for mss, ssg in itertools.product([2, 3], [3600.0, 7200.0, 10**12]):
        cfg = dict(base)
        cfg["gap_rule"] = ("absolute", best_gap)
        cfg["min_story_size"] = mss
        cfg["small_story_max_gap_s"] = ssg
        s = score_config(albums, cfg)
        print(f"{s:.4f}  gap={best_gap:.0f}s min_size={mss} small_story_gap={ssg:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
