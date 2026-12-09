"""Adapter around the kit's official scorer (kit_dl/local_score.py).

Loads the official module by path — the metric implementations are THE
scorer's own code, so no placeholder drift.  Exposes:
    score_album(pred_df, album_df) -> dict  (official signature)
    segmentation(true_ids, pred_ids) -> float (Hungarian IoU matching)
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SCORER_PATH = ROOT / "kit_dl" / "local_score.py"


def _load():
    if not _SCORER_PATH.is_file():
        raise FileNotFoundError(f"official scorer missing: {_SCORER_PATH}")
    spec = importlib.util.spec_from_file_location("official_local_score", _SCORER_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("official_local_score", mod)
    spec.loader.exec_module(mod)
    return mod


_mod = _load()
score_album = _mod.score_album
segmentation = _mod.segmentation
INPUT_COLUMNS = list(_mod.INPUT_COLUMNS)


def score_album_set(pairs: list[tuple], id_col: str = "event_id") -> dict:
    """Mean of per-album official totals + per-album breakdown."""
    import numpy as np

    rows = []
    for album, pred in pairs:
        s = _mod.score_album(pred, album)
        rows.append({"album_total": 100 * s["total"], **{k: s[k] for k in ("story_type", "segmentation", "highlights")}})
    return {
        "n_albums": len(rows),
        "mean_total": float(np.mean([r["album_total"] for r in rows])),
        "std_total": float(np.std([r["album_total"] for r in rows])),
        "mean_story_type": float(np.mean([r["story_type"] for r in rows])),
        "mean_segmentation": float(np.mean([r["segmentation"] for r in rows])),
        "mean_highlights": float(np.mean([r["highlights"] for r in rows])),
        "per_album": rows,
    }
