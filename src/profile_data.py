"""One-shot reconnaissance over the kit's train albums (US-004, day-1 recon).

Answers the four questions that decide the modeling choices:
  1. exact column names + timestamp string precision patterns
  2. story-size / noise / key-count distributions, category vocabulary
  3. are true stories contiguous in time (decides 1-D segmentation vs graphs)
  4. gap distributions inside vs between stories

Writes docs/notes/data-profile.md.  Usage:
    .venv/Scripts/python.exe src/profile_data.py [train_dir]
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from solution_pipeline import resolve_columns  # noqa: E402
from train_models import resolve_labels  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _precision_pattern(s: str) -> str:
    """Classify the fractional-precision shape of one timestamp string."""
    dot = s.find(".")
    if dot == -1:
        return "no_fraction"
    frac = len(s) - dot - 1
    # strip tz suffix before counting
    plus = s.find("+")
    if plus != -1:
        frac = plus - dot - 1
    return f"frac{frac}"


def profile_album(df: pd.DataFrame) -> dict:
    cols = resolve_columns(df)
    labels = resolve_labels(df)
    out: dict = {"n": len(df)}

    # Robust parse (same as the pipeline) + pure int64-ns arithmetic: never
    # touch pd.to_datetime here — pandas 3.x resolution inference NaTs
    # finer-precision rows and silently corrupts every stat downstream.
    from solution_pipeline import _parse_timestamps

    ns, valid = _parse_timestamps(df[cols["timestamp"]])
    df = df.assign(_ts_ns=ns, _ts_ok=valid).sort_values("_ts_ns").reset_index(drop=True)
    ok = df["_ts_ok"].to_numpy()

    sid = df[labels["story_id"]]
    out["stories"] = int(sid[sid != "Noise"].nunique())
    out["noise_frac"] = float((sid == "Noise").mean())
    sizes = sid[sid != "Noise"].value_counts()
    out["story_size_p50"] = float(sizes.median()) if len(sizes) else 0.0
    out["story_size_max"] = int(sizes.max()) if len(sizes) else 0

    keys = df.groupby(labels["story_id"])[labels["key_photo"]].apply(lambda g: (g == "Y").sum())
    keys = keys[keys.index != "Noise"]
    out["keys_per_story_min"] = int(keys.min()) if len(keys) else 0
    out["keys_per_story_max"] = int(keys.max()) if len(keys) else 0

    # Contiguity: share of stories whose time span contains other stories' photos.
    non_noise = df[(sid != "Noise").to_numpy() & ok]
    spans = non_noise.groupby(labels["story_id"])["_ts_ns"].agg(["min", "max"])
    interleaved = 0
    checked = 0
    for st, row in spans.iterrows():
        inside = non_noise[
            (non_noise["_ts_ns"] > row["min"])
            & (non_noise["_ts_ns"] < row["max"])
            & (non_noise[labels["story_id"]] != st)
        ]
        checked += 1
        if len(inside):
            interleaved += 1
    out["interleaved_frac"] = interleaved / max(checked, 1)

    # Within-story gaps (ns -> s).
    sid_arr = df[labels["story_id"]].to_numpy()
    ts_arr = df["_ts_ns"].to_numpy()
    within = []
    for st, grp in non_noise.groupby(labels["story_id"], sort=False):
        t = np.sort(grp["_ts_ns"].to_numpy())
        within.extend((np.diff(t) / 1e9).tolist())
    out["gap_within_p95"] = float(np.quantile(within, 0.95)) if within else float("nan")

    # Between-story gaps: sorted non-noise rows, gap at every story switch.
    boundaries = []
    prev_story = None
    prev_ts = None
    for i in np.where((sid_arr != "Noise") & ok)[0]:
        s = sid_arr[i]
        if prev_story is not None and s != prev_story:
            boundaries.append((ts_arr[i] - prev_ts) / 1e9)
        prev_story = s
        prev_ts = ts_arr[i]
    out["gap_between_p50"] = float(np.quantile(boundaries, 0.5)) if boundaries else float("nan")
    out["gap_between_p5"] = float(np.quantile(boundaries, 0.05)) if boundaries else float("nan")
    out["n_between_gaps"] = len(boundaries)

    out["caption_len_p50"] = float(df[cols["caption"]].astype(str).str.len().median())
    out["timestamp_patterns"] = dict(
        Counter(df[cols["timestamp"]].astype(str).map(_precision_pattern)).most_common(5)
    )
    out["categories"] = dict(Counter(df[labels["story_type"]]).most_common())
    return out, df


def main() -> int:
    train_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "train"
    paths = sorted(train_dir.glob("*.txt"))
    if not paths:
        print(f"no train albums under {train_dir} — KIT: download the starter kit first")
        return 1

    lines = [f"# Data profile — {len(paths)} albums from {train_dir}", ""]
    totals = Counter()
    for p in paths:
        df = pd.read_csv(p, sep="\t")
        info, _ = profile_album(df)
        lines.append(f"## {p.name}")
        for k, v in info.items():
            lines.append(f"- {k}: {v}")
        totals.update(info.get("categories", {}))
        lines.append("")

    lines.append("## Global category vocabulary")
    for cat, n in totals.most_common():
        lines.append(f"- {cat}: {n}")
    lines.append(f"\nDistinct categories (incl. '-'): {len(totals)}")

    out_path = ROOT / "docs" / "notes" / "data-profile.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"profile written to {out_path}")
    print("\n".join(lines[:30]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
