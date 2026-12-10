"""L4 listwise fold-0 gate: the listwise-score selection vs the shipped
two-stage selection, per-album highlights by the official scorer.

Alignment: the fine-tune's OOF entries follow the burst-dataset traversal
(sorted by album, then predicted story; shots in ts order) — mapped to
album rows by event_id via the rebuilt burst dataset (which carries
event_ids).

Usage:  .venv/Scripts/python.exe -I src/lane_l4_gate.py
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
from train_models import fit_artifacts  # noqa: E402

HELD_NAMES = ['athens', 'barcelona', 'bologna', 'bordeaux', 'brussels',
              'budapest', 'cologne', 'copenhagen']


def main() -> int:
    oof_entries = pickle.load(open(ROOT / "eval_out" / "lane_t_listwise_oof.pkl",
                                   "rb"))["oof"]
    ds = pickle.load(open(ROOT / "eval_out" / "burst_dataset.pkl", "rb"))

    # map the OOF entries to (album, event_id) via the dataset traversal
    ds_sorted = sorted(ds, key=lambda b: (b["album"], b["story"]))
    cursor = 0
    score_by_eid: dict[str, float] = {}
    for b in ds_sorted:
        if b["album"] not in HELD_NAMES:
            continue
        if not any(s["is_key"] for s in b["shots"]):
            continue  # the fine-tune only scored stories that hold a key
        for s in b["shots"]:
            eid = s.get("event_id")
            score_by_eid[eid] = float(oof_entries[cursor]["score"])
            cursor += 1
    print(f"mapped {len(score_by_eid)} OOF entries by event_id "
          f"(cursor={cursor}, entries={len(oof_entries)})")
    assert cursor == len(oof_entries)

    albums = {Path(p).stem: pd.read_csv(p, sep="\t")
              for p in sorted(glob.glob(str(ROOT / "train" / "*.txt")))}
    train_albums = [df for name, df in albums.items() if name not in HELD_NAMES]
    arts = fit_artifacts(train_albums)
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

    per_album = []
    for name in HELD_NAMES:
        album = albums[name]
        cols = sp.resolve_columns(album)
        pred_ship = pipe.process_album(album[INPUT_COLUMNS].copy())
        s_ship = score_album(pred_ship, album)

        lw_by_row = [score_by_eid.get(eid, 0.0) for eid in album["event_id"]]
        story_pred = pred_ship["story_id"].to_numpy(str)
        ts_ns, _v = sp._parse_timestamps(album[cols["timestamp"]])
        members: dict[str, list[int]] = {}
        for r, sid in enumerate(story_pred):
            if sid != "Noise":
                members.setdefault(sid, []).append(r)
        keys = sp._story_key_counts(story_pred, pipe.count_model)
        flags = np.full(len(album), "-", dtype=object)
        for sid, positions in members.items():
            pos = sorted(positions, key=lambda j: int(ts_ns[j]))
            bursts: list[list[int]] = []
            b_titles: list[str] = []
            for j in pos:
                t = str(sp.parse_caption(album[cols["caption"]].iloc[j]).get("<TITLE>", "")) \
                    if isinstance(album[cols["caption"]].iloc[j], str) else ""
                if bursts and b_titles[-1] == t:
                    bursts[-1].append(j)
                else:
                    bursts.append([j])
                    b_titles.append(t)
            k = min(keys.get(sid, 1), len(bursts))
            ranked = sorted(range(len(bursts)),
                            key=lambda b: -max(lw_by_row[j] for j in bursts[b]))
            for b in ranked[:k]:
                flags[bursts[b][-1]] = "Y"

        pred_lw = album[INPUT_COLUMNS].copy()
        pred_lw["story_id"] = story_pred
        pred_lw["story_type"] = pred_ship["story_type"].to_numpy(str)
        pred_lw["key_photo"] = flags
        s_lw = score_album(pred_lw, album)
        per_album.append({"album": name, "ship_hl": 100 * s_ship["highlights"],
                          "lw_hl": 100 * s_lw["highlights"]})
        print(f"{name}: shipped hl={100 * s_ship['highlights']:.2f}  "
              f"listwise hl={100 * s_lw['highlights']:.2f}", flush=True)

    ship = np.mean([r["ship_hl"] for r in per_album])
    lw = np.mean([r["lw_hl"] for r in per_album])
    delta = lw - ship
    print(f"\nfold-0 gate: shipped hl={ship:.2f}  listwise hl={lw:.2f}  "
          f"delta_hl={delta:+.2f}")
    print("gate: PROCEED" if delta >= 1.5 else
          ("marginal" if delta >= 0.5 else "STOP"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
