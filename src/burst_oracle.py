"""D2 — burst taxonomy + oracle decomposition (Opus re-plan, item 0).

Burst = a run of consecutive photos (within a predicted story, time order)
sharing the same TITLE.  Questions:
1. Do true keys ever co-occur within one burst (keys per burst <= 1)?
2. O_burst  : bursts chosen by TRUTH (1 per true key-burst), shot chosen by
   our ranker  -> isolates burst-choice error.
3. O_shot   : bursts chosen by our pipeline (count model), shot = TRUE key
   of the matched true story -> isolates shot-choice error.
4. current  : our full pipeline.
All scored with the official highlights term on held-out folds.

Usage:  .venv/Scripts/python.exe -I src/burst_oracle.py
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts  # noqa: E402

NOISE = "Noise"


def bursts_of(indices: list[int], titles_by_row: dict[int, str]) -> list[list[int]]:
    """Runs of consecutive time-ordered photos sharing a title."""
    ordered = sorted(indices, key=lambda j: j)  # caller passes time-ordered rows
    runs: list[list[int]] = []
    for j in ordered:
        if runs and titles_by_row[runs[-1][-1]] == titles_by_row[j]:
            runs[-1].append(j)
        else:
            runs.append([j])
    return runs


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    results = {k: [] for k in ("current", "O_burst", "O_shot", "truth")}
    keys_per_burst = {"1": 0, "2+": 0}
    burst_count = 0
    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        test_idx = list(test_idx)
        arts = fit_artifacts([albums[i][1] for i in range(n) if i not in set(test_idx)])
        pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0, "stage2_model": None,
        })

        for i in test_idx:
            p, album = albums[i]
            pred = pipe.process_album(album[INPUT_COLUMNS].copy())

            cols = sp.resolve_columns(album)
            ts_ns, _valid = sp._parse_timestamps(album[cols["timestamp"]])
            time_order = np.argsort(ts_ns, kind="stable")
            titles_by_row = {}
            for j in range(len(album)):
                c = sp.parse_caption(album[cols["caption"]].iloc[j]) if isinstance(
                    album[cols["caption"]].iloc[j], str) else {}
                titles_by_row[j] = str(c.get("<TITLE>", ""))

            true_keys = album["key_photo"].to_numpy(str)
            pred_ids = pred["story_id"].to_numpy(str)
            pred_keys = pred["key_photo"].to_numpy(str)

            # bursts within each predicted story, in time order
            pred_bursts: list[list[int]] = []
            story_rows: dict[str, list[int]] = {}
            for j in range(len(album)):
                if pred_ids[j] != NOISE:
                    story_rows.setdefault(pred_ids[j], []).append(j)
            for rows in story_rows.values():
                pred_bursts.extend(bursts_of(sorted(rows, key=lambda j: int(ts_ns[j])), titles_by_row))

            # taxonomy: keys per burst (within predicted stories)
            for burst in pred_bursts:
                burst_count += 1
                nk = sum(1 for j in burst if true_keys[j] == "Y")
                if nk >= 2:
                    keys_per_burst["2+"] += 1
                elif nk == 1:
                    keys_per_burst["1"] += 1

            # score an album-level key-flag vector with the official hl term
            def hl(flags: np.ndarray) -> float:
                t = true_keys == "Y"
                q = flags == "Y"
                denom = int(t.sum() + q.sum())
                return 1.0 if denom == 0 else 2 * int((t & q).sum()) / denom

            # current
            results["current"].append(hl(pred_keys))

            # per-burst ranker score = max stage-1 score in the burst
            cols = sp.resolve_columns(album)
            sub_labels = album[cols["labels"]].tolist() if "labels" in cols else None
            texts = sp.key_photo_texts(album[cols["caption"]].tolist(), sub_labels)
            s1 = pipe.key_ranker.predict_proba(pipe.key_vectorizer.transform(texts))[:, 1]

            burst_score = {id(b): max(s1[j] for j in b) for b in pred_bursts}
            key_bursts = [b for b in pred_bursts if any(true_keys[j] == "Y" for j in b)]

            # O_burst: pick the TRUE key-bursts (one pick each), shot by ranker
            flags = np.full(len(album), "-", dtype=object)
            n_stories = len(story_rows)
            picks = key_bursts if len(key_bursts) >= n_stories else sorted(
                key_bursts, key=lambda b: -burst_score[id(b)])[:max(n_stories, 1)]
            for b in picks:
                best = max(b, key=lambda j: s1[j])
                flags[best] = "Y"
            results["O_burst"].append(hl(flags))

            # O_shot: our burst count (per story, count model) but the shot
            # within each chosen burst = TRUE key when the burst has one
            flags = np.full(len(album), "-", dtype=object)
            chosen: list[list[int]] = []
            for sid, rows in story_rows.items():
                sbursts = [b for b in pred_bursts if b[0] in set(rows)]
                sbursts = sorted(sbursts, key=lambda b: -burst_score[id(b)])
                size = len(rows)
                kk = int(np.clip(np.rint(pipe.count_model.predict([[np.log1p(size)]])[0]
                                         * sp.DEFAULTS["key_count_mult"]), 1, sp.DEFAULTS["key_max"]))
                chosen.extend(sbursts[:kk])
            for b in chosen:
                key_members = [j for j in b if true_keys[j] == "Y"]
                best = key_members[-1] if key_members else max(b, key=lambda j: s1[j])
                flags[best] = "Y"
            results["O_shot"].append(hl(flags))

            # truth
            flags = np.full(len(album), "-", dtype=object)
            for j in np.flatnonzero(true_keys == "Y"):
                flags[j] = "Y"
            results["truth"].append(hl(flags))
        print(f"fold {f}: done", flush=True)

    print("\n=== D2 burst oracle (mean highlights over 40 albums) ===")
    for k, vals in results.items():
        print(f"{k:8s}: {100 * np.mean(vals):.2f}")
    print(f"\nbursts: {burst_count} | bursts with >=2 true keys: {keys_per_burst['2+']} "
          f"| with exactly 1: {keys_per_burst['1']}")
    print("burst-share of true keys:",
          f"{100 * (keys_per_burst['1'] + 2 * keys_per_burst['2+']) / max(1, sum(1 for _ in range(1))) if False else 'see buckets above'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
