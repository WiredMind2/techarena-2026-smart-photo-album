"""Score the LLM annotator's key picks through the OFFICIAL highlights term.

Protocol (the Opus endgame checkpoint):
1. For each kit story, the LLM picks k keys where k = the TRUE key count of
   that story (the count is knowable from the ground truth; only the
   SELECTION is the test).
2. The picks go through kit_dl/local_score.py's highlights term — the same
   Dice on the kit's ground truth — directly comparable to our 47.75 and
   the 74.5 that rank-10 implies.
3. Split: beat-last keys vs non-beat-last (if the LLM ≈ us on the
   non-beat-last keys, the missing signal is semantic; if the LLM ≈ 47
   everywhere, the top teams are not doing semantics — a generator artifact
   supports the hunt).
4. Bootstrap CI over stories (n = 1,426).

Usage:  .venv/Scripts/python.exe -I dataset/measure_annotator.py
Writes: eval_out/annotator_agreement.txt
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from official_scorer import INPUT_COLUMNS  # noqa: E402


def highlights_dice(pred_keys: np.ndarray, true_keys: np.ndarray) -> float:
    n_keys = int(true_keys.sum() + pred_keys.sum())
    if n_keys == 0:
        return 1.0
    return 2.0 * int((pred_keys & true_keys).sum()) / n_keys


def main() -> int:
    labels_dir = ROOT / "data" / "corpus" / "annotator_labels_kit"
    files = sorted(glob.glob(str(labels_dir / "kit_chunk_*.json")))
    if not files:
        print("FAIL: no labels pulled from tetrazero yet "
              "(copy ~/corpus_annotator/labels/kit_chunk_*.json to "
              "data/corpus/annotator_labels_kit/)")
        return 2

    # story -> predicted key indices
    predicted: dict[tuple[str, str], list[int]] = {}
    for f in files:
        data = json.loads(Path(f).read_text(encoding="utf-8"))
        for key, idxs in data.items():
            if "/" not in key:
                continue
            album, sid = key.split("/", 1)
            predicted[(album, sid)] = [int(i) for i in idxs]

    per_story: list[dict] = []
    for p in sorted(glob.glob(str(ROOT / "train" / "*.txt"))):
        stem = Path(p).stem
        df = pd.read_csv(p, sep="\t")
        for sid, g in df.groupby("story_id", sort=False):
            if sid == "Noise" or not g["key_photo"].astype(str).str.contains("Y").any():
                continue
            key = (stem, sid)
            if key not in predicted:
                continue
            n = len(g)
            true_k = np.zeros(n, dtype=bool)
            true_k[g["key_photo"].astype(str).to_numpy() == "Y"] = True
            pred_k = np.zeros(n, dtype=bool)
            idxs = predicted[key]
            if all(0 <= i < n for i in idxs):
                pred_k[np.array(idxs, dtype=int)] = True
            # beat-last: the last row of each title-run
            caps = [json.loads(c) if isinstance(c, str) else {} for c in g["Caption"]]
            titles = [str(c.get("<TITLE>", "")) for c in caps]
            last_of_run = np.zeros(n, dtype=bool)
            for i in range(n):
                if i == n - 1 or titles[i + 1] != titles[i]:
                    last_of_run[i] = True
            per_story.append({
                "album": stem, "story_id": sid, "n": n,
                "true": int(true_k.sum()), "pred": int(pred_k.sum()),
                "tp": int((pred_k & true_k).sum()),
                "dice": highlights_dice(pred_k, true_k),
                "beat_last_dice": highlights_dice(last_of_run, true_k),
                "all_beat_last": bool((true_k & ~last_of_run).sum() == 0),
            })

    df = pd.DataFrame(per_story)
    total_true = int(df["true"].sum())
    total_pred = int(df["pred"].sum())
    total_tp = int(df["tp"].sum())
    pooled = 2 * total_tp / max(1, total_true + total_pred)
    lines = [
        f"stories scored: {len(df)} (of 1,466 with keys in the payload)",
        f"pooled highlights Dice (the official term, our scale): "
        f"{100 * pooled:.2f}  [our shipped pipeline: 47.75; rank-10 implies >= 74.5]",
        f"true keys: {total_true} | predicted: {total_pred} | tp: {total_tp}",
    ]
    # split: stories whose keys are ALL beat-last vs mixed
    bl = df[df["all_beat_last"]]
    rest = df[~df["all_beat_last"]]
    for name, sub in [("all-keys-beat-last stories", bl), ("mixed stories", rest)]:
        if len(sub):
            t = int(sub["true"].sum())
            p = int(sub["pred"].sum())
            tp = int(sub["tp"].sum())
            lines.append(f"{name}: n={len(sub)} dice={2 * tp / max(1, t + p):.3f}")
    # bootstrap CI over stories
    rng = np.random.default_rng(7)
    boots = []
    arr_t = df["true"].to_numpy()
    arr_p = df["pred"].to_numpy()
    arr_tp = df["tp"].to_numpy()
    for _ in range(2000):
        idx = rng.integers(0, len(df), len(df))
        tt, pp, tp2 = arr_t[idx].sum(), arr_p[idx].sum(), arr_tp[idx].sum()
        boots.append(2 * tp2 / max(1, tt + pp))
    lines.append(f"bootstrap 95% CI: [{100 * np.percentile(boots, 2.5):.2f}, "
                 f"{100 * np.percentile(boots, 97.5):.2f}]")
    lines.append("note: the LLM picks k = the TRUE count per story — the test "
                 "isolates SELECTION from counting.")
    out = ROOT / "eval_out" / "annotator_agreement.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
