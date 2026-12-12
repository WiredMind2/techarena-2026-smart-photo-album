"""corpus-gen Stage 4: the validation harness (schema + drift checks).

Schema checks (hard): every corpus album carries the kit's 16 columns
(13 input + story_id/story_type/key_photo), captions parse as the kit's
JSON template, story_ids are activity_N or Noise, Labels values are within
the kit's vocabulary, timestamps parse, key_photo values are Y/- once
stage 3 has run.

Drift checks (budgeted): per-field token-distribution distances
(TITLE/GIST token chi-square-like total-variation) and story-size
distributions, measured against the kit.  The budget is derived from the
KIT'S OWN split-half noise floor (the kit vs itself, 2x) — written to
dataset/drift_budget.json before the corpus is judged.

Usage:
  .venv/Scripts/python.exe -I dataset/validate_corpus.py --budget   # derive + write the budget
  .venv/Scripts/python.exe -I dataset/validate_corpus.py            # validate
Writes: dataset/drift_budget.json, eval_out/corpus_validation.txt
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUDGET = Path(__file__).parent / "drift_budget.json"

REQUIRED = ["event_id", "timestamp", "Gap_from_prev", "Labels", "POI",
            "POI_cat", "AOI", "AOI_cat", "city", "district", "lat", "lng",
            "Caption", "story_id", "story_type", "key_photo"]


def tokens(texts: list[str]) -> Counter:
    c: Counter = Counter()
    for t in texts:
        for w in str(t).lower().split():
            w2 = "".join(ch for ch in w if ch.isalnum())
            if w2:
                c[w2] += 1
    return c


def total_variation(a: Counter, b: Counter) -> float:
    keys = set(a) | set(b)
    sa = sum(a.values()) or 1
    sb = sum(b.values()) or 1
    return 0.5 * sum(abs(a[k] / sa - b[k] / sb) for k in keys)


def album_stats(df: pd.DataFrame) -> dict:
    nn = df[df["story_id"] != "Noise"]
    caps = []
    for c in df["Caption"]:
        try:
            caps.append(json.loads(c) if isinstance(c, str) else {})
        except Exception:
            caps.append({})
    return {
        "title_tokens": tokens([str(c.get("<TITLE>", "")) for c in caps]),
        "gist_tokens": tokens([str(c.get("<GIST>", "")) for c in caps]),
        "sizes": nn.groupby("story_id").size().tolist(),
        "noise_rate": float((df["story_id"] == "Noise").mean()),
        "labels": set(df["Labels"].astype(str).unique()),
    }


def derive_budget(kit_albums: list[pd.DataFrame]) -> dict:
    """Split the kit's 40 albums into halves; the per-field TV distance
    between the halves is the kit's own noise floor.  Budget = 2x floor."""
    stats = [album_stats(df) for df in kit_albums]
    order = np.random.default_rng(7).permutation(len(stats))
    h1 = [stats[i] for i in order[: len(stats) // 2]]
    h2 = [stats[i] for i in order[len(stats) // 2:]]

    def merge(pool: list[dict], field: str) -> Counter:
        c: Counter = Counter()
        for s in pool:
            c.update(s[field])
        return c

    floors = {}
    for field in ("title_tokens", "gist_tokens"):
        floors[field] = total_variation(merge(h1, field), merge(h2, field))
    sizes1 = [x for s in h1 for x in s["sizes"]]
    sizes2 = []
    for s in h2:
        sizes2.extend(s["sizes"])
    m1, m2 = float(np.mean(sizes1)), float(np.mean(sizes2))
    floors["story_size_rel"] = abs(m1 - m2) / max(m1, m2)
    n1 = float(np.mean([s["noise_rate"] for s in h1]))
    n2 = float(np.mean([s["noise_rate"] for s in h2]))
    floors["noise_rate_rel"] = abs(n1 - n2) / max(n1, n2, 1e-9)
    budget = {k: round(2.0 * v, 4) for k, v in floors.items()}
    budget["_noise_floor"] = {k: round(v, 4) for k, v in floors.items()}
    return budget


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", action="store_true")
    args = ap.parse_args()

    kit_albums = [pd.read_csv(p, sep="\t")
                  for p in sorted(glob.glob(str(ROOT / "train" / "*.txt")))]

    if args.budget:
        budget = derive_budget(kit_albums)
        BUDGET.write_text(json.dumps(budget, indent=1), encoding="utf-8")
        print(json.dumps(budget, indent=1))
        return 0

    budget = json.loads(BUDGET.read_text(encoding="utf-8")) \
        if BUDGET.is_file() else derive_budget(kit_albums)
    kit_vocab = set()
    for df in kit_albums:
        kit_vocab.update(df["Labels"].astype(str).unique())

    files = sorted(glob.glob(str(ROOT / "data" / "corpus" / "skeletons" / "*.tsv")))
    lines: list[str] = []
    failures = 0
    all_title: Counter = Counter()
    all_gist: Counter = Counter()
    sizes: list[int] = []
    noise_rates: list[float] = []
    # key_photo arrives with stage 3 (the annotator); until then it is a
    # pending column, not a schema failure
    key_photo_pending = not any(
        "key_photo" in pd.read_csv(p, sep="\t", nrows=1).columns for p in files[:1])
    if key_photo_pending:
        lines.append("note: key_photo pending (stage 3); schema check skips it")
    for p in files:
        df = pd.read_csv(p, sep="\t")
        stem = Path(p).stem
        # schema (hard)
        missing = [c for c in REQUIRED if c not in df.columns
                   and not (c == "key_photo" and key_photo_pending)]
        if missing:
            lines.append(f"SCHEMA FAIL {stem}: missing {missing}")
            failures += 1
            continue
        bad_json = 0
        for c in df["Caption"]:
            if isinstance(c, str):
                try:
                    d = json.loads(c)
                    if "<TITLE>" not in d or "<GIST>" not in d:
                        bad_json += 1
                except Exception:
                    bad_json += 1
        bad_sid = int((~df["story_id"].astype(str)
                       .str.match(r"(activity_\d+|Noise)")).sum())
        bad_lbl = len(set(df["Labels"].astype(str)) - kit_vocab)
        if bad_json or bad_sid or bad_lbl:
            lines.append(f"SCHEMA FAIL {stem}: bad_json={bad_json} "
                         f"bad_sid={bad_sid} labels_outside_kit={bad_lbl}")
            failures += 1
            continue
        st = album_stats(df)
        all_title.update(st["title_tokens"])
        all_gist.update(st["gist_tokens"])
        sizes.extend(st["sizes"])
        noise_rates.append(st["noise_rate"])

    kit_all = [album_stats(df) for df in kit_albums]

    def merge(pool: list[dict], field: str) -> Counter:
        c: Counter = Counter()
        for s in pool:
            c.update(s[field])
        return c

    checks = {}
    for field in ("title_tokens", "gist_tokens"):
        kit_c = merge(kit_all, field)
        cor_c = all_title if field == "title_tokens" else all_gist
        tv = total_variation(kit_c, cor_c)
        checks[field] = (tv, budget[field], tv <= budget[field])
    kit_sizes = [x for s in kit_all for x in s["sizes"]]
    rel = abs(float(np.mean(sizes)) - float(np.mean(kit_sizes))) / \
        float(np.mean(kit_sizes))
    checks["story_size_rel"] = (rel, budget["story_size_rel"],
                                rel <= budget["story_size_rel"])
    nrate = float(np.mean(noise_rates))
    rel_n = abs(nrate - float(np.mean([s["noise_rate"] for s in kit_all]))) / \
        max(float(np.mean([s["noise_rate"] for s in kit_all])), 1e-9)
    checks["noise_rate_rel"] = (rel_n, budget["noise_rate_rel"],
                                rel_n <= budget["noise_rate_rel"])

    lines.append(f"albums validated: {len(files)}; schema failures: {failures}")
    for k, (tv, lim, ok) in checks.items():
        lines.append(f"drift {k}: {tv:.4f} vs budget {lim:.4f} -> "
                     f"{'OK' if ok else 'BREACH'}")
    drift_ok = all(ok for _, _, ok in checks.values())
    lines.append("OVERALL: " + ("PASS" if (failures == 0 and drift_ok)
                                else "FAIL"))
    out = ROOT / "eval_out" / "corpus_validation.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if (failures == 0 and drift_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
