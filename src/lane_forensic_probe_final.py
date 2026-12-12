"""Lane FORENSIC — final cross-tabs for the report.

Usage:  .venv/Scripts/python.exe -I -u src/lane_forensic_probe_final.py
Writes: eval_out/lane_forensic_crosstabs.txt
"""

from __future__ import annotations

import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "eval_out" / "lane_forensic_crosstabs.txt"

TOKEN_RE = re.compile(r"[a-z0-9]+")
LEX = ("overexposed", "laughing", "smiles", "landscape", "orientation",
       "portrait", "detailed", "clapping", "pose", "selfie", "strings",
       "together", "toast")


def main() -> int:
    with open(ROOT / "eval_out" / "lane_forensic_keys.pkl", "rb") as fh:
        recs = pickle.load(fh)
    lines: list[str] = []
    say = lines.append

    def ws(r):
        return set(TOKEN_RE.findall((r["gist"] or "").lower())) | set(
            TOKEN_RE.findall((r["title"] or "").lower()))

    keys = [r for r in recs if r["is_true_key"] == 1]
    fn_nbl = [r for r in keys if r["bucket"] in ("fn_below_cut", "fn_selection_rule")
              and r.get("beat_last_true") == 0]
    fn_bl = [r for r in keys if r["bucket"] in ("fn_below_cut", "fn_selection_rule")
             and r.get("beat_last_true") == 1]
    tp = [r for r in keys if r["bucket"] == "tp"]
    rows_story = {"tp", "fp", "fn_below_cut", "fn_selection_rule", "nonkey"}
    fps = [r for r in recs if r["bucket"] == "fp"]

    say(f"records {len(recs)}, keys {len(keys)}, fn_nbl {len(fn_nbl)}, "
        f"fn_bl {len(fn_bl)}, tp {len(tp)}, fp {len(fps)}")
    say("")
    say("structural demotion of missed keys (predicted-scope flags):")
    for name, pop in (("fn_nbl", fn_nbl), ("fn_bl", fn_bl), ("tp", tp)):
        say(f"  {name}: occ_last_pred=1 for {sum(1 for r in pop if r['occ_last_pred'] == 1)}/{len(pop)}"
            f"   beat_last_pred=1 for {sum(1 for r in pop if r['beat_last_pred'] == 1)}/{len(pop)}")
    say("")
    say("score distributions:")
    for name, pop in (("fn_nbl", fn_nbl), ("fn_bl", fn_bl), ("tp", tp), ("fp", fps)):
        s1 = np.array([r["s1"] for r in pop])
        s2 = np.array([r["s2"] for r in pop])
        say(f"  {name}: n={len(pop)}  s1 mean {s1.mean():.3f} p50 {np.quantile(s1, .5):.3f}  "
            f"s2 mean {s2.mean():.3f} p50 {np.quantile(s2, .5):.3f} p90 {np.quantile(s2, .9):.3f}")
    say("")
    say("LEX_SHARP coverage (rows with >=1 lexicon token):")
    for name, pop in (("fn_nbl", fn_nbl), ("fn_bl", fn_bl), ("tp", tp), ("fp", fps)):
        on = [r for r in pop if any(w in ws(r) for w in LEX)]
        say(f"  {name}: {len(on)}/{len(pop)} ({100 * len(on) / max(len(pop), 1):.1f}%)")
    # which tokens fire on fn keys
    cnt = Counter()
    for r in fn_nbl + fn_bl:
        for w in LEX:
            if w in ws(r):
                cnt[w] += 1
    say(f"  tokens on missed keys (fn_nbl+fn_bl): {dict(cnt.most_common())}")
    say("")
    say("stories holding missed non-beat-last keys:")
    say(f"  distinct (album, story) with fn_nbl: "
        f"{len({(r['album'], r['story_pred']) for r in fn_nbl})}")
    say(f"  fn_nbl keys per such story: "
        f"{np.mean(list(Counter((r['album'], r['story_pred']) for r in fn_nbl).values())):.2f}")
    say("")
    say("fn_nbl beat structure (true scope): beat_size dist "
        + str(sorted(Counter(r.get('beat_size_true', -1) for r in fn_nbl).items()))[:200])
    say("fn_nbl beat_pos_true dist: "
        + str(sorted(Counter(r.get('beat_pos_true', -1) for r in fn_nbl).items())[:8]))
    say("tp beat_size dist: "
        + str(sorted(Counter(r.get('beat_size_true', -1) for r in tp).items()))[:200])
    say("")
    say("k_pred vs story need (stories with fn_nbl):")
    per_story = {}
    for r in fn_nbl:
        per_story.setdefault((r["album"], r["story_pred"]), []).append(r)
    gaps = [sum(1 for r in v) for v in per_story.values()]
    say(f"  stories {len(per_story)}, mean fn_nbl per story {np.mean(gaps):.2f}, "
        f"max {max(gaps)}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
