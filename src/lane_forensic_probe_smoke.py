"""Lane FORENSIC — probe: derive tables on the SMOKE pkl (fold-0 records).

Template-shaping only; final lexicons are frozen from the FULL run's
derivation split by src/lane_forensic_signals.py --derive.

Usage:  .venv/Scripts/python.exe -I -u src/lane_forensic_probe_smoke.py
Writes: eval_out/lane_forensic_smoke_derive.txt
"""

from __future__ import annotations

import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

PKL = ROOT / "eval_out" / "lane_forensic_keys_smoke.pkl"
OUT = ROOT / "eval_out" / "lane_forensic_smoke_derive.txt"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def main() -> int:
    with open(PKL, "rb") as fh:
        recs = pickle.load(fh)
    lines: list[str] = []
    say = lines.append

    in_story = {"tp", "fp", "fn_below_cut", "fn_selection_rule", "nonkey"}
    rows = [r for r in recs if r["bucket"] in in_story]
    all_keys = [r for r in recs if r["is_true_key"] == 1]
    say(f"records {len(recs)}, in-matched-story rows {len(rows)}, keys {len(all_keys)}")

    fn = [r for r in all_keys if r["bucket"] in ("fn_below_cut", "fn_selection_rule")]
    tp = [r for r in all_keys if r["bucket"] == "tp"]
    fps = [r for r in rows if r["bucket"] == "fp"]
    say(f"fp picks: {len(fps)}   (smoke ran pre-fix code; if 0, recount from rows)")
    say(f"fn {len(fn)}, tp {len(tp)}")

    def beat_class(r):
        bl = r.get("beat_last_true", -1)
        return "beat_last" if bl == 1 else ("not_beat_last" if bl == 0 else "unknown")

    fn_nbl = [r for r in fn if beat_class(r) == "not_beat_last"]
    fn_bl = [r for r in fn if beat_class(r) == "beat_last"]
    say(f"fn not_beat_last: {len(fn_nbl)}   fn beat_last: {len(fn_bl)}")

    def words(r):
        return set(TOKEN_RE.findall((r["gist"] or "").lower())) | set(
            TOKEN_RE.findall((r["title"] or "").lower()))

    sets_n = [words(r) for r in fn_nbl]
    sets_f = [words(r) for r in fps] or [set()]
    sets_t = [words(r) for r in tp]
    doc = Counter()
    for ws in sets_n + sets_t + sets_f:
        doc.update(ws)
    vocab = [w for w, c in doc.items() if c >= 5]
    say(f"vocab >=5 docs: {len(vocab)};  fn_nbl n={len(sets_n)} fp n={len(sets_f)} tp n={len(sets_t)}")
    say(f"{'token':<18}{'fn_nbl%':>9}{'fp%':>8}{'tp%':>8}   n/f   n/t")
    tab = []
    for w in vocab:
        a = 100 * sum(1 for ws in sets_n if w in ws) / max(len(sets_n), 1)
        b = 100 * sum(1 for ws in sets_f if w in ws) / max(len(sets_f), 1)
        c = 100 * sum(1 for ws in sets_t if w in ws) / max(len(sets_t), 1)
        tab.append((w, a, b, c, (a + 1) / (b + 1), (a + 1) / (c + 1)))
    tab.sort(key=lambda t: -(t[4] + t[5]))
    for w, a, b, c, r1, r2 in tab[:40]:
        say(f"  {w:<18}{a:>8.1f}%{b:>7.1f}%{c:>7.1f}%   {r1:>5.2f}  {r2:>5.2f}")
    say("")

    # sibling contrast
    sg = defaultdict(list)
    for r in rows:
        sg[(r["album"], r["story_pred"])].append(r)
    pairs = []
    for grp in sg.values():
        by_title = defaultdict(list)
        for r in grp:
            by_title[r["title"]].append(r)
        for r in grp:
            if (r["bucket"] in ("fn_below_cut", "fn_selection_rule")
                    and beat_class(r) == "not_beat_last" and r["title"]):
                sibs = [q for q in by_title[r["title"]] if q["is_picked"] == 1]
                if sibs:
                    pairs.append((r, sibs))
    say(f"fn_nbl with picked same-title sibling: {len(pairs)}")
    wk = [words(r) for r, _ in pairs]
    ws_ = []
    for _, sibs in pairs:
        u = set()
        for s in sibs:
            u |= words(s)
        ws_.append(u)
    st = []
    for w in set().union(*wk):
        ko = sum(1 for a, b in zip(wk, ws_) if w in a and w not in b)
        so = sum(1 for a, b in zip(wk, ws_) if w in b and w not in a)
        both = sum(1 for a, b in zip(wk, ws_) if w in a and w in b)
        st.append((w, ko, so, both))
    st.sort(key=lambda t: -(t[1] - t[2]))
    say("top sibling-separating tokens (key_only, sib_only, both):")
    for w, ko, so, bo in st[:30]:
        say(f"  {w:<18} key_only {ko:>4}  sib_only {so:>4}  both {bo:>4}")
    say("")

    # structured fields on fn_nbl vs fp vs tp
    def expr_of(r):
        return [e.lower() for e in r["main_exprs"]]
    for name, pop in (("fn_nbl", fn_nbl), ("fp", fps), ("tp", tp), ("fn_bl", fn_bl)):
        c = Counter()
        nd = 0
        for r in pop:
            es = expr_of(r)
            if es:
                nd += 1
            c.update(es)
        tot = sum(c.values()) or 1
        say(f"{name}: with-expr {nd}/{len(pop)}; " +
            ", ".join(f"{k}:{v}({100 * v / tot:.0f}%)" for k, v in c.most_common(8)))
    say("")
    # beat_size_true distribution of fn_nbl
    say("fn_nbl beat_size_true dist: " + str(sorted(Counter(
        r.get("beat_size_true", -1) for r in fn_nbl).items())))
    say("tp beat_size_true dist: " + str(sorted(Counter(
        r.get("beat_size_true", -1) for r in tp).items())))
    # occ/beat PRED-scoped flags among fn_nbl (does the pipe see them as beat-last?)
    say("fn_nbl beat_last_pred dist: " + str(sorted(Counter(
        r.get("beat_last_pred", -1) for r in fn_nbl).items())))
    say("fn_nbl occ_last_pred dist: " + str(sorted(Counter(
        r.get("occ_last_pred", -1) for r in fn_nbl).items())))
    say("fn_bl beat_last_pred dist: " + str(sorted(Counter(
        r.get("beat_last_pred", -1) for r in fn_bl).items())))
    say("")
    # s2 distributions
    import numpy as np
    for name, pop in (("fn_nbl", fn_nbl), ("fn_bl", fn_bl), ("tp", tp), ("fp", fps)):
        if pop:
            s2 = np.array([r["s2"] for r in pop])
            say(f"{name}: s2 mean {s2.mean():.3f} p50 {np.quantile(s2, .5):.3f} "
                f"p90 {np.quantile(s2, .9):.3f}  n={len(pop)}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
