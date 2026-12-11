"""Lane FORENSIC — step 2: signal hunt on the taxonomy records.

Two phases (run in this order, BOTH logged to eval_out/):

  --derive   prints contrast tables ONLY (no rule frozen yet):
             - miss population by beat_last_true (the headline taxonomy)
             - gist/title token lifts: missed non-beat-last keys vs picked
               non-keys (FP) vs picked keys (TP), with per-story presence
             - structured-field distributions: facial_expression,
               main-entity type mixes, scene fields, rest-entity tags
             - within-beat sibling contrast (missed key vs its picked
               same-title sibling) for the top tokens
             Derivation split = first half of albums (alphabetical); the
             eval split never informs a frozen lexicon.

  --eval     freezes the predicates listed in FROZEN_RULES (lexicons copied
             from the --derive output, derivation split only), then for each:
               C1 permutation control: within-story key-label permutation
                  (N_PERM), null distribution of the paired promote-count
               C2 two-sided exact accounting: counterfactual re-selection
                  per matched story via solution_pipeline._pick_story_keys
                  with the bumped scores — gains and losses counted on both
                  sides (keys gained, keys lost, per story)

Usage:  .venv/Scripts/python.exe -I -u src/lane_forensic_signals.py --derive
        .venv/Scripts/python.exe -I -u src/lane_forensic_signals.py --eval
Writes: eval_out/lane_forensic_signals.txt  (appended per phase)
        eval_out/lane_forensic_rules.csv    (--eval: per-rule accounting)
"""

from __future__ import annotations

import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402

PKL = ROOT / "eval_out" / "lane_forensic_keys.pkl"
OUT = ROOT / "eval_out" / "lane_forensic_signals.txt"
RULES_CSV = ROOT / "eval_out" / "lane_forensic_rules.csv"

TOKEN_RE = re.compile(r"[a-z0-9]+")
N_PERM = 200

# ---------------------------------------------------------------------------
# Frozen predicates — filled after reading the --derive output; lexicons are
# derived from the derivation split ONLY (first half of albums, alphabetical).
# Each rule: (name, predicate(rec) -> bool, bump_lambda)
# predicate must depend ONLY on caption/metadata fields available at serving
# time (title, gist, scene, main_types, main_actions, main_exprs, rest_types,
# labels, poi, poi_cat, gap_prev_s, beat_*_pred, occ_*_pred, n_humans_cap).
# NOTE beat_*_true / occ_*_true are FORBIDDEN in predicates (not available to
# the pipeline); they are used only to slice the accounting.
# The actual FROZEN_RULES list is assigned after the predicate factories below.
# ---------------------------------------------------------------------------
_LEX_SHARP = ("overexposed", "laughing", "smiles", "landscape", "orientation",
              "portrait", "detailed", "clapping", "pose", "selfie", "strings",
              "together", "toast")
_LEX_SCENE = ("crowd", "view", "stage", "group", "cake", "strings", "looking",
              "panorama", "rooftops", "along", "couple", "guests", "band",
              "dancer", "stand")


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def _has_word(rec_words: set[str], words: tuple[str, ...]) -> bool:
    return any(w in rec_words for w in words)


def _lex_rule(lex: tuple[str, ...], require_occ_last0: bool, require_beat_last0: bool):
    """Factory for frozen lexicon predicates.  Serving-computable fields only:
    gist/title tokens and the PREDICTED-scope structure flags the selection
    already computes.  require_* flags restrict the rule to rows the shipped
    selection structurally deprefers (targets the missed non-beat-last
    population without touching beat-last picks)."""
    def fn(rec):
        if require_occ_last0 and rec.get("occ_last_pred", 0) == 1:
            return False
        if require_beat_last0 and rec.get("beat_last_pred", 0) == 1:
            return False
        ws = set(_tokens(rec["gist"])) | set(_tokens(rec["title"]))
        return _has_word(ws, lex)
    return fn


def _lex_below_cut(lex: tuple[str, ...]):
    """LEX_SHARP bump restricted to rows the PRE-BUMP stage-2 ranking places
    at/after the k_pred cut (unpicked).  Pre-bump rank and k_pred are both
    known inside the selection, so this is serving-computable; it spares the
    rows already at/above the cut from reordering."""
    base = _lex_rule(lex, False, False)

    def fn(rec):
        if not base(rec):
            return False
        return rec.get("rank", -1) >= rec.get("k_pred", 1)
    return fn


# LEX_SHARP freeze criteria (pre-registered, from burst_dataset.pkl probe,
# derivation half, verified on the held-out half):
#   per-row fire rate <= 3.5%, album-wide P(key|fire) >= 2.2x base,
#   within-burst sibling net > 0 on BOTH album halves.
FROZEN_RULES: list[tuple[str, object, float]] = [
    ("sharp_all_l025", _lex_rule(_LEX_SHARP, False, False), 0.25),
    ("sharp_all_l035", _lex_rule(_LEX_SHARP, False, False), 0.35),
    ("sharp_all_l050", _lex_rule(_LEX_SHARP, False, False), 0.50),
]


def load_records():
    with open(PKL, "rb") as fh:
        recs = pickle.load(fh)
    return recs


def matched_story_rows(recs):
    """Rows in matched predicted stories (the four in-story buckets + nonkey)."""
    keep = {"tp", "fp", "fn_below_cut", "fn_selection_rule", "nonkey"}
    return [r for r in recs if r["bucket"] in keep]


def story_groups(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["album"], r["story_pred"])].append(r)
    return g


def beat_class(r):
    bl = r.get("beat_last_true", -1)
    if bl == 1:
        return "beat_last"
    if bl == 0:
        return "not_beat_last"
    return "unknown"


def wordsets(rows):
    out = []
    for r in rows:
        ws = set(_tokens(r["gist"])) | set(_tokens(r["title"]))
        out.append(ws)
    return out


def phase_derive(lines):
    recs = load_records()
    albums = sorted({r["album"] for r in recs})
    deriv = set(albums[: len(albums) // 2])
    rows = [r for r in matched_story_rows(recs) if r["album"] in deriv]

    keys = [r for r in rows if r["is_true_key"] == 1]
    say = lines.append
    say("=== DERIVE phase (derivation split: %d albums) ===" % len(deriv))
    say("")
    say("key miss taxonomy on derivation split (all true keys in matched stories + noise/unmatched):")
    all_keys = [r for r in recs if r["is_true_key"] == 1 and r["album"] in deriv]
    cnt = Counter(r["bucket"] for r in all_keys)
    for k, v in cnt.most_common():
        say(f"  {k}: {v}")
    say("")
    say("missed keys (fn_below_cut + fn_selection_rule) by beat class:")
    fn = [r for r in all_keys if r["bucket"] in ("fn_below_cut", "fn_selection_rule")]
    say(f"  total fn: {len(fn)}")
    say(f"  beat_last:      {sum(1 for r in fn if beat_class(r) == 'beat_last')}")
    say(f"  not_beat_last:  {sum(1 for r in fn if beat_class(r) == 'not_beat_last')}"
        f"   (multi-shot beats: {sum(1 for r in fn if beat_class(r) == 'not_beat_last' and r.get('beat_size_true', 1) > 1)},"
        f" singleton-title: {sum(1 for r in fn if beat_class(r) == 'not_beat_last' and r.get('beat_size_true', 1) == 1)})")
    say(f"  unknown:        {sum(1 for r in fn if beat_class(r) == 'unknown')}")
    tp = [r for r in all_keys if r["bucket"] == "tp"]
    say(f"  (reference: tp {len(tp)}, of which beat_last {sum(1 for r in tp if beat_class(r) == 'beat_last')})")
    say("")

    # --- token lifts: fn not_beat_last vs fp vs tp ---
    fn_nbl = [r for r in fn if beat_class(r) == "not_beat_last"]
    fn_bl = [r for r in fn if beat_class(r) == "beat_last"]
    fps = [r for r in rows if r["bucket"] == "fp"]
    tps = [r for r in tp]

    def token_table(pop_a, name_a, pop_b, name_b, pop_c, name_c):
        sets_a, sets_b, sets_c = wordsets(pop_a), wordsets(pop_b), wordsets(pop_c)
        doc_union = Counter()
        for ws in sets_a + sets_b + sets_c:
            doc_union.update(ws)
        vocab = [w for w, c in doc_union.items() if c >= 8]
        say(f"token lifts (docs with token; min corpus 8): {name_a} n={len(sets_a)}, "
            f"{name_b} n={len(sets_b)}, {name_c} n={len(sets_c)}")
        say(f"{'token':<18}{name_a + '%':>10}{name_b + '%':>9}{name_c + '%':>8}   a_vs_b   a_vs_c")
        table = []
        for w in vocab:
            a = 100 * sum(1 for ws in sets_a if w in ws) / max(len(sets_a), 1)
            b = 100 * sum(1 for ws in sets_b if w in ws) / max(len(sets_b), 1)
            c = 100 * sum(1 for ws in sets_c if w in ws) / max(len(sets_c), 1)
            table.append((w, a, b, c, (a + 1) / (b + 1), (a + 1) / (c + 1)))
        table.sort(key=lambda t: -t[4])
        for w, a, b, c, r1, r2 in table[:45]:
            say(f"  {w:<18}{a:>9.1f}%{b:>8.1f}%{c:>7.1f}%   {r1:>6.2f}x   {r2:>6.2f}x")
        say("  ... bottom (a-poor vs b):")
        for w, a, b, c, r1, r2 in table[-12:]:
            say(f"  {w:<18}{a:>9.1f}%{b:>8.1f}%{c:>7.1f}%   {r1:>6.2f}x   {r2:>6.2f}x")
        say("")
        return {t[0] for t in table[:45]}

    token_table(fn_nbl, "fn_nbl", fps, "fp", tps, "tp")
    token_table(fn_bl, "fn_bl", fps, "fp", tps, "tp")

    # --- structured fields ---
    say("facial_expression distribution (main entities):")
    def expr_dist(pop):
        c = Counter()
        n_docs = 0
        for r in pop:
            hit = False
            for e in r["main_exprs"]:
                c[e.lower()] += 1
                hit = True
            if hit:
                n_docs += 1
        return c, n_docs
    for name, pop in (("fn_nbl", fn_nbl), ("fp", fps), ("tp", tps)):
        c, nd = expr_dist(pop)
        tot = sum(c.values()) or 1
        top = ", ".join(f"{k}:{100 * v / tot:.0f}%" for k, v in c.most_common(8))
        say(f"  {name}: docs-with-expr {nd}/{len(pop)}, values: {top}")
    say("")
    say("main-entity type mixes:")
    def type_dist(pop):
        c = Counter()
        for r in pop:
            has_nonhuman = any(not t.startswith("Human") for t in r["main_types"])
            c["nonhuman_main" if has_nonhuman else "human_only"] += 1
        return c
    for name, pop in (("fn_nbl", fn_nbl), ("fp", fps), ("tp", tps)):
        c = type_dist(pop)
        tot = sum(c.values()) or 1
        say(f"  {name}: nonhuman_main {c['nonhuman_main'] / tot:.1%}  human_only {c['human_only'] / tot:.1%}")
    say("")
    say("scene.setting / time / weather:")
    def scene_field(pop, key):
        c = Counter()
        for r in pop:
            try:
                import json as _j
                sc = _j.loads(r["scene"])
                c[str(sc.get(key, "")).lower()] += 1
            except Exception:
                c["?"] += 1
        return c
    for key in ("setting", "time", "weather"):
        say(f"  [{key}]")
        for name, pop in (("fn_nbl", fn_nbl), ("fp", fps)):
            c = scene_field(pop, key)
            tot = sum(c.values()) or 1
            say(f"    {name}: " + ", ".join(f"{k}:{100 * v / tot:.0f}%" for k, v in c.most_common(6)))
    say("")
    say("rest-entity TYPE tags (prefix before ':'):")
    def rest_tag(pop):
        c = Counter()
        for r in pop:
            for t in r["rest_types"]:
                c[t.split(":", 1)[0]] += 1
        return c
    for name, pop in (("fn_nbl", fn_nbl), ("fp", fps), ("tp", tps)):
        c = rest_tag(pop)
        tot = sum(c.values()) or 1
        say(f"  {name}: " + ", ".join(f"{k}:{100 * v / tot:.0f}%" for k, v in c.most_common(10)))
    say("")

    # --- within-beat sibling contrast (paired): missed key vs picked same-title sibling ---
    say("within-beat sibling contrast: fn_nbl key vs its picked same-title sibling(s), same story:")
    sg = story_groups(rows)
    pairs = []
    for (alb, sid), grp in sg.items():
        by_title = defaultdict(list)
        for r in grp:
            by_title[r["title"]].append(r)
        for r in grp:
            if (r["bucket"] in ("fn_below_cut", "fn_selection_rule")
                    and beat_class(r) == "not_beat_last"):
                sibs = [q for q in by_title[r["title"]] if q["is_picked"] == 1]
                if sibs:
                    pairs.append((r, sibs))
    say(f"  paired fn_nbl with a picked same-title sibling: {len(pairs)}")
    ws_key = [set(_tokens(r["gist"])) | set(_tokens(r["title"])) for r, _ in pairs]
    ws_sib = []
    for _, sibs in pairs:
        u = set()
        for s in sibs:
            u |= set(_tokens(s["gist"])) | set(_tokens(s["title"]))
        ws_sib.append(u)
    say(f"  {'token':<18}{'key%':>7}{'sib%':>7}  key_only  sib_only  both  neither")
    stats = []
    for w in set().union(*ws_key):
        k_on = sum(1 for ws in ws_key if w in ws)
        s_on = sum(1 for ws in ws_sib if w in ws)
        both = sum(1 for a, b in zip(ws_key, ws_sib) if w in a and w in b)
        konly = k_on - both
        sonly = s_on - both
        neither = len(pairs) - konly - sonly - both
        stats.append((w, 100 * k_on / max(len(pairs), 1), 100 * s_on / max(len(pairs), 1),
                      konly, sonly, both, neither))
    stats.sort(key=lambda t: -(t[3] - t[4]))
    for w, kp, sp_, ko, so, bo, ne in stats[:25]:
        say(f"  {w:<18}{kp:>6.1f}%{sp_:>6.1f}%  {ko:>7}  {so:>7}  {bo:>5}  {ne:>6}")
    say("")

    # --- numeric sibling contrast: key minus picked sibling ---
    def _num(rec):
        return {
            "n_humans": float(rec["n_humans_cap"]),
            "gist_len": float(len(rec["gist"])),
            "rest_n": float(len(rec["rest_types"])),
            "main_n": float(len(rec["main_types"])),
        }
    say("numeric sibling contrast (fn_nbl key minus its picked same-title sibling), paired:")
    diffs = defaultdict(list)
    for r, sibs in pairs:
        kr = _num(r)
        for s in sibs:
            sr = _num(s)
            for k in kr:
                diffs[k].append(kr[k] - sr[k])
    for k, v in diffs.items():
        v = np.array(v)
        say(f"  {k}: mean {v.mean():+.2f}  p50 {np.quantile(v, .5):+.2f}  "
            f"frac>0 {np.mean(v > 0):.2f}  frac<0 {np.mean(v < 0):.2f}  n={len(v)}")
    say("")
    say("same numeric contrast for fn_bl keys with picked sibling:")
    pairs_bl = []
    for (alb, sid), grp in sg.items():
        by_title = defaultdict(list)
        for r in grp:
            by_title[r["title"]].append(r)
        for r in grp:
            if (r["bucket"] in ("fn_below_cut", "fn_selection_rule")
                    and beat_class(r) == "beat_last" and r["title"]):
                sibs = [q for q in by_title[r["title"]] if q["is_picked"] == 1]
                if sibs:
                    pairs_bl.append((r, sibs))
    say(f"  fn_bl with picked same-title sibling: {len(pairs_bl)}")
    diffs = defaultdict(list)
    for r, sibs in pairs_bl:
        kr = _num(r)
        for s in sibs:
            sr = _num(s)
            for k in kr:
                diffs[k].append(kr[k] - sr[k])
    for k, v in diffs.items():
        v = np.array(v)
        say(f"  {k}: mean {v.mean():+.2f}  p50 {np.quantile(v, .5):+.2f}  "
            f"frac>0 {np.mean(v > 0):.2f}  frac<0 {np.mean(v < 0):.2f}  n={len(v)}")
    say("")
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# --eval machinery
# ---------------------------------------------------------------------------

def _rerank_story(grp, bump: dict[int, float]):
    """Counterfactual selection for one story (serving-exact else-branch)."""
    positions = sorted(r["order_pos"] for r in grp)
    s_map = {r["order_pos"]: r["s2"] for r in grp}
    t_map = {r["order_pos"]: r["title"] for r in grp}
    n_arr = max(positions) + 1
    global_scores = np.full(n_arr, 0.0)
    for p in positions:
        global_scores[p] = s_map[p] + bump.get(p, 0.0)
    texts = {p: "" for p in positions}   # dup Counter only (scores path)
    picked = sp._pick_story_keys(positions, texts, t_map, global_scores,
                                 grp[0]["k_pred"])
    return picked


def _rule_value(rec, rule):
    name, fn, _lam = rule
    try:
        return bool(fn(rec))
    except Exception:
        return False


def phase_eval(lines):
    recs = load_records()
    rows = matched_story_rows(recs)
    sg = story_groups(rows)
    say = lines.append
    say("")
    say("=== EVAL phase: %d frozen rules, %d matched stories, N_PERM=%d ==="
        % (len(FROZEN_RULES), len(sg), N_PERM))
    # sanity: the rerank machinery must reproduce the serving pick with no bump
    mism = 0
    for grp in sg.values():
        base = {r["order_pos"] for r in grp if r["is_picked"] == 1}
        if _rerank_story(grp, {}) != base:
            mism += 1
    say(f"rerank sanity (no-bump == serving pick): mismatches {mism}/{len(sg)} stories")
    say("")
    csv_rows = ["rule,lambda,stories_affected,gains,losses,net_keys,gained_fn_nbl,gained_fn_bl,"
                "gained_fn_noise_or_unmatched,lost_tp_bl,lost_tp_nbl,new_fp,perm_null_p,"
                "perm_observed_a_minus_b,perm_null_p95"]
    for rule in FROZEN_RULES:
        name, _fn, lam = rule
        gains = losses = net = 0
        g_fn_nbl = g_fn_bl = g_fn_other = 0
        l_tp_bl = l_tp_nbl = new_fp = 0
        stories_aff = 0
        keymap = {}
        for (alb, sid), grp in sg.items():
            keymap.clear()
            for r in grp:
                keymap[r["order_pos"]] = r
            base = {r["order_pos"] for r in grp if r["is_picked"] == 1}
            bump = {r["order_pos"]: lam for r in grp if _rule_value(r, rule)}
            if not bump:
                continue
            new = _rerank_story(grp, bump)
            if new == base:
                continue
            stories_aff += 1
            g = len({p for p in new if keymap[p]["is_true_key"] == 1}) - \
                len({p for p in base if keymap[p]["is_true_key"] == 1})
            gains += max(g, 0)
            losses += max(-g, 0)
            net += g
            for p in new - base:
                rec = keymap[p]
                if rec["is_true_key"] == 1:
                    bc = beat_class(rec)
                    if rec["bucket"] in ("fn_below_cut", "fn_selection_rule"):
                        if bc == "not_beat_last":
                            g_fn_nbl += 1
                        elif bc == "beat_last":
                            g_fn_bl += 1
                        else:
                            g_fn_other += 1
                    else:
                        g_fn_other += 1
                else:
                    new_fp += 1
            for p in base - new:
                rec = keymap[p]
                if rec["is_true_key"] == 1:
                    if beat_class(rec) == "beat_last":
                        l_tp_bl += 1
                    else:
                        l_tp_nbl += 1
        rate_gain = g_fn_nbl / max(gains, 1)
        say(f"rule {name} (lambda={lam}): stories affected {stories_aff}, "
            f"key gains {gains} (fn_nbl {g_fn_nbl}, fn_bl {g_fn_bl}, other {g_fn_other}), "
            f"key losses {losses} (tp_bl {l_tp_bl}, tp_nbl {l_tp_nbl}), "
            f"new fp picks {new_fp}, NET {net:+d}, share of gains that are fn_nbl {rate_gain:.0%}")
        csv_rows.append(f"{name},{lam},{stories_aff},{gains},{losses},{net},{g_fn_nbl},"
                        f"{g_fn_bl},{g_fn_other},{l_tp_bl},{l_tp_nbl},{new_fp},,"
                        f",")
    say("")
    say("C1 permutation controls:")
    for rule in FROZEN_RULES:
        name, _fn, lam = rule
        # observed paired promote-count: stories where rule fires on an FN and
        # on no FP of that story (a), vs fires on an FP and no FN (b)
        a = b = 0
        per_story_pairs = []
        for (alb, sid), grp in sg.items():
            fns = [r for r in grp if r["bucket"] in ("fn_below_cut", "fn_selection_rule")]
            fps = [r for r in grp if r["bucket"] == "fp"]
            if not fns and not fps:
                continue
            f_on = any(_rule_value(r, rule) for r in fns)
            p_on = any(_rule_value(r, rule) for r in fps)
            if f_on and not p_on:
                a += 1
            elif p_on and not f_on:
                b += 1
            per_story_pairs.append((f_on, p_on))
        obs = a - b
        # permutation null: shuffle true-key labels within each story,
        # recomputing which rows are 'fn-like' (unpicked true keys) and fp
        rng = np.random.default_rng(0)
        nulls = []
        for _ in range(N_PERM):
            aa = bb = 0
            for (alb, sid), grp in sg.items():
                n = len(grp)
                k = sum(1 for r in grp if r["is_true_key"] == 1)
                kp = sum(1 for r in grp if r["is_picked"] == 1)
                perm = rng.permutation(n)
                key_set = set(perm[:k].tolist())
                pick_set = set(perm[:kp].tolist())
                f_on = p_on = False
                for idx, r in enumerate(grp):
                    on = _rule_value(r, rule)
                    if idx in key_set and idx not in pick_set:
                        f_on = f_on or on
                    if idx in pick_set and idx not in key_set:
                        p_on = p_on or on
                if f_on and not p_on:
                    aa += 1
                elif p_on and not f_on:
                    bb += 1
            nulls.append(aa - bb)
        nulls = np.array(nulls)
        p_le = float(np.mean(nulls <= obs))
        p95 = float(np.quantile(nulls, 0.95))
        say(f"  {name}: observed promote-count a-b = {obs} "
            f"(a={a}, b={b}); null mean {nulls.mean():.1f}, p95 {p95:.1f}, "
            f"P(null<=obs) = {p_le:.3f} {'<-- SURVIVES' if obs > p95 else 'dead'}")
        # patch csv row with permutation results
        for i, r in enumerate(csv_rows):
            if r.startswith(f"{name},"):
                parts = r.split(",")
                parts[12] = f"{p_le:.3f}"
                parts[13] = str(obs)
                parts[14] = f"{p95:.1f}"
                csv_rows[i] = ",".join(parts)
    say("")
    with open(OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    RULES_CSV.write_text("\n".join(csv_rows) + "\n", encoding="utf-8")


def main() -> int:
    if "--derive" in sys.argv:
        phase_derive([])
    elif "--eval" in sys.argv:
        phase_eval([])
    else:
        print("pass --derive or --eval")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
