"""Lane FORENSIC — probe: within-burst sibling contrast on the burst dataset.

eval_out/burst_dataset.pkl holds 31,261 predicted-scope title bursts with
TRUE key flags, full captions (title/gist/labels) and stage-1 scores.
Multi-shot bursts holding exactly one key give the cleanest "key shot vs
its same-title siblings" contrast at high n.

Split discipline: derivation half = first 20 albums (alphabetical); the
frozen lexicons for the eval phase still come from lane_forensic_signals
--derive, but this probe verifies the same families at higher power and
checks them on the held-out half.

Usage:  .venv/Scripts/python.exe -I -u src/lane_forensic_probe_bursts.py
Writes: eval_out/lane_forensic_probe_bursts.txt
"""

from __future__ import annotations

import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval_out" / "lane_forensic_probe_bursts.txt"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def words(s: str) -> set[str]:
    return set(TOKEN_RE.findall((s or "").lower()))


def main() -> int:
    with open(ROOT / "eval_out" / "burst_dataset.pkl", "rb") as fh:
        ds = pickle.load(fh)
    albums = sorted({b["album"] for b in ds})
    deriv = set(albums[: len(albums) // 2])
    lines: list[str] = []
    say = lines.append

    multi_key = [b for b in ds if len(b["shots"]) >= 2
                 and sum(1 for s in b["shots"] if s["is_key"]) == 1]
    say(f"bursts {len(ds)}, multi-shot single-key bursts {len(multi_key)} "
        f"(derivation-half {sum(1 for b in multi_key if b['album'] in deriv)})")

    pairs = []          # (key_shot_wordset, siblings_union_wordset, key_shot, burst)
    for b in multi_key:
        if b["album"] not in deriv:
            continue
        key_shot = next(s for s in b["shots"] if s["is_key"])
        sibs = [s for s in b["shots"] if not s["is_key"]]
        kw = words(key_shot["title"]) | words(key_shot["gist"])
        sw = set()
        for s in sibs:
            sw |= words(s["title"]) | words(s["gist"])
        pairs.append((kw, sw, key_shot, b))

    say(f"derivation-half pairs: {len(pairs)}")
    wk = [p[0] for p in pairs]
    ws = [p[1] for p in pairs]
    key_only = Counter()
    sib_only = Counter()
    both = Counter()
    for w in set().union(*wk):
        ko = sum(1 for a, b_ in zip(wk, ws) if w in a and w not in b_)
        so = sum(1 for a, b_ in zip(wk, ws) if w in b_ and w not in a)
        bo = sum(1 for a, b_ in zip(wk, ws) if w in a and w in b_)
        if ko or so or bo:
            key_only[w] = ko
            sib_only[w] = so
            both[w] = bo
    order = sorted(set().union(*[set(key_only), set(sib_only)]),
                   key=lambda w: -(key_only[w] - sib_only[w]))
    say(f"{'token':<18}{'key_only':>9}{'sib_only':>9}{'both':>7}   net")
    for w in order[:45]:
        say(f"  {w:<18}{key_only[w]:>9}{sib_only[w]:>9}{both[w]:>7}   {key_only[w] - sib_only[w]:>+5}")
    say("")

    # position of the key within the burst (verification of the beat artifact
    # on this dataset) + key-shot s1 vs sibling s1
    pos_dist = Counter()
    s1_k, s1_s = [], []
    for b in multi_key:
        ki = next(i for i, s in enumerate(b["shots"]) if s["is_key"])
        pos_dist[(ki, len(b["shots"]))] += 1
        key_shot = b["shots"][ki]
        s1_k.append(key_shot["s1"])
        s1_s.extend(s["s1"] for s in b["shots"] if not s["is_key"])
    say("key position within multi-shot single-key bursts (pos,size): "
        + ", ".join(f"({p},{s}):{c}" for (p, s), c in sorted(pos_dist.items())[:12]))
    say(f"key-shot s1 mean {np.mean(s1_k):.3f}  sibling s1 mean {np.mean(s1_s):.3f}  "
        f"P(key s1 > sib max) = {np.mean([1.0]) if not s1_s else ''}")
    say("")

    # caption-side structured contrast at high n: humans, gist len, labels
    n_hum_k, n_hum_s = [], []
    len_k, len_s = [], []
    lab_k, lab_s = Counter(), Counter()
    for kw, sw, key_shot, b in pairs:
        def nh(s):
            g = s["gist"]
            return len(set(re.findall(r"<Human[^>]*>", g or ""))) + \
                len(set(re.findall(r"<Humans[^>]*>", g or "")))
        n_hum_k.append(nh(key_shot))
        n_hum_s.append(max(nh(s) for s in b["shots"] if not s["is_key"]))
        len_k.append(len(key_shot["gist"]))
        len_s.append(np.mean([len(s["gist"]) for s in b["shots"] if not s["is_key"]]))
        lab_k[key_shot["labels"]] += 1
        for s in b["shots"]:
            if not s["is_key"]:
                lab_s[s["labels"]] += 1
    say(f"human-tag count: key mean {np.mean(n_hum_k):.2f} vs sibling max mean {np.mean(n_hum_s):.2f}, "
        f"key>sib {np.mean(np.array(n_hum_k) > np.array(n_hum_s)):.2f}, "
        f"key<sib {np.mean(np.array(n_hum_k) < np.array(n_hum_s)):.2f}")
    say(f"gist chars: key mean {np.mean(len_k):.0f} vs sibling mean {np.mean(len_s):.0f}, "
        f"key>sib {np.mean(np.array(len_k) > np.array(len_s)):.2f}")
    tot_k = sum(lab_k.values()) or 1
    tot_s = sum(lab_s.values()) or 1
    say("labels: key  " + ", ".join(f"{k}:{100 * v / tot_k:.0f}%" for k, v in lab_k.most_common(8)))
    say("labels: sibs " + ", ".join(f"{k}:{100 * v / tot_s:.0f}%" for k, v in lab_s.most_common(8)))
    say("")

    # verify on the HELD-OUT half: net key_only - sib_only for the top-15
    # derivation tokens (honest generalization check)
    top = [w for w in order[:15]]
    pairs_h = []
    for b in multi_key:
        if b["album"] in deriv:
            continue
        key_shot = next(s for s in b["shots"] if s["is_key"])
        sibs = [s for s in b["shots"] if not s["is_key"]]
        kw = words(key_shot["title"]) | words(key_shot["gist"])
        sw = set()
        for s in sibs:
            sw |= words(s["title"]) | words(s["gist"])
        pairs_h.append((kw, sw))
    say(f"held-out-half pairs: {len(pairs_h)}; top-15 derivation tokens:")
    for w in top:
        ko = sum(1 for a, b_ in pairs_h if w in a and w not in b_)
        so = sum(1 for a, b_ in pairs_h if w in b_ and w not in a)
        say(f"  {w:<18} key_only {ko:>5}  sib_only {so:>5}  net {ko - so:>+5}")
    say("")

    # candidate UNION lexicon (draft; final freeze happens in
    # lane_forensic_signals --eval): per-row precision on ALL burst rows,
    # both halves separately
    UNION = ("view", "orientation", "smiles", "laughing", "smile", "landscape",
             "stage", "crowd", "selfie", "portrait", "detailed", "together",
             "group", "panorama", "candles", "overexposed", "toast", "clapping")
    for half_name, half in (("deriv", deriv), ("heldout", set(albums[len(albums) // 2:]))):
        n_fire = n_key = n_rows = 0
        fire_in_key_burst = fire_key = 0
        for b in ds:
            if b["album"] not in half:
                continue
            holds = any(s["is_key"] for s in b["shots"])
            for s in b["shots"]:
                n_rows += 1
                on = bool(words(s["title"]) | words(s["gist"]) & set()) or \
                    len(set(UNION) & (words(s["title"]) | words(s["gist"]))) > 0
                on = len(set(UNION) & (words(s["title"]) | words(s["gist"]))) > 0
                if on:
                    n_fire += 1
                    n_key += 1 if s["is_key"] else 0
                if holds and on:
                    fire_in_key_burst += 1
                    fire_key += 1 if s["is_key"] else 0
        say(f"UNION lexicon [{half_name}]: fires {n_fire}/{n_rows} rows "
            f"({100 * n_fire / max(n_rows, 1):.1f}%), P(key|fire) = "
            f"{n_key / max(n_fire, 1):.3f}  (base P(key|row) = "
            f"{sum(1 for b in ds if b['album'] in half for s in b['shots'] if s['is_key']) / max(sum(1 for b in ds if b['album'] in half for s in b['shots']), 1):.3f})"
            f"; within key-holding bursts P(key|fire) = {fire_key / max(fire_in_key_burst, 1):.3f}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
