"""Is the album owner (most frequent person description) over-represented among keys?"""
from pathlib import Path
import json
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
fam = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").groupby("album").fam.first()
rows = []
for p in sorted((ROOT / "train").glob("*.txt")):
    df = pd.read_csv(p, sep="\t")
    cap = df.Caption.map(json.loads)
    gist = cap.map(lambda c: c.get("<GIST>", ""))
    me = cap.map(lambda c: json.dumps(c.get("<MAIN_ENTITY>", {})))
    humans = gist.map(lambda g: re.findall(r"<Humans?\d+>([^<]+)</Humans?\d+>", g))
    df["human"] = humans
    df["me"] = me
    df["album"] = p.stem
    df["fam"] = fam[p.stem]
    df["key"] = df.key_photo.eq("Y")
    rows.append(df[["album", "fam", "story_id", "key", "human", "me", "Caption"]])
d = pd.concat(rows, ignore_index=True)
d = d[d.story_id != "Noise"]
print(d.groupby("fam").apply(lambda g: g.human.map(len).gt(0).mean(), include_groups=False).round(3).to_dict(), "share of rows with a person")
# key words that describe hair etc.: take the MAIN_ENTITY human records
def person_keys(me):
    try:
        o = json.loads(me)
    except Exception:
        return []
    out = []
    for k, v in o.items():
        if k.startswith("<Human") and isinstance(v, dict):
            out.append(json.dumps({kk: vv for kk, vv in v.items() if kk not in ("action", "pose", "expression")}, sort_keys=True))
    return out
d["persons"] = d.me.map(person_keys)
ex = d[d.persons.map(len) > 0].iloc[0]
print("example MAIN_ENTITY:", ex.me[:300])
for f, g in d.groupby("fam"):
    rates = []
    for a, h in g.groupby("album"):
        cnt = h.persons.explode().value_counts()
        if cnt.empty:
            continue
        top = cnt.index[0]
        has = h.persons.map(lambda ps: top in ps)
        rates.append({"album": a, "top_share": has.mean(), "key_rate_top": h.key[has].mean(), "key_rate_other_person": h.key[~has & h.persons.map(len).gt(0)].mean(), "key_rate_noperson": h.key[h.persons.map(len).eq(0)].mean(), "keys_with_top": h.key[has].sum() / max(1, h.key.sum())})
    r = pd.DataFrame(rates)
    print(f, r.drop(columns="album").mean().round(3).to_dict())
