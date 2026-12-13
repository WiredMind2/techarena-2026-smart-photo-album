"""Templated: is there a strict per-type priority over moment KINDS?
kind = generic template title (recurs in >= 3 albums) | 'PERSON' | 'ATTR:<tag>' (album-specific landmark by entity tag).
Pairwise test inside stories (key kind vs non-key kind), minority share vs a shuffled null."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
d["tag"] = d.gist.str.extract(r"<(\w+?)\d+>", expand=False).fillna("-")
t = d[(d.fam == "template") & (d.true_story != "Noise")].copy()
nalb = t.groupby(["story_type", "base"]).album.transform("nunique")
t["kind"] = np.where(nalb >= 3, "G:" + t.base, np.where(t.tag.isin(["Human", "Humans"]), "PERSON", "ATTR:" + t.tag))
M = t.groupby(["album", "true_story", "g"], sort=False).agg(type=("story_type", "first"), kind=("kind", "first"), key=("key", "any"),
                                                           first=("idx", "min")).reset_index()
rng = np.random.default_rng(0)


def stats(shuffle=False):
    cnt = {}
    for (a, s), g in M.groupby(["album", "true_story"]):
        keys = g.key.to_numpy().copy()
        if shuffle:
            rng.shuffle(keys)
        kinds = g.kind.to_numpy(); ty = g.type.iloc[0]
        for i, j in itertools.combinations(range(len(g)), 2):
            if keys[i] != keys[j] and kinds[i] != kinds[j]:
                A, B = sorted([kinds[i], kinds[j]])
                win = kinds[i] if keys[i] else kinds[j]
                c = cnt.setdefault((ty, A, B), [0, 0])
                c[0 if win == A else 1] += 1
    arr = np.array([v for v in cnt.values() if sum(v) >= 4]).reshape(-1, 2)
    return len(arr), round(np.minimum(arr[:, 0], arr[:, 1]).sum() / arr.sum(), 3), round((np.minimum(arr[:, 0], arr[:, 1]) == 0).mean(), 3)


print("kind pairs (n, minority share, strictly ordered share):", stats(), "| shuffled null:", stats(True))
# within the same kind (two moments of one kind, one keyed): how often does the EARLIER one win?
same = []
for (a, s), g in M.groupby(["album", "true_story"]):
    for kd, h in g.groupby("kind"):
        if len(h) >= 2 and h.key.nunique() == 2:
            h = h.sort_values("first")
            same.append(bool(h.key.iloc[0]))
print("same-kind contests:", len(same), "| earlier moment keyed in", round(np.mean(same), 3))
