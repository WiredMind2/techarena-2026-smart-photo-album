"""Strict priority test: for moment templates A, B co-occurring in a story (same story type), count stories with
(A key, B not) vs (B key, A not). A fixed priority order makes one direction ~0. Compare with a null where key
flags are shuffled among the story's moments (keeping k)."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").reset_index(drop=True)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
rng = np.random.default_rng(0)


def stats(fam, shuffle=False):
    t = d[(d.fam == fam) & (d.true_story != "Noise")]
    mom = t.groupby(["album", "true_story", "story_type", "base"]).key.any().reset_index()
    # keep templates that recur in >= 5 stories of the same type
    rec = mom.groupby(["story_type", "base"]).true_story.transform("size") >= 5
    mom = mom[rec]
    cnt = {}
    for (a, s, ty), g in mom.groupby(["album", "true_story", "story_type"]):
        keys = g.key.to_numpy().copy()
        if shuffle:
            rng.shuffle(keys)
        b = g.base.to_numpy()
        for i, j in itertools.combinations(range(len(b)), 2):
            if keys[i] != keys[j]:
                A, B = sorted([b[i], b[j]])
                win = b[i] if keys[i] else b[j]
                c = cnt.setdefault((ty, A, B), [0, 0])
                c[0 if win == A else 1] += 1
    arr = np.array([v for v in cnt.values() if sum(v) >= 4]).reshape(-1, 2)
    if len(arr) == 0:
        return 0, None, None
    minority = np.minimum(arr[:, 0], arr[:, 1]).sum() / arr.sum()
    strict = (np.minimum(arr[:, 0], arr[:, 1]) == 0).mean()
    return len(arr), round(minority, 3), round(strict, 3)


for fam in ["template", "plain"]:
    print(fam, "real   (pairs, minority share, share of strictly ordered pairs):", stats(fam))
    print(fam, "shuffled null                                               :", stats(fam, True))
