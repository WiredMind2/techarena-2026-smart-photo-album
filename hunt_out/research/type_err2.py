"""Remaining OOF categorization errors with the balanced, flattened type model (type_cv.pkl): confusions and the
location context of wrongly typed stories."""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
rows = pickle.load(open(ROOT / "eval_out/choice/type_cv.pkl", "rb"))
albums = {p.stem: pd.read_csv(p, sep="\t") for p in sorted((ROOT / "train").glob("*.txt"))}
ref = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])
tot_rows = sum(len(v) for v in albums.values())
wrong_story_rows = 0
conf = {}
ex = []
for r in rows:
    pred = max(r["balanced"], key=r["balanced"].get)
    truth = pd.Series(r["truth"])
    maj = truth.value_counts().index[0]
    nw = int((truth != pred).sum())
    wrong_story_rows += nw
    if pred != maj:
        conf[(maj, pred)] = conf.get((maj, pred), 0) + len(truth)
        top2 = sorted(r["balanced"].items(), key=lambda kv: -kv[1])[:2]
        ex.append((r["album"], r["sid"], len(truth), maj, pred, round(top2[0][1] - top2[1][1], 2)))
# noise-induced errors
noise_err = 0
for a, df in albums.items():
    q = ref[ref.album == a].set_index("event_id").loc[df.event_id].story_id.astype(str).to_numpy()
    t = df.story_id.astype(str).to_numpy()
    noise_err += int(((t == "Noise") & (q != "Noise")).sum() + ((t != "Noise") & (q == "Noise")).sum())
print("rows", tot_rows, "| wrong rows inside predicted stories", wrong_story_rows, f"({wrong_story_rows / tot_rows:.2%})",
      "| noise-boundary rows", noise_err, f"({noise_err / tot_rows:.2%})")
print("story-level confusions (rows):")
for k, v in sorted(conf.items(), key=lambda kv: -kv[1])[:15]:
    print("  ", k, v)
print("examples (album, story, size, truth, pred, logit margin):")
for e in sorted(ex, key=lambda e: -e[2])[:25]:
    print("  ", e)
