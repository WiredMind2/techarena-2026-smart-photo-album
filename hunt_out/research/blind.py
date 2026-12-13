"""Blind moment lists for a manual annotation test. Prints moments (no key flags) and stores the truth separately."""
import sys
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
album, which = sys.argv[1], [int(v) for v in sys.argv[2].split(",")]
df = pd.read_csv(ROOT / "train" / f"{album}.txt", sep="\t")
cap = df.Caption.map(json.loads)
df["title"] = cap.map(lambda c: c.get("<TITLE>", ""))
df["gist"] = cap.map(lambda c: c.get("<GIST>", "")).str.replace(r"</?\w+>", "", regex=True)
stories = [s for s in pd.unique(df.story_id) if s != "Noise"]
truth = {}
for k in which:
    sid = stories[k]
    g = df[df.story_id == sid]
    moments = g.groupby((g.title != g.title.shift()).cumsum(), sort=False).agg(title=("title", "first"), n=("title", "size"),
                                                                                  gist=("gist", "first"), key=("key_photo", lambda s: (s == "Y").any()))
    print(f"\n### {album} {sid} | type: {g.story_type.iloc[0]} | k = {int((g.key_photo == 'Y').sum())} | moments {len(moments)}")
    for i, r in enumerate(moments.itertuples()):
        print(f"  m{i:02d} [{r.n}] {r.title} :: {r.gist[:90]}")
    truth[f"{album}|{sid}"] = [i for i, r in enumerate(moments.itertuples()) if r.key]
json.dump(truth, open(ROOT / "eval_out/choice/blind_truth.json", "w"))
