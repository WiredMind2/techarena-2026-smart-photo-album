"""Print whole true stories with every input field, scenes and keys marked."""
import sys
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
album = sys.argv[1]
which = [int(v) for v in sys.argv[2].split(",")]
df = pd.read_csv(ROOT / "train" / f"{album}.txt", sep="\t")
stories = [s for s in pd.unique(df.story_id) if s != "Noise"]
for k in which:
    sid = stories[k]
    g = df[df.story_id == sid]
    print(f"\n=== {album} {sid} type={g.story_type.iloc[0]} n={len(g)} keys={int((g.key_photo == 'Y').sum())} rows {g.index.min()}-{g.index.max()}")
    for i, r in g.iterrows():
        c = json.loads(r.Caption)
        gist = c.get("<GIST>", "")
        me = c.get("<MAIN_ENTITY>", {})
        rest = c.get("<REST_ENTITY>", {})
        scene = c.get("<SCENE>", {})
        print(f"{'Y' if r.key_photo == 'Y' else '.'} {i:5d} {r.timestamp[11:19]} {r.Gap_from_prev:>5} {str(r.Labels)[:14]:14} {str(r.POI)[:18]:18} | {c.get('<TITLE>', '')[:38]:38} | {gist[:120]}")
