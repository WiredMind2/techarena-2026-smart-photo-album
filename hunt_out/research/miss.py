"""Show stories where the OOF re-ranker misses: candidates in rank order with truth and picks."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np
import pandas as pd
import train_rerank as tr

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
c["p"] = p
picked = tr.select(c, p, .45)
d["picked"] = picked
c["picked"] = d.picked.to_numpy()[c.idx]
c["album"] = c.sid.str.split("|").str[0]
c["title"] = d.title.to_numpy()[c.idx]
c["gist"] = d.gist.to_numpy()[c.idx]
c["true_story"] = d.true_story.to_numpy()[c.idx]
c["seq"] = d.groupby(["album", "pred_story"]).cumcount().to_numpy()[c.idx]
# a candidate row is a key-scene hit if its scene contains a true key anywhere
sk = d.groupby(d["pg"]).key.transform("any") if "pg" in d else None
album = sys.argv[1] if len(sys.argv) > 1 else "athens"
for sid, g in list(c[c.album == album].groupby("sid", sort=False))[:int(sys.argv[2]) if len(sys.argv) > 2 else 6]:
    g = g.sort_values("idx")
    n = int((d.album.eq(album) & d.pred_story.eq(sid.split("|")[1])).sum())
    print(f"\n### {sid} goal={g.goal.iloc[0]} n={n} type={d.pred_type[g.idx.iloc[0]]}")
    for r in g.itertuples():
        flag = ("K" if r.key else "-") + ("P" if r.picked else " ")
        print(f"{flag} {r.seq:3d} p={r.p:.2f} | {r.title[:34]:34} | {r.gist[:110]}")
