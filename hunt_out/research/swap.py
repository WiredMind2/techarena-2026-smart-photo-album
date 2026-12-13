"""Paired comparison inside stories: missed key candidates vs false-positive candidates of the OOF re-ranker."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np
import pandas as pd
import train_rerank as tr

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
picked = tr.select(c, p, .45)
c["picked"] = picked[c.idx]
c["p"] = p
X = np.stack(c._X.to_numpy())
names = ["r", "goal", "avail", "r_minus_goal", "r_frac", "avail_minus_goal", "score", "d0", "d1", "d2", "story_n", "pos_in_story",
         "rel_pos", "scene_len", "off_in_scene", "left_in_scene", "nscenes", "dt", "ndt", "sc_max", "sc_min", "sc_mean", "gap_in",
         "gap_out", "since_scene_start", "since_story_start", "span", "title_len", "gist_len", "tag_seen", "tag_freq", "templated"]
F = pd.DataFrame(X[:, :len(names)], columns=names)
F["fam"] = d.fam.to_numpy()[c.idx]; F["sid"] = c.sid.to_numpy(); F["key"] = c.key.to_numpy(); F["picked"] = c.picked.to_numpy()
F["p"] = p; F["tag"] = d.tag.to_numpy()[c.idx]; F["label"] = d.Labels.to_numpy()[c.idx]
F["miss"] = F.key & ~F.picked; F["fp"] = ~F.key & F.picked
for fam in ["plain", "template"]:
    g = F[F.fam == fam]
    pairs = []
    for s, h in g.groupby("sid"):
        for _, a in h[h.miss].iterrows():
            for _, b in h[h.fp].iterrows():
                pairs.append(a[names + ["p"]].astype(float) - b[names + ["p"]].astype(float))
    P = pd.DataFrame(pairs)
    print(f"\n== {fam}: {len(P)} miss-vs-FP pairs; share of pairs where the miss has the larger value")
    share = (P > 0).mean() + .5 * (P == 0).mean()
    print(share.sort_values().round(2).to_string())
    m = g[g.miss]; f = g[g.fp]
    print("tags miss:", m.tag.value_counts().head(6).to_dict(), "| fp:", f.tag.value_counts().head(6).to_dict())
