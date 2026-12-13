"""How often are true stories interleaved (another story's rows inside a story's span), and what does a perfect
contiguous segmentation cost? Also how the OOF prediction handles those stories."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kit_dl"))
from local_score import segmentation

ref = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])
tot_st = tot_inter = 0
rows = []
for p in sorted((ROOT / "train").glob("*.txt")):
    df = pd.read_csv(p, sep="\t")
    t = df.story_id.astype(str).to_numpy()
    q = ref[ref.album == p.stem].set_index("event_id").loc[df.event_id].story_id.astype(str).to_numpy()
    ids = [s for s in pd.unique(t) if s != "Noise"]
    inter = 0
    for s in ids:
        idx = np.flatnonzero(t == s)
        span = t[idx.min():idx.max() + 1]
        others = set(span) - {s, "Noise"}
        if others:
            inter += 1
    # best contiguous approximation: assign every row to the story of its run, i.e. the oracle that cuts at every
    # switch (each interleaved piece becomes its own story) -> upper bound for a contiguous segmenter
    runs = np.where(t == "Noise", "Noise", pd.Series(t).ne(pd.Series(t).shift()).cumsum().astype(str).to_numpy())
    # merge consecutive runs of the same story ignoring noise
    nn = t != "Noise"
    lab = np.full(len(t), "Noise", dtype=object)
    cur = None; k = 0; last_story = None
    for i in range(len(t)):
        if not nn[i]:
            continue
        if t[i] != last_story:
            k += 1; last_story = t[i]
        lab[i] = f"r{k}"
    rows.append({"album": p.stem, "stories": len(ids), "interleaved": inter, "seg_contig_oracle": segmentation(t, lab.astype(str)),
                 "seg_oof": segmentation(t, q)})
    tot_st += len(ids); tot_inter += inter
R = pd.DataFrame(rows)
print("stories", tot_st, "interleaved (another story inside its span)", tot_inter)
print("albums with interleaving", int((R.interleaved > 0).sum()), "of", len(R))
print("mean seg: contiguous oracle", round(R.seg_contig_oracle.mean() * 100, 2), "OOF", round(R.seg_oof.mean() * 100, 2))
print(R[R.interleaved > 0].round(3).to_string(index=False))
