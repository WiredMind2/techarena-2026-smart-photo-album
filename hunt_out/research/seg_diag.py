"""Where does OOF segmentation lose points? (review_ref predictions vs truth)"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kit_dl"))
from local_score import segmentation

ref = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])
out = []
loss = {"noise_in_story": 0, "story_as_noise": 0, "wrong_story": 0}
for p in sorted((ROOT / "train").glob("*.txt")):
    df = pd.read_csv(p, sep="\t")
    r = ref[ref.album == p.stem].set_index("event_id").loc[df.event_id]
    t = df.story_id.astype(str).to_numpy(); q = r.story_id.astype(str).to_numpy()
    s = segmentation(t, q)
    # oracle fixes, one at a time
    q1 = q.copy(); q1[(t == "Noise")] = "Noise"                          # perfect noise removal (keep pred stories)
    q2 = q.copy(); m = (q == "Noise") & (t != "Noise")                    # story rows wrongly called noise -> give them
    # assign to the predicted story that holds most of their true story
    for sid in np.unique(t[m]):
        cand = pd.Series(q[(t == sid) & (q != "Noise")]).value_counts()
        if len(cand):
            q2[m & (t == sid)] = cand.index[0]
    out.append({"album": p.stem, "seg": s, "fix_noise_in": segmentation(t, q1), "fix_story_as_noise": segmentation(t, q2),
                "n_true": len(np.unique(t[t != "Noise"])), "n_pred": len(np.unique(q[q != "Noise"])),
                "noise_rows": int((t == "Noise").sum()), "noise_in_story": int(((t == "Noise") & (q != "Noise")).sum()),
                "story_as_noise": int(((t != "Noise") & (q == "Noise")).sum())})
o = pd.DataFrame(out)
print((o[["seg", "fix_noise_in", "fix_story_as_noise"]].mean() * 100).round(2).to_dict())
print("story count diff:", (o.n_pred - o.n_true).value_counts().to_dict())
print("noise rows", o.noise_rows.sum(), "noise predicted inside stories", o.noise_in_story.sum(), "story rows predicted noise", o.story_as_noise.sum())
print(o.sort_values("seg").head(8).round(3).to_string())
