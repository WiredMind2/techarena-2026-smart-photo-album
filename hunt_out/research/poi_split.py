"""Split predicted stories whose photos ALTERNATE between two POIs (interleaved stories) into one story per POI.
Rule: >= 2 POIs each holding >= min_share of the story, and >= min_switch switches between them. OOF effect on the
official segmentation (and the rows whose story changes), per album."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kit_dl"))
from local_score import segmentation

ref = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])


def split(df, pred, min_share=.2, min_switch=3):
    out = pred.copy()
    for s in pd.unique(pred):
        if s == "Noise":
            continue
        m = np.flatnonzero(pred == s)
        poi = df.POI.astype(str).to_numpy()[m]
        vc = pd.Series(poi).value_counts(normalize=True)
        major = vc[vc >= min_share].index.tolist()
        if len(major) < 2:
            continue
        seq = [p for p in poi if p in major]
        switches = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        if switches < min_switch:
            continue
        for j, p in zip(m, poi):
            if p in major[1:]:
                out[j] = f"{s}__{major.index(p)}"
    return out


for ms, sw in [(.2, 3), (.2, 4), (.15, 3), (.25, 3), (.2, 6)]:
    tot_old = tot_new = 0; changed = []
    for p in sorted((ROOT / "train").glob("*.txt")):
        df = pd.read_csv(p, sep="\t")
        q = ref[ref.album == p.stem].set_index("event_id").loc[df.event_id].story_id.astype(str).to_numpy()
        t = df.story_id.astype(str).to_numpy()
        new = split(df, q, ms, sw)
        a, b = segmentation(t, q), segmentation(t, new)
        tot_old += a; tot_new += b
        if abs(a - b) > 1e-9:
            changed.append(f"{p.stem}:{(b - a) * 100:+.1f}")
    print(f"min_share {ms} min_switch {sw}: seg {tot_old / 40 * 100:.2f} -> {tot_new / 40 * 100:.2f} | changed: {' '.join(changed)}")
