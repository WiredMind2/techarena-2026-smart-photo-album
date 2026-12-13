"""End-to-end estimate of style-classifier noise corrections applied AFTER the pipeline's segmentation (OOF
review_ref stories/types + nested OOF noise probabilities p2 from noise_clf2.py). Official seg + cat + total-ish."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kit_dl"))
from local_score import segmentation  # noqa: E402

F = pd.read_pickle(ROOT / "eval_out/choice/noise_feats2.pkl")
ref = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])
albums = {p.stem: pd.read_csv(p, sep="\t") for p in sorted((ROOT / "train").glob("*.txt"))}


def run(t_hi, t_lo, fams=("plain", "template")):
    seg0 = seg1 = cat0 = cat1 = 0.0
    for a, df in albums.items():
        q = ref[ref.album == a].set_index("event_id").loc[df.event_id]
        sid = q.story_id.astype(str).to_numpy().copy(); typ = q.story_type.astype(str).to_numpy().copy()
        p2 = F.loc[F.album == a, "p2"].to_numpy(); fam = F.loc[F.album == a, "fam"].iloc[0]
        t_sid = df.story_id.astype(str).to_numpy(); t_typ = df.story_type.astype(str).to_numpy()
        seg0 += segmentation(t_sid, sid); cat0 += (typ == t_typ).mean()
        if fam in fams:
            add = (sid != "Noise") & (p2 > t_hi)
            sid[add] = "Noise"; typ[add] = "-"
            # fill holes: predicted Noise with low p2, neighbours (nearest non-noise on both sides) share a story
            nn = np.flatnonzero(sid != "Noise")
            for i in np.flatnonzero((q.story_id.astype(str).to_numpy() == "Noise") & (p2 < t_lo)):
                left = nn[nn < i]; right = nn[nn > i]
                if len(left) and len(right) and sid[left[-1]] == sid[right[0]]:
                    sid[i] = sid[left[-1]]; typ[i] = typ[left[-1]]
        seg1 += segmentation(t_sid, sid); cat1 += (typ == t_typ).mean()
    n = len(albums)
    return seg0 / n * 100, seg1 / n * 100, cat0 / n * 100, cat1 / n * 100


for t_hi, t_lo in [(.9, .02), (.8, .05), (.7, .05), (.6, .1), (.8, .0), (1.1, .05)]:
    s0, s1, c0, c1 = run(t_hi, t_lo)
    print(f"t_hi {t_hi} t_lo {t_lo}: seg {s0:.2f} -> {s1:.2f} ({s1 - s0:+.2f}) | cat {c0:.2f} -> {c1:.2f} ({c1 - c0:+.2f}) | total ~{0.3 * (s1 - s0 + c1 - c0):+.2f}")
