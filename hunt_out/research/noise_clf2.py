"""Noise classifier, properly out of fold: the text noise model (shipped recipe, fit_noise_model) is refit without the
held-out fold, and inner refits give the stacker's training rows OOF text scores too (nested)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
import solution_pipeline as sp  # noqa: E402
from train_models import fit_noise_model  # noqa: E402

F = pd.read_pickle(ROOT / "eval_out/choice/noise_feats.pkl")
albums = {p.stem: pd.read_csv(p, sep="\t") for p in sorted((ROOT / "train").glob("*.txt"))}
names = list(albums)
texts = {a: sp.key_photo_texts(df.Caption.tolist(), [sp._safe_str(v) for v in df.Labels.tolist()]) for a, df in albums.items()}
fold_of = {a: i // 8 for i, a in enumerate(names)}


def text_scores(train_albums, apply_albums):
    vec, clf = fit_noise_model([albums[a] for a in train_albums])[:2]
    return {a: clf.predict_proba(vec.transform(texts[a]))[:, 1] for a in apply_albums}


cols = [c for c in F.columns if c not in ("album", "fold", "noise", "pred_noise", "fam", "p_new", "pn")]
F["p2"] = np.nan
for f in range(5):
    tr_al = [a for a in names if fold_of[a] != f]; te_al = [a for a in names if fold_of[a] == f]
    pn = pd.Series(np.nan, index=F.index)
    for a, v in text_scores(tr_al, te_al).items():
        pn[F.album == a] = v
    for g in range(5):  # inner: training rows get scores from models that never saw them
        if g == f:
            continue
        inner_tr = [a for a in names if fold_of[a] not in (f, g)]; inner_ap = [a for a in names if fold_of[a] == g]
        for a, v in text_scores(inner_tr, inner_ap).items():
            pn[F.album == a] = v
    X = F[cols].assign(pn=pn)
    tr = F.fold != f
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, max_leaf_nodes=31, random_state=0).fit(X[tr], F.noise[tr])
    F.loc[~tr, "p2"] = m.predict_proba(X[~tr])[:, 1]
    F.loc[~tr, "pn_oof"] = pn[~tr]
    print("fold", f, flush=True)
for fm, g in F.groupby("fam"):
    out = [f"{fm:9} pipeline: missed {int((g.noise & ~g.pred_noise).sum())} false {int((~g.noise & g.pred_noise).sum())}"]
    for thr in [.4, .5, .6]:
        pr = g.p2 > thr
        out.append(f"style clf @{thr}: missed {int((g.noise & ~pr).sum())} false {int((~g.noise & pr).sum())}")
    pr = g.pn_oof > .7
    out.append(f"OOF text model @0.7: missed {int((g.noise & ~pr).sum())} false {int((~g.noise & pr).sum())}")
    print(" | ".join(out))
F.to_pickle(ROOT / "eval_out/choice/noise_feats2.pkl")
