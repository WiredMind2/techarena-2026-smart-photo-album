"""Row-level noise classifier with caption-style features (OOF by album fold), compared with the pipeline's own
noise decisions (OOF review_ref). Features are available at serving time."""
from pathlib import Path
import json
import re
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import solution_pipeline as sp  # noqa: E402

ref = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv") for i in range(5)])
PFX = re.compile(r"^(Second shot|Tilted view|Close view|Wider view|Blurred view) of ")
TEMPLATE_GIST = re.compile(r"^(A close view of|A wide view of|A side view of|The camera (?:frames|looks (?:up|down) at)) <")
pipe = sp.SolutionPipeline()
rows = []
for j, p in enumerate(sorted((ROOT / "train").glob("*.txt"))):
    df = pd.read_csv(p, sep="\t")
    q = ref[ref.album == p.stem].set_index("event_id").loc[df.event_id]
    caps = df.Caption.map(json.loads)
    titles = caps.map(lambda c: c.get("<TITLE>", "")); gists = caps.map(lambda c: c.get("<GIST>", ""))
    # album style: share of rows whose title carries a variant prefix (templated albums ~ 0.37, plain ~ 0.02)
    pref = titles.map(lambda t: bool(PFX.match(t)))
    album_pref = pref.mean()
    # noise model probability from the shipped pipeline (same text recipe as serving)
    texts = sp.key_photo_texts(df.Caption.tolist(), [sp._safe_str(v) for v in df.Labels.tolist()])
    pn = pipe.noise_model.predict_proba(pipe.noise_vectorizer.transform(texts))[:, 1]
    me = caps.map(lambda c: next(iter((c.get("<MAIN_ENTITY>", {}) or {}).values()), {}))
    detail = me.map(lambda v: str(v.get("detail", "")) if isinstance(v, dict) else "")
    loc = caps.map(lambda c: str((c.get("<SCENE>", {}) or {}).get("location", "")))
    ent = gists.str.extract(r"<\w+?\d+>([^<]+)</", expand=False).fillna("").str.lower()
    poi = df.POI.astype(str)
    feat = pd.DataFrame({
        "pn": pn, "album_pref": album_pref, "pref": pref.astype(float),
        "pref_x_plain": (pref & (album_pref < .15)).astype(float),
        "detail_cap": detail.str.match(r"[A-Z]").astype(float),
        "detail_words": detail.str.split().str.len().fillna(0),
        "detail_in_ent": [float(len(dt) > 3 and dt.lower()[:12] in e) for dt, e in zip(detail, ent)],
        "gist_tag_start": gists.str.startswith("<").astype(float),
        "gist_template": gists.map(lambda g: bool(TEMPLATE_GIST.match(g))).astype(float),
        "loc_words": loc.str.split().str.len().fillna(0),
        "n_rest": caps.map(lambda c: len(c.get("<REST_ENTITY>", {}) or {})),
        "n_main": caps.map(lambda c: len(c.get("<MAIN_ENTITY>", {}) or {})),
        "title_words": titles.str.split().str.len(),
        "loc_same_prev": (loc == loc.shift()).astype(float), "loc_same_next": (loc == loc.shift(-1)).astype(float),
        "poi_same_prev": (poi == poi.shift()).astype(float), "poi_same_next": (poi == poi.shift(-1)).astype(float),
        "label": df.Labels.astype("category").cat.codes, "a_grammar": gists.str.contains(r">a [A-Z]").astype(float),
    })
    feat["album"] = p.stem; feat["fold"] = j // 8
    feat["noise"] = (df.story_id == "Noise").to_numpy()
    feat["pred_noise"] = (q.story_id.astype(str) == "Noise").to_numpy()
    rows.append(feat)
F = pd.concat(rows, ignore_index=True)
fam = pd.read_pickle(ROOT / "eval_out/choice/profile2.pkl").groupby("album").fam.first()
F["fam"] = F.album.map(fam)
cols = [c for c in F.columns if c not in ("album", "fold", "noise", "pred_noise", "fam")]
F["p_new"] = np.nan
for f in range(5):
    tr = F.fold != f
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, max_leaf_nodes=31, random_state=0).fit(F.loc[tr, cols], F.loc[tr, "noise"])
    F.loc[~tr, "p_new"] = m.predict_proba(F.loc[~tr, cols])[:, 1]
for fm, g in F.groupby("fam"):
    print(f"{fm:9} pipeline: missed {int((g.noise & ~g.pred_noise).sum())} false {int((~g.noise & g.pred_noise).sum())}", end=" | ")
    for thr in [.5]:
        pr = g.p_new > thr
        print(f"new clf @{thr}: missed {int((g.noise & ~pr).sum())} false {int((~g.noise & pr).sum())}", end=" | ")
    print(f"old noise model alone @0.7: missed {int((g.noise & (g.pn <= .7)).sum())} false {int((~g.noise & (g.pn > .7)).sum())}")
F.to_pickle(ROOT / "eval_out/choice/noise_feats.pkl")
