"""Lane C — stage-1 text upgrade: word + char n-gram TF-IDF union (lane_c).

Candidate: FeatureUnion([word 1-2 TF-IDF (sublinear, min_df=2),   # = shipped
                         char_wb 3-5 TF-IDF (min_df=2, sublinear, max_features=200000)])
          -> the same LogisticRegression (C=4, balanced, max_iter=2000, rs=0).

Measured on the SAME GroupKFold-by-album folds as stage2_cv/cv_official
(np.array_split(arange(40), 5)), official scorer, two-stage serving config
(two_stage_keys=True, serve_flattened_type_text=True in ALL arms — the
stage2_cv convention), so every delta is paired album-by-album:

  KEY   : stage-1 key ranker upgraded to the union everywhere it is fit
          (fit_artifacts AND fit_stage2_model's inner OOF via a temporary
          monkey-patch of train_models.fit_key_ranker — that module's
          functions resolve the name at call time, so no file is edited).
          Paired delta on TOTAL.  Adoption rule (written before measuring):
          mean delta > 2 SE AND > +0.3 total.
  TYPE  : pooled-story type classifier upgraded to the union.  Two arms:
            TYPE-PIN  — segmentation cosines stay on the base word
                        vectorizer (a runtime wrapper swaps the vectorizer
                        only inside solution_pipeline._predict_story_types),
                        so the delta isolates the type head.  PRIMARY.
            TYPE-NAIVE— union dropped into pipe.type_vectorizer, i.e. the
                        code-free artifact swap; the learned boundary
                        model's caption_cosine feature then also shifts.
                        Diagnostic (what a naive ship would do).
          Paired delta on story_type pp.  Rule: mean > 2 SE AND > +0.3 pp.

Sizes: union vectorizer + LR pickle lengths fitted on ALL 40 albums,
compared against the shipped pipeline_data/*.pkl (zip budget 50 MB).

No files are written; everything goes to stdout.
Usage:  .venv/Scripts/python.exe -I src/lane_c_char_cv.py [--probe]
"""

from __future__ import annotations

import glob
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402
import train_models  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model, resolve_labels  # noqa: E402
from train_models import _story_context_texts  # noqa: E402

ORIG_FIT_KEY_RANKER = train_models.fit_key_ranker


# ---------------------------------------------------------------- candidate --

def make_union_vec(word_min_df: int = 2) -> FeatureUnion:
    """Word arm == shipped hyperparameters exactly; char arm per the brief."""
    return FeatureUnion([
        ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=word_min_df)),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                              sublinear_tf=True, max_features=200000)),
    ])


def _key_texts_and_tags(albums: list[pd.DataFrame], context: bool = False):
    """Verbatim copy of the text/label building in train_models.fit_key_ranker."""
    texts: list[str] = []
    tags: list[int] = []
    for df in albums:
        cols = sp.resolve_columns(df)
        labels = resolve_labels(df)
        member = df[labels["story_id"]] != sp.NOISE_ID
        sub = df[member]
        ts_sub, _v = sp._parse_timestamps(sub[cols["timestamp"]])
        time_order = np.argsort(ts_sub, kind="stable")
        sub_sorted = sub.iloc[time_order].reset_index(drop=True)
        sub_labels = sub_sorted[cols["labels"]].tolist() if "labels" in cols else None
        sub_texts = sp.key_photo_texts(sub_sorted[cols["caption"]].tolist(), sub_labels)
        if context:
            sub_texts = _story_context_texts(sub_sorted, cols, sub_texts)
        texts.extend(sub_texts)
        tags.extend(1 if str(v) == "Y" else 0 for v in sub_sorted[labels["key_photo"]])
    return texts, tags


def fit_key_ranker_char(albums: list[pd.DataFrame], c: float = 4.0, min_df: int = 2,
                        class_weight: str | None = "balanced", context: bool = False):
    """Drop-in replacement for train_models.fit_key_ranker (same signature,
    same texts, same LR) — only the vectorizer becomes the word+char union."""
    texts, tags = _key_texts_and_tags(albums, context=context)
    if not any(tags) or len(set(tags)) < 2:
        raise ValueError("no positive key-photo labels; cannot fit ranker")
    vec = make_union_vec(word_min_df=min_df)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=2000, C=c, class_weight=class_weight, random_state=0)
    clf.fit(X, tags)
    return vec, clf


def _type_texts_and_labels(albums: list[pd.DataFrame]):
    """Verbatim copy of the pooling in train_models.fit_type_model."""
    pooled: list[str] = []
    labels_y: list[str] = []
    for df in albums:
        cols = sp.resolve_columns(df)
        labels = resolve_labels(df)
        tmp = df.reset_index(drop=True)
        for sid, grp in tmp.groupby(labels["story_id"], sort=False):
            if sid == sp.NOISE_ID:
                continue
            pooled.append(" ".join(sp.caption_feature_text(v) for v in grp[cols["caption"]]))
            labels_y.append(str(grp[labels["story_type"]].iloc[0]))
    return pooled, labels_y


def fit_type_model_char(albums: list[pd.DataFrame]):
    """Union variant of train_models.fit_type_model (same LR, no class_weight)."""
    pooled, labels_y = _type_texts_and_labels(albums)
    vec = make_union_vec()
    X = vec.fit_transform(pooled)
    clf = LogisticRegression(max_iter=2000, C=4.0, random_state=0)
    clf.fit(X, labels_y)
    prior = Counter(labels_y).most_common(1)[0][0]
    return vec, clf, prior


# ------------------------------------------------- type-head-only swap hook --

_ORIG_PST = sp._predict_story_types
_TYPE_OV: dict = {}  # armed ONLY around TYPE-PIN scoring passes


def _pst_wrapper(ordered, roots, story_ids, cols, type_vectorizer, type_model,
                 prior_type, type_photo_vectorizer=None, type_photo_model=None):
    if _TYPE_OV and type_vectorizer is _TYPE_OV["base_vec"]:
        type_vectorizer = _TYPE_OV["union_vec"]
        type_model = _TYPE_OV["union_clf"]
    return _ORIG_PST(ordered, roots, story_ids, cols, type_vectorizer, type_model,
                     prior_type, type_photo_vectorizer, type_photo_model)


sp._predict_story_types = _pst_wrapper


# ----------------------------------------------------------------- plumbing --

def make_pipe(arts: dict) -> sp.SolutionPipeline:
    pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
    pipe.__dict__.update({
        "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
        "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
        "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
        "noise_model": arts["noise_model"], "prior_type": arts["prior"],
        "type_fallbacks_used": 0, "stage2_model": None,
    })
    return pipe


def clone_pipe(pipe: sp.SolutionPipeline, stage2) -> sp.SolutionPipeline:
    p2 = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
    p2.__dict__.update(dict(pipe.__dict__))
    p2.stage2_model = stage2
    return p2


def score_pipe(pipe: sp.SolutionPipeline, album: pd.DataFrame) -> dict:
    pred = pipe.process_album(album[INPUT_COLUMNS].copy())
    s = score_album(pred, album)
    return {k: 100 * s[k] for k in ("total", "highlights", "story_type", "segmentation")}


# -------------------------------------------------------------------- probe --

def probe(paths: list[str]) -> int:
    """Fit the union once on 8 albums (ranker) and once (type) to calibrate
    runtime and inspect vocab/pickle sizes before the full run."""
    albums = [pd.read_csv(p, sep="\t") for p in paths]
    print(f"probe on {len(albums)} albums", flush=True)

    t0 = time.perf_counter()
    texts, tags = _key_texts_and_tags(albums)
    t_texts = time.perf_counter() - t0
    vec = make_union_vec()
    t0 = time.perf_counter()
    X = vec.fit_transform(texts)
    t_vec = time.perf_counter() - t0
    w_vocab = len(vec.transformer_list[0][1].vocabulary_)
    c_vocab = len(vec.transformer_list[1][1].vocabulary_)
    print(f"key: {len(texts)} texts in {t_texts:.1f}s; matrix {X.shape} nnz={X.nnz}")
    print(f"key vec fit {t_vec:.1f}s; word vocab={w_vocab} char vocab={c_vocab}")
    print(f"key vec pickle={len(pickle.dumps(vec)) / 1e6:.2f} MB")
    clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced", random_state=0)
    t0 = time.perf_counter()
    clf.fit(X, tags)
    print(f"key LR fit {time.perf_counter() - t0:.1f}s; "
          f"pickle={len(pickle.dumps(clf)) / 1e6:.2f} MB; n_iter={clf.n_iter_}")

    t0 = time.perf_counter()
    pooled, labels_y = _type_texts_and_labels(albums)
    vec_t = make_union_vec()
    X_t = vec_t.fit_transform(pooled)
    print(f"type: {len(pooled)} pooled stories, {len(set(labels_y))} classes; "
          f"matrix {X_t.shape} nnz={X_t.nnz}; texts+vec {time.perf_counter() - t0:.1f}s")
    print(f"type vec pickle={len(pickle.dumps(vec_t)) / 1e6:.2f} MB")
    return 0


# --------------------------------------------------------------------- full --

def paired_stats(base: dict, cand: dict, stems: list[str], metric: str):
    d = np.array([cand[s][metric] - base[s][metric] for s in stems])
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    return d, mean, se


def full(paths: list[str]) -> int:
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)
    arms = ("base", "key_char", "type_pin", "type_naive")
    results: dict[str, dict[str, dict]] = {a: {} for a in arms}
    fold_hl: list[dict] = []

    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        test_idx = list(test_idx)
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]

        t0 = time.perf_counter()
        arts = fit_artifacts(train_albums)
        pipe_base = make_pipe(arts)
        stage2_base = fit_stage2_model(train_albums, arts, pipe_base)
        pipe_base2 = clone_pipe(pipe_base, stage2_base)
        t_base = time.perf_counter() - t0

        t0 = time.perf_counter()
        train_models.fit_key_ranker = fit_key_ranker_char
        try:
            arts_c = fit_artifacts(train_albums)
            pipe_c = make_pipe(arts_c)
            stage2_c = fit_stage2_model(train_albums, arts_c, pipe_c)
            pipe_c2 = clone_pipe(pipe_c, stage2_c)
        finally:
            train_models.fit_key_ranker = ORIG_FIT_KEY_RANKER
        t_char = time.perf_counter() - t0

        t0 = time.perf_counter()
        vec_t, clf_t, prior_t = fit_type_model_char(train_albums)
        t_type = time.perf_counter() - t0

        # TYPE-NAIVE pipe: union dropped into type_vectorizer (seg cosines shift too).
        pipe_tn = clone_pipe(pipe_base, stage2_base)
        pipe_tn.type_vectorizer = vec_t
        pipe_tn.type_model = clf_t
        pipe_tn.prior_type = prior_t

        saved = {k: sp.DEFAULTS[k] for k in ("two_stage_keys", "serve_flattened_type_text")}
        sp.DEFAULTS["serve_flattened_type_text"] = True  # stage2_cv convention, both arms
        sp.DEFAULTS["two_stage_keys"] = True
        try:
            hl_base, hl_key = [], []
            for i in test_idx:
                p, album = albums[i]
                stem = Path(p).stem
                results["base"][stem] = score_pipe(pipe_base2, album)
                results["key_char"][stem] = score_pipe(pipe_c2, album)
                hl_base.append(results["base"][stem]["highlights"])
                hl_key.append(results["key_char"][stem]["highlights"])

                _TYPE_OV.update({"base_vec": arts["type_vectorizer"],
                                 "union_vec": vec_t, "union_clf": clf_t})
                try:  # segmentation math identical to base; only the type head swaps
                    results["type_pin"][stem] = score_pipe(pipe_base2, album)
                finally:
                    _TYPE_OV.clear()
                results["type_naive"][stem] = score_pipe(pipe_tn, album)
        finally:
            sp.DEFAULTS.update(saved)

        fold_hl.append({"base": float(np.mean(hl_base)), "key_char": float(np.mean(hl_key))})
        print(f"fold {f}: done (base fit {t_base:.0f}s, char fit {t_char:.0f}s, "
              f"type fit {t_type:.0f}s; fold hl base {fold_hl[-1]['base']:.2f} "
              f"char {fold_hl[-1]['key_char']:.2f})", flush=True)

    stems = sorted(results["base"])
    print(f"\n=== paired deltas over {len(stems)} albums "
          f"(two-stage serving config, official scorer) ===")

    d_key, m_key, se_key = paired_stats(results["base"], results["key_char"], stems, "total")
    _, m_key_hl, se_key_hl = paired_stats(results["base"], results["key_char"], stems, "highlights")
    base_total = float(np.mean([results["base"][s]["total"] for s in stems]))
    key_total = float(np.mean([results["key_char"][s]["total"] for s in stems]))
    base_hl = float(np.mean([results["base"][s]["highlights"] for s in stems]))
    key_hl = float(np.mean([results["key_char"][s]["highlights"] for s in stems]))
    key_ok = m_key > 2 * se_key and m_key > 0.3
    print(f"KEY  total: base {base_total:.2f} -> union {key_total:.2f}   "
          f"paired delta {m_key:+.3f} SE {se_key:.3f}  (>2SE: {m_key > 2 * se_key}, "
          f">+0.3: {m_key > 0.3})  -> {'ADOPT' if key_ok else 'KEEP base'}")
    print(f"KEY  highlights: base {base_hl:.2f} -> union {key_hl:.2f}   "
          f"paired delta {m_key_hl:+.3f} SE {se_key_hl:.3f}   "
          f"fold hl deltas: "
          f"{[round(fd['key_char'] - fd['base'], 2) for fd in fold_hl]}")

    d_tp, m_tp, se_tp = paired_stats(results["base"], results["type_pin"], stems, "story_type")
    base_cat = float(np.mean([results["base"][s]["story_type"] for s in stems]))
    pin_cat = float(np.mean([results["type_pin"][s]["story_type"] for s in stems]))
    type_ok = m_tp > 2 * se_tp and m_tp > 0.3
    print(f"TYPE-PIN cat: base {base_cat:.2f} -> union {pin_cat:.2f}   "
          f"paired delta {m_tp:+.3f}pp SE {se_tp:.3f}  (>2SE: {m_tp > 2 * se_tp}, "
          f">+0.3: {m_tp > 0.3})  -> {'ADOPT' if type_ok else 'KEEP base'}")

    d_tn, m_tn, se_tn = paired_stats(results["base"], results["type_naive"], stems, "story_type")
    _, m_tn_seg, se_tn_seg = paired_stats(results["base"], results["type_naive"], stems, "segmentation")
    _, m_tn_tot, se_tn_tot = paired_stats(results["base"], results["type_naive"], stems, "total")
    naive_cat = float(np.mean([results["type_naive"][s]["story_type"] for s in stems]))
    print(f"TYPE-NAIVE cat: {naive_cat:.2f}  paired delta {m_tn:+.3f}pp SE {se_tn:.3f}   "
          f"(seg delta {m_tn_seg:+.3f} SE {se_tn_seg:.3f}; "
          f"total delta {m_tn_tot:+.3f} SE {se_tn_tot:.3f})  [diagnostic]")

    print("\n=== SUMMARY ===")
    print(f"KEY   base_total={base_total:.2f} union_total={key_total:.2f} "
          f"delta={m_key:+.3f} SE={se_key:.3f} hl_delta={m_key_hl:+.3f} "
          f"adopt={'YES' if key_ok else 'NO'} (rule: >2SE and >+0.3 total)")
    print(f"TYPE  base_cat={base_cat:.2f} pin_cat={pin_cat:.2f} "
          f"delta={m_tp:+.3f}pp SE={se_tp:.3f} "
          f"adopt={'YES' if type_ok else 'NO'} (rule: >2SE and >+0.3pp)")
    print(f"TYPENAIVE cat_delta={m_tn:+.3f} seg_delta={m_tn_seg:+.3f} "
          f"total_delta={m_tn_tot:+.3f}")

    # ----------------------------------------------------------- zip budget --
    print("\n=== artifact sizes (fitted on ALL 40 albums) ===", flush=True)
    albums_all = [a for _p, a in albums]
    t0 = time.perf_counter()
    kvec, kclf = fit_key_ranker_char(albums_all)
    t_k = time.perf_counter() - t0
    t0 = time.perf_counter()
    vt, ct, _prior = fit_type_model_char(albums_all)
    t_t = time.perf_counter() - t0
    shipped = {}
    for name in ("key_vectorizer", "key_ranker", "type_vectorizer", "type_model"):
        p = ROOT / "pipeline_data" / f"{name}.pkl"
        shipped[name] = p.stat().st_size / 1e6 if p.is_file() else float("nan")
    new_key_vec = len(pickle.dumps(kvec)) / 1e6
    new_key_clf = len(pickle.dumps(kclf)) / 1e6
    new_type_vec = len(pickle.dumps(vt)) / 1e6
    new_type_clf = len(pickle.dumps(ct)) / 1e6
    print(f"key union vec {new_key_vec:.2f} MB (shipped word vec {shipped['key_vectorizer']:.2f}, "
          f"delta {new_key_vec - shipped['key_vectorizer']:+.2f}); fit {t_k:.0f}s; "
          f"word vocab {len(kvec.transformer_list[0][1].vocabulary_)}, "
          f"char vocab {len(kvec.transformer_list[1][1].vocabulary_)}")
    print(f"key union LR  {new_key_clf:.2f} MB (shipped {shipped['key_ranker']:.2f}, "
          f"delta {new_key_clf - shipped['key_ranker']:+.2f})")
    print(f"type union vec {new_type_vec:.2f} MB (shipped {shipped['type_vectorizer']:.2f}, "
          f"delta {new_type_vec - shipped['type_vectorizer']:+.2f}); fit {t_t:.0f}s; "
          f"word vocab {len(vt.transformer_list[0][1].vocabulary_)}, "
          f"char vocab {len(vt.transformer_list[1][1].vocabulary_)}")
    print(f"type union LR  {new_type_clf:.2f} MB (shipped {shipped['type_model']:.2f}, "
          f"delta {new_type_clf - shipped['type_model']:+.2f})")
    both = ((new_key_vec - shipped['key_vectorizer']) + (new_key_clf - shipped['key_ranker'])
            + (new_type_vec - shipped['type_vectorizer']) + (new_type_clf - shipped['type_model']))
    print(f"zip delta if BOTH adopted: {both:+.2f} MB on a 12.3 MB zip (limit 50 MB)")
    print("SIZES " + " ".join([
        f"key_vec={new_key_vec:.2f}", f"key_clf={new_key_clf:.2f}",
        f"type_vec={new_type_vec:.2f}", f"type_clf={new_type_clf:.2f}",
        f"both_delta={both:+.2f}MB"]))
    return 0


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    if not paths:
        print("no train albums found")
        return 1
    if "--probe" in sys.argv:
        return probe(paths[:8])
    return full(paths)


if __name__ == "__main__":
    raise SystemExit(main())
