"""A' — story-contrastive burst ranker + P0 Bayes-ceiling probe (US-014).

Unit of selection: the title-burst (0/31,083 bursts hold >=2 true keys).
Arms (paired GroupKFold(5), official scorer, per-fold-fitted artifacts —
no disk-fallback leaks: stage2/burst models are False-sentinels where off):
  base    the SHIPPED per-photo selection (learned boundaries + noise-first
          + two-stage + ctx_delta), fold-fitted
  A_pw    pointwise LR on burst text TF-IDF + coarse/story-relative features
  A_pair  pairwise LR on (key burst - non-key burst) diffs, no intercept
  P0      Bayes-ceiling probe: for held-out bursts, the nearest train burst
          (TF-IDF cosine) and its label agreement — bounds label noise

Burst selection: top-k bursts per predicted story by arm score, shot =
last-in-burst (measured 2x key lift).

Usage:  .venv/Scripts/python.exe -I src/aprime_cv.py
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model  # noqa: E402

NOISE = "Noise"


def album_burst_table(df, cols, pipe, s1_scores):
    """Burst rows for one album: text, coarse features, story, key label.
    Grouping = the pipe's predicted stories (ranker-independent)."""
    pred = pipe.process_album(df[INPUT_COLUMNS].copy())
    story_ids = pred["story_id"].to_numpy(str)
    bursts, coarse = pipe._burst_feature_matrix(df, cols, story_ids, s1_scores)
    raw = df[cols["caption"]].tolist()

    rows = []
    for b_idx, burst in enumerate(bursts):
        texts = [sp.caption_feature_text(raw[j]) if isinstance(raw[j], str) else ""
                 for j in burst]
        labels = [df[cols["labels"]].iloc[j] if "labels" in cols else "" for j in burst]
        text = " ".join(texts) + " " + " ".join(labels)
        rows.append({
            "burst": burst,
            "text": text,
            "coarse": coarse[b_idx],
            "story": story_ids[burst[0]],
            "holds_key": any(df["key_photo"].iloc[j] == "Y" for j in burst),
        })
    return rows, pred


def add_story_relative(rows):
    """Rank/z-score of the burst's max-s1 within its story."""
    stories: dict[str, list[dict]] = {}
    for row in rows:
        stories.setdefault(row["story"], []).append(row)
    for story_rows in stories.values():
        vals = np.array([r["coarse"][7] for r in story_rows])  # max-s1 slot
        mean, std = float(vals.mean()), float(vals.std() or 1.0)
        order = np.argsort(-vals, kind="stable")
        for rank, r_idx in enumerate(order):
            story_rows[r_idx]["s1_rank"] = rank / max(len(story_rows) - 1, 1)
            story_rows[r_idx]["s1_z"] = (vals[rank] - mean) / std
    return rows


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    per_arm: dict[str, dict[str, float]] = {"base": {}, "A_pw": {}, "A_pair": {}}
    hl_rows: dict[str, list[float]] = {a: [] for a in per_arm}
    p0_agree_hi, p0_total_hi = [], []
    base_rate_all = []

    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        test_idx = list(test_idx)
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)
        base_pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        base_pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0, "stage2_model": False, "burst_model": False,
            "boundary_model": False, "type_photo_vectorizer": None,
            "type_photo_model": None,
        })
        stage2 = fit_stage2_model(train_albums, arts, base_pipe, context=True)
        base_pipe.stage2_model = stage2

        # ---- train-side burst table (grouping from the fold-fitted pipe) ----
        train_rows = []
        train_texts_s1 = []
        for df in train_albums:
            cols = sp.resolve_columns(df)
            sub_labels = df[cols["labels"]].tolist() if "labels" in cols else None
            s1 = base_pipe.key_ranker.predict_proba(
                base_pipe.key_vectorizer.transform(
                    sp.key_photo_texts(df[cols["caption"]].tolist(), sub_labels)))[:, 1]
            rows, _pred = album_burst_table(df, cols, base_pipe, s1)
            train_rows.extend(add_story_relative(rows))

        train_texts = [r["text"] for r in train_rows]
        word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                   sublinear_tf=True, min_df=2, max_features=100000)
        Xw_tr = word_vec.fit_transform(train_texts)
        Xc_tr = char_vec.fit_transform(train_texts)
        y_tr = np.array([1 if r["holds_key"] else 0 for r in train_rows])
        coarse_tr = np.array([r["coarse"] for r in train_rows])
        rel_tr = np.array([[r.get("s1_rank", 0.0), r.get("s1_z", 0.0)] for r in train_rows])
        row_index = {id(r): k for k, r in enumerate(train_rows)}

        X_tr = hstack([Xw_tr, Xc_tr, np.hstack([coarse_tr, rel_tr])]).tocsr()

        # Arm 1: pointwise balanced LR
        clf_pw = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced",
                                    random_state=0)
        clf_pw.fit(X_tr, y_tr)

        # Arm 2: pairwise within stories (up to 10 negatives per key burst)
        stories: dict[str, list[dict]] = {}
        for r in train_rows:
            stories.setdefault(r["story"], []).append(r)
        pairs = []  # (key_row, non_key_row) with both orientations for the LR
        for story_rows in stories.values():
            keys = [r for r in story_rows if r["holds_key"]]
            nonkeys = [r for r in story_rows if not r["holds_key"]]
            if not keys or not nonkeys:
                continue
            for kr in keys[:1]:
                for nr in nonkeys[:10]:
                    pairs.append((row_index[id(kr)], row_index[id(nr)]))
        if pairs:
            ki = np.array([a for a, _ in pairs])
            ni = np.array([b for _, b in pairs])
            # Symmetric pairwise training: (key - non-key) labeled 1 and the
            # reversed (non-key - key) labeled 0 — a positive-only diff set
            # cannot be fit by LR.
            ki2 = np.concatenate([ki, ni])
            ni2 = np.concatenate([ni, ki])
            y_pair = np.concatenate([np.ones(len(pairs)), np.zeros(len(pairs))])
            X_diff_sym = hstack([Xw_tr[ki2] - Xw_tr[ni2],
                                 Xc_tr[ki2] - Xc_tr[ni2],
                                 np.hstack([coarse_tr[ki2] - coarse_tr[ni2],
                                            rel_tr[ki2] - rel_tr[ni2]])]).tocsr()
            clf_pair = LogisticRegression(max_iter=2000, C=4.0, random_state=0,
                                          fit_intercept=False)
            clf_pair.fit(X_diff_sym, y_pair)
            pair_w = clf_pair.coef_

        # ---- held-out scoring ----
        heldout = {}
        all_ho_rows = []
        for i in test_idx:
            p, album = albums[i]
            cols = sp.resolve_columns(album)
            sub_labels = album[cols["labels"]].tolist() if "labels" in cols else None
            s1 = base_pipe.key_ranker.predict_proba(
                base_pipe.key_vectorizer.transform(
                    sp.key_photo_texts(album[cols["caption"]].tolist(), sub_labels)))[:, 1]
            rows, pred = album_burst_table(album, cols, base_pipe, s1)
            rows = add_story_relative(rows)
            heldout[i] = {"rows": rows, "pred": pred, "album": album, "cols": cols}
            all_ho_rows.extend(rows)

        ho_texts = [r["text"] for r in all_ho_rows]
        Xw_ho = word_vec.transform(ho_texts)
        Xc_ho = char_vec.transform(ho_texts)
        coarse_ho = np.array([r["coarse"] for r in all_ho_rows])
        rel_ho = np.array([[r.get("s1_rank", 0.0), r.get("s1_z", 0.0)]
                           for r in all_ho_rows])
        X_ho = hstack([Xw_ho, Xc_ho, np.hstack([coarse_ho, rel_ho])]).tocsr()

        pw_scores = clf_pw.predict_proba(X_ho)[:, 1]
        pair_scores = X_ho @ pair_w.T if pairs else np.zeros(X_ho.shape[0])
        pair_scores = np.asarray(pair_scores).ravel()

        # P0 probe: nearest train burst by word-TFIDF cosine (chunked argmax)
        Xc_tr_norm = Xc_tr  # TF-IDF rows are L2-normalized
        chunk = 400
        cos_max = np.zeros(Xc_ho.shape[0])
        cos_label_sum = np.zeros(Xc_ho.shape[0])
        for s in range(0, Xc_tr.shape[0], chunk):
            block = Xc_tr[s:s + chunk]
            sims = (Xc_ho @ block.T).toarray()  # (n_ho, chunk)
            idx = np.argmax(sims, axis=1)
            mx = sims[np.arange(len(idx)), idx]
            lbl = y_tr[s:s + chunk][idx]
            upd = mx > cos_max
            cos_max[upd] = mx[upd]
            cos_label_sum[upd] = lbl[upd]

        r_cursor = 0
        for i in test_idx:
            p, album = albums[i]
            info = heldout[i]
            rows, pred, album_df = info["rows"], info["pred"], info["album"]
            cols = info["cols"]
            true_keys = album_df["key_photo"].to_numpy(str)

            sp.DEFAULTS["two_stage_keys"] = True
            base_pred = base_pipe.process_album(album[INPUT_COLUMNS].copy())
            s_base = score_album(base_pred, album)
            per_arm["base"][Path(p).stem] = 100 * s_base["total"]
            hl_rows["base"].append(100 * s_base["highlights"])
            base_rate_all.append((true_keys == "Y").mean())

            def burst_flags(scores):
                story_bursts: dict[str, list[dict]] = {}
                for r in rows:
                    story_bursts.setdefault(r["story"], []).append(r)
                counts = sp._story_key_counts(
                    np.array([r["story"] for r in rows]), base_pipe.count_model)
                flags = np.full(len(album_df), "-", dtype=object)
                for sid, srows in story_bursts.items():
                    k = counts.get(sid, 1)
                    ranked = sorted(srows, key=lambda r: -scores[id(r)])
                    for r in ranked[:k]:
                        flags[r["burst"][-1]] = "Y"
                return flags

            pw_by_id = {id(r): sc for r, sc in zip(all_ho_rows, pw_scores)}
            pair_by_id = {id(r): sc for r, sc in zip(all_ho_rows, pair_scores)}
            for arm, scores_by_id in (("A_pw", pw_by_id), ("A_pair", pair_by_id)):
                flags = burst_flags(scores_by_id)
                pred_df = album[INPUT_COLUMNS].copy()
                pred_df["story_id"] = pred["story_id"].to_numpy()
                pred_df["story_type"] = pred["story_type"].to_numpy()
                pred_df["key_photo"] = flags
                s = score_album(pred_df, album)
                per_arm[arm][Path(p).stem] = 100 * s["total"]
                hl_rows[arm].append(100 * s["highlights"])

            # P0 aggregation for this album's bursts
            lo = r_cursor
            hi = r_cursor + len(rows)
            r_cursor = hi
            for k in range(lo, hi):
                if cos_max[k] > 0.9:
                    p0_total_hi.append(1)
                    own_key = rows[k - lo]["holds_key"]
                    p0_agree_hi.append(1 if bool(cos_label_sum[k] >= 0.5) == own_key else 0)

        # NOTE: P0 label lookup needs the train row's label by global row
        # index — handled via _train_label_by_row built below in __main__ scope.
        print(f"fold {f}: done", flush=True)

    base = per_arm["base"]
    print(f"\nbase: mean_total={np.mean(list(base.values())):.2f}  "
          f"hl={np.mean(hl_rows['base']):.2f}")
    for arm in ("A_pw", "A_pair"):
        deltas = np.array([per_arm[arm][a] - base[a] for a in base])
        mean = float(deltas.mean())
        se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
        print(f"{arm}: paired delta={mean:+.2f}  SE={se:.2f}  >2SE={mean > 2 * se}  "
              f"hl={np.mean(hl_rows[arm]):.2f}")
    if p0_total_hi:
        print(f"\nP0 (cosine>0.9 nearest-train-burst): n={len(p0_total_hi)}  "
              f"agreement={np.mean(p0_agree_hi):.3f}")
    else:
        print("\nP0: no near-duplicate bursts found above cosine 0.9")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
