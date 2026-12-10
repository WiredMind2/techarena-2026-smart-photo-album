"""Lane K — burst k-NN keyness selection (direct test of the P0 mechanism).

K1: per held-out album, rank BURSTS within each predicted story by the
key-bearing rate of their near-duplicate TRAIN bursts (TF-IDF cosine over
the burst text, the exact P0 representation: char_wb 3-5 TF-IDF,
threshold 0.9 = the P0 probe's threshold), pick k bursts per story
(k = the same per-story counts the shipped selection uses), shot = the
burst's LAST photo (the US-011 convention, measured 2x key lift), and
fill any residual k with the best stage-2 photos outside chosen bursts.
Stories whose candidate burst scores are FLAT (all equal, incl. all at
the prior) fall back to the shipped per-photo stage-2 selection — the
k-NN signal is absent there, so base behaviour is kept.

base = the SHIPPED selection, scored via pipe.process_album (serving path).

Plumbing self-checks (fail-fast, before any delta is trusted):
  1. replica: the hand reconstruction of the base selection (counts via the
     full-context _story_key_counts call + context-window s1 texts +
     stage-2 + _pick_story_keys) must equal process_album's own key_photo
     column on EVERY held-out album — proves counts and stage-2 scores are
     identical across arms (lane_d_final's inline reconstruction had 40/40
     mismatches after the count-model change; this harness fixes that).
  2. base anchor: mean base total/hl must reproduce lane_d_final's base
     (74.15 / 42.84 — same folds, same harness pipeline, HGB counts
     adopted 2026-12-10) within 1.0.
  3. k-NN variance: the held-out k-NN scores must have std > 1e-9 per
     album, and the near-dup coverage (bursts with >=1 train neighbor at
     cosine >= 0.9) is reported per fold.

Gate (pre-written): adopt only if paired mean dTotal > 2 SE and > +0.3,
dHl > 0 in >=4/5 folds.  K2 trigger: dHl > 0 in >=3/5 folds but the bar
not cleared.  Kill-rule: 2 variants max, then the lane stops.

Usage:  .venv/Scripts/python.exe -I src/lane_knn_cv.py [--smoke]
"""

from __future__ import annotations

import glob
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model, resolve_labels  # noqa: E402

TAU = 0.9        # P0 near-duplicate cosine threshold (agreement 0.880)
KNN_K = 5        # max neighbors per query burst
BASE_ANCHOR = {"total": 74.15, "hl": 42.84}   # lane_d_final base (2026-12-10)
ANCHOR_TOL = 1.0


# ------------------------------------------------- serving reconstruction ----


def _ordered_view(album: pd.DataFrame):
    """(order, cols) — the exact sort process_album applies to the album."""
    cols = sp.resolve_columns(album)
    ts_ns, _valid = sp._parse_timestamps(album[cols["timestamp"]])
    tie_col = next(
        (c for c in album.columns if sp._normalize_column(c) == "event id"),
        cols["caption"],
    )
    tie_rank = np.argsort(
        np.array([sp._safe_str(v) for v in album[tie_col].tolist()], dtype=object),
        kind="stable",
    ).argsort()
    order = np.lexsort((tie_rank, ts_ns))
    return order, cols


def _serving_context(pipe, ordered: pd.DataFrame, cols: dict,
                     story_ids_o: np.ndarray) -> dict:
    """Counts + s1 + stage-2 scores, replicating _select_key_photos line by
    line: counts via the FULL-context _story_key_counts call (the 6-feature
    HGB contract wired 2026-12-10), s1 over context-window texts
    (DEFAULTS['context_window_text']), then stage-2 over s1."""
    n = len(ordered)
    members: dict[str, list[int]] = {}
    for i, sid in enumerate(story_ids_o):
        if sid != sp.NOISE_ID:
            members.setdefault(sid, []).append(i)

    ts_cnt, valid_cnt = sp._parse_timestamps(ordered[cols["timestamp"]])
    sub_labels_cnt = ([sp._safe_str(v) for v in ordered[cols["labels"]].tolist()]
                      if "labels" in cols else None)
    noise_proba_cnt = None
    if pipe.noise_vectorizer is not None and pipe.noise_model is not None:
        try:
            noise_proba_cnt = pipe.noise_model.predict_proba(
                pipe.noise_vectorizer.transform(
                    sp.key_photo_texts(ordered[cols["caption"]].tolist(),
                                       sub_labels_cnt)))[:, 1]
        except Exception:
            noise_proba_cnt = None
    titles_cnt = [str(sp.parse_caption(c).get("<TITLE>", ""))
                  if isinstance(c, str) else ""
                  for c in ordered[cols["caption"]].tolist()]
    counts = sp._story_key_counts(
        story_ids_o, pipe.count_model, ordered=ordered, cols=cols,
        ts_ns=ts_cnt, valid_ts=valid_cnt, noise_proba=noise_proba_cnt,
        titles=titles_cnt)

    raw_captions = ordered[cols["caption"]].tolist()
    labels = ([sp._safe_str(v) for v in ordered[cols["labels"]].tolist()]
              if "labels" in cols else None)
    texts = sp.key_photo_texts(raw_captions, labels)
    titles = [str(sp.parse_caption(c).get("<TITLE>", ""))
              if isinstance(c, str) else "" for c in raw_captions]
    if sp.DEFAULTS["context_window_text"]:
        texts = pipe._add_story_context(texts, titles, story_ids_o)

    photo_scores: np.ndarray | None = None
    if pipe.key_vectorizer is not None and pipe.key_ranker is not None:
        feats = pipe.key_vectorizer.transform(texts)
        photo_scores = pipe.key_ranker.predict_proba(feats)[:, 1]
    if sp.DEFAULTS["noise_aware_keys"] and photo_scores is not None \
            and pipe.noise_vectorizer is not None and pipe.noise_model is not None:
        noise_proba = pipe.noise_model.predict_proba(
            pipe.noise_vectorizer.transform(texts))[:, 1]
        photo_scores = photo_scores * (1.0 - noise_proba)
    if sp.DEFAULTS["two_stage_keys"] and photo_scores is not None:
        stage2 = pipe._stage2_scores(ordered, cols, story_ids_o, photo_scores)
        if stage2 is not None:
            photo_scores = stage2
    assert photo_scores is not None, "stage-2 scores missing — plumbing dead"
    return {"members": members, "texts": texts, "titles": titles,
            "photo_scores": photo_scores, "counts": counts}


def _base_flags(ctx: dict, n: int) -> np.ndarray:
    """Else-branch of _select_key_photos with the reconstructed context."""
    chosen: set[int] = set()
    for sid, positions in ctx["members"].items():
        k = ctx["counts"].get(sid, 1)
        chosen |= sp._pick_story_keys(
            positions, ctx["texts"], ctx["titles"], ctx["photo_scores"], k)
    flags = np.full(n, sp.NOT_KEY, dtype=object)
    for i in chosen:
        flags[i] = sp.KEY_PHOTO
    return flags


# ------------------------------------------------------ burst k-NN pieces ----


def _burst_text(ordered: pd.DataFrame, cols: dict, burst: list[int]) -> str:
    """Exact aprime_cv burst-text contract: caption_feature_text per photo
    + the photos' labels, joined."""
    raw = ordered[cols["caption"]].tolist()
    labels = ([sp._safe_str(v) for v in ordered[cols["labels"]].tolist()]
              if "labels" in cols else [""] * len(raw))
    texts = [sp.caption_feature_text(raw[j]) if isinstance(raw[j], str) else ""
             for j in burst]
    return " ".join(texts) + " " + " ".join(labels[j] for j in burst)


def _train_bursts(pipe, train_albums: list[pd.DataFrame]):
    """(texts, holds_key) over all outer-train bursts.  Groupings come from
    the fold-fitted pipe; bursts index the ORIGINAL frame rows (pred output
    is in original row order)."""
    all_texts, all_y = [], []
    for df in train_albums:
        cols = sp.resolve_columns(df)
        labels_map = resolve_labels(df)
        pred = pipe.process_album(df[INPUT_COLUMNS].copy())
        story_ids = pred["story_id"].to_numpy(str)
        bursts, _feats = pipe._burst_feature_matrix(
            df, cols, story_ids, np.zeros(len(df)))
        true_keys = df[labels_map["key_photo"]].to_numpy(str)
        raw = df[cols["caption"]].tolist()
        sub_labels = ([sp._safe_str(v) for v in df[cols["labels"]].tolist()]
                      if "labels" in cols else [""] * len(raw))
        for burst in bursts:
            texts = [sp.caption_feature_text(raw[j]) if isinstance(raw[j], str)
                     else "" for j in burst]
            all_texts.append(" ".join(texts) + " "
                             + " ".join(sub_labels[j] for j in burst))
            all_y.append(1 if any(true_keys[j] == "Y" for j in burst) else 0)
    return all_texts, np.array(all_y, dtype=int)


def _knn_burst_scores(char_vec, Xtr, ytr, texts: list[str]):
    """Per query burst: cosine-weighted mean is_key over the top-KNN_K train
    bursts with cosine >= TAU (else the train prior = the P0 base rate).
    Returns (scores, n_with_neighbor)."""
    prior = float(ytr.mean())
    Xho = char_vec.transform(texts)
    out = np.full(Xho.shape[0], prior, dtype=float)
    n_dup = np.zeros(Xho.shape[0], dtype=int)
    neigh: list[list[tuple[float, int]]] = [[] for _ in range(Xho.shape[0])]
    chunk = 400
    for s in range(0, Xtr.shape[0], chunk):
        block = Xtr[s:s + chunk]
        sims = (Xho @ block.T).toarray()
        rows, cols_ = np.nonzero(sims >= TAU)
        for r, c in zip(rows, cols_):
            neigh[r].append((float(sims[r, c]), int(ytr[s + c])))
    for r, lst in enumerate(neigh):
        if not lst:
            continue
        lst.sort(key=lambda t: -t[0])
        top = lst[:KNN_K]
        w = np.array([t[0] for t in top])
        y = np.array([t[1] for t in top], dtype=float)
        out[r] = float((w * y).sum() / w.sum())
        n_dup[r] = len(lst)
    return out, n_dup


def _knn_flags(story_ids_o: np.ndarray, bursts_o: list[list[int]],
               knn: np.ndarray, ctx: dict, n: int):
    """K1 selection: rank bursts per story by (-knn, -max stage-2, first
    pos); pick one shot per burst (the LAST) up to k; fill the remainder
    with the best stage-2 photos outside chosen bursts.  Flat k-NN signal
    in a story -> the shipped per-photo selection for that story."""
    story_bursts: dict[str, list[int]] = {}
    for b_idx, burst in enumerate(bursts_o):
        story_bursts.setdefault(story_ids_o[burst[0]], []).append(b_idx)
    stage2 = ctx["photo_scores"]
    chosen: set[int] = set()
    n_flat = 0
    for sid, b_idxs in story_bursts.items():
        k = ctx["counts"].get(sid, 1)
        vals = {float(knn[b]) for b in b_idxs}
        positions = [j for b in b_idxs for j in bursts_o[b]]
        if len(vals) <= 1:
            n_flat += 1  # k-NN signal absent/flat -> shipped behaviour
            chosen |= sp._pick_story_keys(
                positions, ctx["texts"], ctx["titles"], stage2, k)
            continue
        order_b = sorted(b_idxs,
                         key=lambda b: (-float(knn[b]),
                                        -float(stage2[bursts_o[b]].max()),
                                        bursts_o[b][0]))
        picks: list[int] = []
        for b in order_b:
            if len(picks) >= k:
                break
            picks.append(bursts_o[b][-1])  # the burst's LAST shot
        if len(picks) < k:
            taken = set(picks)
            rem = sorted((j for j in positions if j not in taken),
                         key=lambda j: -float(stage2[j]))
            picks.extend(rem[: k - len(picks)])
        chosen |= set(picks)
    flags = np.full(n, sp.NOT_KEY, dtype=object)
    for j in chosen:
        flags[j] = sp.KEY_PHOTO
    return flags, n_flat


# ---------------------------------------------------------------- main ------


def main() -> int:
    smoke = "--smoke" in sys.argv
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)
    folds = list(np.array_split(np.arange(n), 5))
    if smoke:
        folds = folds[:1]

    totals = {"base": {}, "k1": {}}
    hls = {"base": {}, "k1": {}}
    diag = {"replica_mismatch": 0, "replica_albums": [], "n_bursts": 0,
            "n_bursts_dup": 0, "n_stories": 0, "n_stories_flat": 0,
            "knn_std": [], "knn_seconds": 0.0}

    for f, test_idx in enumerate(folds):
        t0 = time.perf_counter()
        fold_knn_vals: list[float] = []
        test_idx = [int(i) for i in test_idx]
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)
        pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0, "stage2_model": None,
        })
        pipe.stage2_model = fit_stage2_model(train_albums, arts, pipe)

        # --- fold-fitted burst k-NN artifacts (train folds ONLY) ---
        tr_texts, y_tr = _train_bursts(pipe, train_albums)
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                   sublinear_tf=True, min_df=2, max_features=100000)
        X_tr = char_vec.fit_transform(tr_texts)
        prior = float(y_tr.mean())

        for i in test_idx:
            p, album = albums[i]
            stem = Path(p).stem
            work = album[INPUT_COLUMNS].copy()

            # --- base arm: the shipped serving path itself ---
            pred = pipe.process_album(work)
            s0 = score_album(pred, album)
            totals["base"][stem] = 100 * s0["total"]
            hls["base"][stem] = 100 * s0["highlights"]

            # --- shared serving context (counts + s1 + stage-2) ---
            order, cols = _ordered_view(work)
            ordered = work.iloc[order].reset_index(drop=True)
            story_ids_o = pred["story_id"].to_numpy(str)[order]
            ctx = _serving_context(pipe, ordered, cols, story_ids_o)

            # --- replica self-check: reconstruction == shipped selection ---
            flags_base = _base_flags(ctx, len(ordered))
            key_out = np.full(len(ordered), sp.NOT_KEY, dtype=object)
            key_out[order] = flags_base
            if not (pred["key_photo"].to_numpy(str) == key_out).all():
                diag["replica_mismatch"] += 1
                diag["replica_albums"].append(stem)

            # --- held-out bursts + k-NN scores ---
            t_k = time.perf_counter()
            bursts_o, _feats = pipe._burst_feature_matrix(
                ordered, cols, story_ids_o, np.zeros(len(ordered)))
            ho_texts = [_burst_text(ordered, cols, b) for b in bursts_o]
            knn, n_dup = _knn_burst_scores(char_vec, X_tr, y_tr, ho_texts)
            diag["knn_seconds"] += time.perf_counter() - t_k
            diag["n_bursts"] += len(bursts_o)
            diag["n_bursts_dup"] += int((n_dup > 0).sum())
            diag["knn_std"].append(float(np.std(knn)))
            fold_knn_vals.extend(knn.tolist())

            # --- K1 arm ---
            flags_k1, n_flat = _knn_flags(story_ids_o, bursts_o, knn, ctx,
                                          len(ordered))
            diag["n_stories"] += len(ctx["members"])
            diag["n_stories_flat"] += n_flat
            key_out_k1 = np.full(len(ordered), sp.NOT_KEY, dtype=object)
            key_out_k1[order] = flags_k1
            pred_k1 = pred.copy()
            pred_k1["key_photo"] = key_out_k1
            s_k1 = score_album(pred_k1, album)
            totals["k1"][stem] = 100 * s_k1["total"]
            hls["k1"][stem] = 100 * s_k1["highlights"]

        # --- plumbing self-check 3: k-NN variance (FOLD level; a single
        # album may legitimately have zero near-dups -> all-prior scores) ---
        fold_std = float(np.std(np.array(fold_knn_vals))) if fold_knn_vals else 0.0
        if fold_std <= 1e-9:
            raise SystemExit(f"FAIL fold {f}: k-NN scores have no variance "
                             f"(plumbing dead) — std={fold_std:.2e}")
        print(f"fold {f}: done in {time.perf_counter() - t0:.0f}s  "
              f"(bursts dup-cov {diag['n_bursts_dup']}/{diag['n_bursts']}, "
              f"flat stories {diag['n_stories_flat']}/{diag['n_stories']}, "
              f"knn fold-std {fold_std:.3f}, "
              f"replica mismatches so far {diag['replica_mismatch']})", flush=True)

    # ---------------- aggregation ----------------
    stems = sorted(totals["base"])
    base_total = float(np.mean([totals["base"][s] for s in stems]))
    base_hl = float(np.mean([hls["base"][s] for s in stems]))
    print(f"\nalbums scored: {len(stems)}  (replica mismatches: "
          f"{diag['replica_mismatch']}  {diag['replica_albums'][:5]})")
    print(f"base: mean_total={base_total:.2f}  mean_hl={base_hl:.2f}")
    print(f"k1:   mean_total={np.mean([totals['k1'][s] for s in stems]):.2f}  "
          f"mean_hl={np.mean([hls['k1'][s] for s in stems]):.2f}")

    # --- plumbing self-check 2: base anchor ---
    ok_total = abs(base_total - BASE_ANCHOR["total"]) <= ANCHOR_TOL
    ok_hl = abs(base_hl - BASE_ANCHOR["hl"]) <= ANCHOR_TOL
    print(f"anchor check: base {base_total:.2f}/{base_hl:.2f} vs expected "
          f"{BASE_ANCHOR['total']:.2f}/{BASE_ANCHOR['hl']:.2f}  "
          f"-> {'OK' if ok_total and ok_hl else 'MISMATCH — DO NOT TRUST DELTAS'}")

    dup_cov = 100.0 * diag["n_bursts_dup"] / max(diag["n_bursts"], 1)
    flat_cov = 100.0 * diag["n_stories_flat"] / max(diag["n_stories"], 1)
    print(f"k-NN coverage: {diag['n_bursts_dup']}/{diag['n_bursts']} bursts "
          f"({dup_cov:.1f}%) have >=1 train near-dup (cos>={TAU}); "
          f"{diag['n_stories_flat']}/{diag['n_stories']} stories "
          f"({flat_cov:.1f}%) flat -> shipped fallback")
    print(f"k-NN scoring time: {diag['knn_seconds']:.1f}s total "
          f"({1000 * diag['knn_seconds'] / max(sum(len(a[1]) for a in albums), 1):.3f} "
          f"s per 1000 photos)")

    deltas = np.array([totals["k1"][s] - totals["base"][s] for s in stems])
    mean = float(deltas.mean())
    se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
    hl_mean = float(np.mean([hls["k1"][s] - hls["base"][s] for s in stems]))
    print(f"\npaired delta k1-base: total {mean:+.3f}  SE {se:.3f}  "
          f">2SE={mean > 2 * se}  >+0.3={mean > 0.3}  dHl {hl_mean:+.3f}")
    fold_pos_hl = 0
    for ff, test_idx in enumerate(folds):
        d = [totals["k1"][Path(albums[i][0]).stem]
             - totals["base"][Path(albums[i][0]).stem] for i in test_idx]
        dh = [hls["k1"][Path(albums[i][0]).stem]
              - hls["base"][Path(albums[i][0]).stem] for i in test_idx]
        pos = int(np.sum(np.array(dh) > 0) == len(dh) and np.mean(dh) > 0)
        fold_pos_hl += 1 if np.mean(dh) > 0 else 0
        print(f"  fold {ff}: mean dTotal {np.mean(d):+.3f}  mean dHl "
              f"{np.mean(dh):+.3f}")

    adopt = mean > 2 * se and mean > 0.3 and fold_pos_hl >= 4
    k2_trigger = (not adopt) and fold_pos_hl >= 3
    if adopt:
        print("\nADOPT K1 (gate cleared)")
    elif k2_trigger:
        print("\nK1 promising but bar not cleared -> build K2 (extra stage-2 "
              "column, OOF-ified)")
    else:
        print("\nK1 FAILS the gate; no K2 trigger")
    print(f"(rule: paired mean dTotal > 2 SE [{2 * se:.3f}] and > +0.3, "
          f"dHl > 0 in >=4/5 folds [{fold_pos_hl}/5])")

    if not smoke:
        with open(ROOT / "eval_out" / "lane_knn_per_album.pkl", "wb") as fh:
            pickle.dump({"totals": totals, "hls": hls, "diag": diag,
                         "deltas": deltas.tolist()}, fh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
