"""Lane L0b — cheap engineered per-photo features, measured as stage-2 additions.

base = shipped two-stage key ranker (stage-2 HGB over the shipped 28-col
       matrix, exactly ``solution_pipeline._stage2_feature_matrix``)
ext  = same stage-2 refit per fold over base + 7 L0b columns
       (``append_l0b_features``, wrapped into BOTH the stage-2 fit and the
       scoring path so train/serve match exactly — the wrapper pattern from
       ``src/lane_b_cv.py``)

The 7 appended columns (order = L0B_NAMES):
  L0 tfidf_cos_story_centroid  TF-IDF cosine of the photo's flattened caption
                               (caption_feature_text, NO labels appended) to
                               its STORY centroid = mean of ALL story photos'
                               vectors incl. itself (m=1 -> cos 1.0).
  L1 tfidf_cos_prev            cosine to the PREVIOUS photo in the story
                               (time order); story-start -> 0.0.
  L2 tfidf_cos_next            cosine to the NEXT photo in the story;
                               story-end -> 0.0.
  L3 gist_novelty              number of GIST tokens of this photo not seen
                               in any EARLIER photo of the story.
  L4 title_modal_sim           set-cosine between the photo's GIST tokens and
                               the story's MODAL (most common) TITLE tokens:
                               |A&B| / sqrt(|A|*|B|); 0 if either empty.
  L5 burst_shot_idx            0-based index of the shot inside its title
                               BURST (maximal run of consecutive same-title
                               photos in the story's time order).
  L6 burst_pos_frac            the burst's position within the story:
                               burst_idx / n_bursts (brief-literal form).

TF-IDF vectorizer: the pipe's own ``key_vectorizer`` (TfidfVectorizer fit by
``fit_artifacts`` on the outer-train flattened key texts, L2-normalized rows)
— present identically on fit and serve pipes, so cosines are plain dots on
unit rows and train/serve semantics cannot drift.  No new vectorizer is fit
anywhere; there is no label path in any L0b column, hence no leakage beyond
what the shipped base already accepts (outer-fitted transform artifacts).

Noise rows (story_id == NOISE_ID) stay 0.0, matching the base matrix.

Paired GroupKFold(5) over the 40 kit train albums (np.array_split, same fold
structure as src/stage2_cv.py and src/lane_b_cv.py).  Both arms share: outer
``fit_artifacts``, OOF stage-1 scores from ``fit_stage2_model``'s inner
GroupKFold(4), and identical segmentation (ranker-independent).

Adoption rule (written before measuring, per brief):
    adopt only if paired mean delta > 2 SE  AND  > +0.3 total.

Usage:  .venv/Scripts/python.exe -I src/lane_l0b_features_cv.py [--smoke]
        --smoke: 12 albums, plumbing/diagnostics only (numbers not usable).
"""

from __future__ import annotations

import glob
import math
import sys
import time
from collections import Counter
from hashlib import md5
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
import train_models as tm  # noqa: E402
from official_scorer import INPUT_COLUMNS, score_album  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model  # noqa: E402
from solution_pipeline import (  # noqa: E402
    NOISE_ID,
    _caption_tokens,
    _parse_timestamps,
    caption_feature_text,
    parse_caption,
    resolve_columns,
)

N_L0B_FEATURES = 7
L0B_NAMES = [
    "tfidf_cos_story_centroid",
    "tfidf_cos_prev",
    "tfidf_cos_next",
    "gist_novelty",
    "title_modal_sim",
    "burst_shot_idx",
    "burst_pos_frac",
]

# Shipped stage-2 base column names (order as coded in
# solution_pipeline._stage2_feature_matrix); used for the redundancy table.
BASE_NAMES = [
    "s1_score", "s1_rank_norm", "s1_z", "s1_minus_max",
    "log_m", "k_pred", "k_frac", "rel_pos", "is_first", "is_last",
    "log_sec_from_start", "log_sec_to_end",
    "cluster_size", "rank_in_cluster", "is_first_in_cluster",
    "log_gap_prev", "log_gap_next", "poi_change", "title_change",
    "n_main_entities", "n_rest_entities", "n_humans",
    "gist_len", "labels_len", "noise_proba",
    "is_last_in_cluster", "n_delta_tokens", "delta_char_len",
]


def album_fingerprint(df: pd.DataFrame, cols: dict[str, str]) -> str:
    """Order-invariant album identity: md5 over the SORTED caption strings."""
    caps = sorted(str(v) for v in df[cols["caption"]].tolist())
    return md5("\x1e".join(caps).encode("utf-8")).hexdigest()


# ------------------------------------------------------------- L0b features --

def _l0b_columns(pipe, ordered: pd.DataFrame, cols: dict[str, str],
                 story_ids: np.ndarray) -> np.ndarray:
    """(n, N_L0B_FEATURES) block; order matches L0B_NAMES."""
    n = len(ordered)
    out = np.zeros((n, N_L0B_FEATURES), dtype=float)

    raw = ordered[cols["caption"]].tolist()
    texts = [caption_feature_text(c) for c in raw]
    vec = getattr(pipe, "key_vectorizer", None)
    X = vec.transform(texts) if vec is not None else None  # L2-normalized rows

    ts_ns, _valid = _parse_timestamps(ordered[cols["timestamp"]])
    caps = [parse_caption(c) if isinstance(c, str) else {} for c in raw]
    gist_tokens = [_caption_tokens(str(c.get("<GIST>", ""))) for c in caps]
    t_ids = [str(c.get("<TITLE>", "")) for c in caps]

    members: dict[str, list[int]] = {}
    for i, sid in enumerate(story_ids):
        if sid != NOISE_ID:
            members.setdefault(sid, []).append(i)

    for sid, positions in members.items():
        pos = sorted(positions, key=lambda j: int(ts_ns[j]))
        m = len(pos)

        # -- TF-IDF cosines (rows are unit vectors -> cosine = dot) -----
        if X is not None:
            Xs = X[pos]  # sparse (m, V)
            centroid = np.asarray(Xs.mean(axis=0)).ravel()
            cnorm = float(np.linalg.norm(centroid))
            if cnorm > 0.0:
                cos_cent = np.asarray(Xs @ centroid).ravel() / cnorm
            else:
                cos_cent = np.zeros(m)
            if m > 1:
                cos_prev = np.zeros(m)
                cos_prev[1:] = np.asarray(
                    Xs[1:].multiply(Xs[:-1]).sum(axis=1)).ravel()
                cos_next = np.zeros(m)
                cos_next[:-1] = np.asarray(
                    Xs[:-1].multiply(Xs[1:]).sum(axis=1)).ravel()
            else:
                cos_prev = np.zeros(m)
                cos_next = np.zeros(m)
            out[pos, 0] = cos_cent
            out[pos, 1] = cos_prev
            out[pos, 2] = cos_next

        # -- GIST novelty vs all earlier photos in the story ------------
        st_gists = [gist_tokens[j] for j in pos]
        seen: set = set()
        for r, j in enumerate(pos):
            g = st_gists[r]
            out[j, 3] = float(len(g - seen))
            seen |= g

        # -- GIST vs modal TITLE tokens (set cosine) --------------------
        st_titles = [t_ids[j] for j in pos]
        modal = Counter(st_titles).most_common(1)[0][0] if st_titles else ""
        modal_tok = _caption_tokens(modal)
        if modal_tok:
            for r, j in enumerate(pos):
                g = st_gists[r]
                denom = math.sqrt(len(g) * len(modal_tok))
                if denom > 0.0:
                    out[j, 4] = float(len(g & modal_tok)) / denom

        # -- burst structure --------------------------------------------
        bursts: list[list[int]] = []
        for r, t in enumerate(st_titles):
            if bursts and st_titles[bursts[-1][0]] == t:
                bursts[-1].append(r)
            else:
                bursts.append([r])
        n_bursts = len(bursts)
        for b_idx, b in enumerate(bursts):
            start = b[0]
            for r in b:
                out[pos[r], 5] = float(r - start)          # 0-based in burst
                out[pos[r], 6] = float(b_idx) / float(n_bursts)
    return out


def append_l0b_features(base_matrix, pipe, ordered: pd.DataFrame,
                        cols: dict[str, str],
                        story_ids: np.ndarray) -> np.ndarray:
    """Append the 7 L0b columns to the shipped stage-2 base matrix.

    NEVER raises and always returns base width + N_L0B_FEATURES: on any
    internal failure the whole block falls back to zeros with a loud stderr
    line, so train and serve dimensions can never drift apart silently
    (``solution_pipeline._stage2_scores`` swallows exceptions, which would
    otherwise silently drop stage-2 for stage-1).
    """
    base = np.asarray(base_matrix, dtype=float)
    n = len(ordered)
    base_w = base.shape[1]
    out = np.zeros((n, base_w + N_L0B_FEATURES), dtype=float)
    out[:, :base_w] = base
    try:
        lane = _l0b_columns(pipe, ordered, cols, story_ids)
        if lane.shape != (n, N_L0B_FEATURES):
            raise ValueError(f"L0b block shape {lane.shape} != {(n, N_L0B_FEATURES)}")
    except Exception as exc:
        print(f"[lane_l0b] L0b features failed ({exc!r}); zeros fallback",
              file=sys.stderr, flush=True)
        lane = np.zeros((n, N_L0B_FEATURES))
    out[:, base_w:] = np.nan_to_num(lane, nan=0.0, posinf=0.0, neginf=0.0)
    return out


# ------------------------------------------------- CV driver (lane_b pattern) --

def make_pipe(arts: dict):
    """Same construction as src/stage2_cv.py (fit_artifacts in memory)."""
    pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
    pipe.__dict__.update({
        "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
        "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
        "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
        "noise_model": arts["noise_model"], "prior_type": arts["prior"],
        "type_fallbacks_used": 0, "stage2_model": None,
    })
    return pipe


def memoize_process_album(pipe, cache: dict) -> None:
    """Fingerprint-keyed cache on ``pipe.process_album`` for the FIT phase.

    Safe because ``fit_stage2_model`` consumes ONLY ``pred["story_id"]``
    from its ``process_album`` calls, and story ids come from segmentation,
    which is ranker- and key-selection-independent (shared ``arts``).  With
    ``pipe.stage2_model is None`` the fit pipes load the shipped
    pipeline_data/stage2_model.pkl inside ``_stage2_scores``: the base arm's
    28-col matrix matches its width and the ext arm's 35-col patched matrix
    width-mismatches (caught -> stage-1 fallback), so the cached frames'
    key-selection columns differ between arms — but the consumed story ids
    are identical either way.  The cache holds only fit-phase results and is
    never installed on scoring pipes.
    """
    orig = sp.SolutionPipeline.process_album  # unbound: no bound-method capture

    def memoized(album_df, _pipe=pipe, _cache=cache, _orig=orig):
        key = album_fingerprint(album_df, resolve_columns(album_df))
        hit = _cache.get(key)
        if hit is not None:
            return hit.copy()
        res = _orig(_pipe, album_df)
        _cache[key] = res.copy()
        return res

    pipe.process_album = memoized


_KEYRANK_ORIG = tm.fit_key_ranker
_KEYRANK_CACHE: dict = {}


def _memo_fit_key_ranker(albums, c=4.0, min_df=2, class_weight="balanced",
                         context=False):
    """Cache for the inner OOF ranker fits inside ``fit_stage2_model``.

    Keys are the exact album sets (fingerprints) + hyperparameters, so only
    byte-identical recomputations are skipped (the extended arm's inner
    GroupKFold(4) sets equal the base arm's).  Runtime monkey-patch only --
    no file outside this lane's allowlist is touched; restored in ``finally``.
    """
    key = (
        tuple(sorted(album_fingerprint(df, resolve_columns(df)) for df in albums)),
        c, min_df, class_weight, context,
    )
    hit = _KEYRANK_CACHE.get(key)
    if hit is not None:
        return hit
    out = _KEYRANK_ORIG(albums, c=c, min_df=min_df, class_weight=class_weight,
                        context=context)
    _KEYRANK_CACHE[key] = out
    return out


def make_l0b_patch(info: dict):
    """Wrap ``SolutionPipeline._stage2_feature_matrix`` for the extended arm:
    shipped base matrix + 7 L0b columns, same wrapper used at stage-2 fit
    time (via ``fit_stage2_model``) and at scoring time (via
    ``process_album`` -> ``_stage2_scores``), so train/serve match exactly.
    Reads the pipe from ``info`` at call time (no late-binding traps)."""

    def patched(ordered, cols, story_ids, photo_scores):
        pipe = info["pipe"]
        base = sp.SolutionPipeline._stage2_feature_matrix(
            pipe, ordered, cols, story_ids, photo_scores
        )
        info["photo_scores"] = photo_scores
        info["calls"] = info.get("calls", 0) + 1
        ext = append_l0b_features(base, pipe, ordered, cols, story_ids)
        info["last_ext"] = ext
        return ext

    return patched


def hgb_importances(clf) -> np.ndarray | None:
    """Normalized feature importances: native attribute when present, else a
    gain/count-weighted split tally from the fitted tree predictors."""
    try:
        imp = np.asarray(clf.feature_importances_, dtype=float)
        if imp.size and np.isfinite(imp).all() and imp.sum() > 0:
            s = imp.sum()
            return imp / s
    except Exception:
        pass
    try:
        w = np.zeros(int(clf.n_features_in_), dtype=float)
        preds = []
        for item in getattr(clf, "_predictors", []):
            preds.extend(item if isinstance(item, (list, tuple)) else [item])
        for pred in preds:
            nodes = getattr(pred, "nodes", None)
            if nodes is None or len(nodes) == 0:
                continue
            names = nodes.dtype.names
            if names and "gain" in names:
                weight = np.asarray(nodes["gain"], dtype=float)
            elif names and "count" in names:
                weight = np.asarray(nodes["count"], dtype=float)
            else:
                weight = np.ones(len(nodes), dtype=float)
            weight = np.clip(weight, 0.0, None)
            for f, wgt in zip(np.asarray(nodes["feature_idx"], dtype=int), weight):
                w[f] += float(wgt)
        if w.sum() > 0:
            return w / w.sum()
    except Exception:
        return None
    return None


def block_stats(ext_matrix: np.ndarray, base_w: int, lane_names: list[str],
                base_names: list[str]) -> None:
    """Per-column distribution + max |corr| against the base columns.

    Both parts come from the SAME ext matrix (same rows), so the
    correlations are well-defined."""
    lane = ext_matrix[:, base_w:]
    print("\nL0b column stats (last serve call of fold 0):")
    for k, name in enumerate(lane_names):
        col = lane[:, k]
        nz = float(np.mean(np.abs(col) > 1e-12))
        print(f"  {name:<26s} mean={col.mean():+.4f} std={col.std():.4f} "
              f"min={col.min():+.4f} max={col.max():+.4f} nonzero={nz:.2f}")
    if ext_matrix.shape[0] >= 8:
        base_part = ext_matrix[:, :base_w]
        print("max |corr| vs a base column (redundancy check):")
        for k, name in enumerate(lane_names):
            col = lane[:, k]
            if col.std() < 1e-12:
                print(f"  {name:<26s} constant")
                continue
            best, best_j = 0.0, -1
            for j in range(base_w):
                bcol = base_part[:, j]
                if bcol.std() < 1e-12:
                    continue
                c = float(np.corrcoef(col, bcol)[0, 1])
                if abs(c) > abs(best):
                    best, best_j = c, j
            jname = base_names[best_j] if 0 <= best_j < len(base_names) else f"col{best_j}"
            print(f"  {name:<26s} r={best:+.3f} ({jname})")


def main() -> int:
    smoke = "--smoke" in sys.argv
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    if smoke:
        albums = albums[:12]
    n = len(albums)
    print(f"lane_l0b: {n} albums (smoke={smoke}); fold structure "
          f"np.array_split(np.arange(n), 5); both arms two_stage_keys=True",
          flush=True)
    print(f"solution_pipeline module: {sp.__file__}")
    print(f"DEFAULTS keys: {len(sp.DEFAULTS)}; two_stage_keys="
          f"{sp.DEFAULTS.get('two_stage_keys')!r} "
          f"serve_flattened_type_text={sp.DEFAULTS.get('serve_flattened_type_text')!r} "
          f"delta_text_features={sp.DEFAULTS.get('delta_text_features')!r}",
          flush=True)

    saved = {k: sp.DEFAULTS[k] for k in ("two_stage_keys",
                                         "serve_flattened_type_text")
             if k in sp.DEFAULTS}
    sp.DEFAULTS["serve_flattened_type_text"] = True  # correctness fix, both arms
    sp.DEFAULTS["two_stage_keys"] = True  # BOTH arms are the two-stage ranker

    per_arm: dict[str, dict[str, float]] = {"base": {}, "ext": {}}
    per_arm_hl: dict[str, dict[str, float]] = {"base": {}, "ext": {}}
    hl_fold_means = {"base": [], "ext": []}
    ext_models: list = []
    base_widths: list[int] = []
    t_all = time.time()

    tm.fit_key_ranker = _memo_fit_key_ranker  # runtime patch, restored below

    try:
        for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
            t0 = time.time()
            test_idx = [int(i) for i in test_idx]
            train_idx = [i for i in range(n) if i not in set(test_idx)]
            train_albums = [albums[i][1] for i in train_idx]

            # --- OOF prior plumbing (inner folds on outer-train ONLY) ---
            # (kept for symmetry with lane_b; L0b columns use no priors, but
            # the same inner fold map documents the train/serve split.)
            fps = [album_fingerprint(df, resolve_columns(df)) for df in train_albums]
            if len(set(fps)) != len(fps):
                raise RuntimeError("duplicate album fingerprints; fold map unsafe")

            arts = fit_artifacts(train_albums)

            # --- base arm: shipped stage-2, untouched -------------------
            fit_cache: dict = {}
            _KEYRANK_CACHE.clear()
            pipe_fit_base = make_pipe(arts)
            memoize_process_album(pipe_fit_base, fit_cache)
            stage2_base = fit_stage2_model(train_albums, arts, pipe_fit_base)

            # --- extended arm: patched matrix, refit stage-2 ------------
            pipe_fit_ext = make_pipe(arts)
            memoize_process_album(pipe_fit_ext, fit_cache)
            info: dict = {"pipe": pipe_fit_ext, "calls": 0}
            pipe_fit_ext._stage2_feature_matrix = make_l0b_patch(info)
            stage2_ext = fit_stage2_model(train_albums, arts, pipe_fit_ext)

            # --- scoring pipes: fresh, stage-2 model attached -----------
            pipe_base = make_pipe(arts)
            pipe_base.stage2_model = stage2_base
            pipe_ext = make_pipe(arts)
            info["pipe"] = pipe_ext  # patch must score with the SERVE pipe
            pipe_ext._stage2_feature_matrix = make_l0b_patch(info)
            pipe_ext.stage2_model = stage2_ext

            # Width parity + stage-2 engagement checks (a silent fallback to
            # stage-1 in _stage2_scores would fake a zero delta).
            cols0 = resolve_columns(train_albums[0])
            ts0, _v0 = _parse_timestamps(train_albums[0][cols0["timestamp"]])
            ord0 = np.argsort(ts0, kind="stable")
            ordered0 = train_albums[0].iloc[ord0].reset_index(drop=True)
            sid0 = np.array(["s0"] * len(ordered0), dtype=object)
            probe_scores = np.zeros(len(ordered0))
            base_m = sp.SolutionPipeline._stage2_feature_matrix(
                pipe_base, ordered0, cols0, sid0, probe_scores)
            base_w = int(base_m.shape[1])
            info["photo_scores"] = probe_scores
            ext_m = pipe_ext._stage2_feature_matrix(
                ordered0, cols0, sid0, probe_scores)
            assert ext_m.shape == (len(ordered0), base_w + N_L0B_FEATURES), \
                f"extended width {ext_m.shape} != {(base_w + N_L0B_FEATURES,)}"
            assert int(stage2_ext.n_features_in_) == base_w + N_L0B_FEATURES, \
                "fitted extended stage-2 width mismatch"
            if len(BASE_NAMES) != base_w:
                print(f"  [warn] BASE_NAMES ({len(BASE_NAMES)}) != base width "
                      f"{base_w}; base content may have changed under this "
                      f"lane — paired comparison stays internally consistent",
                      flush=True)
            base_widths.append(base_w)
            ext_models.append(stage2_ext)

            # --- paired scoring on the held-out albums ------------------
            fold_hl = {"base": [], "ext": []}
            for i in test_idx:
                p, album = albums[i]
                pred = pipe_base.process_album(album[INPUT_COLUMNS].copy())
                s0 = score_album(pred, album)
                per_arm["base"][Path(p).stem] = 100 * float(s0["total"])
                per_arm_hl["base"][Path(p).stem] = 100 * float(s0["highlights"])
                fold_hl["base"].append(100 * float(s0["highlights"]))

                calls_before = info.get("calls", 0)
                pred = pipe_ext.process_album(album[INPUT_COLUMNS].copy())
                assert info.get("calls", 0) > calls_before, \
                    "extended stage-2 matrix not invoked during scoring"
                s1 = score_album(pred, album)
                per_arm["ext"][Path(p).stem] = 100 * float(s1["total"])
                per_arm_hl["ext"][Path(p).stem] = 100 * float(s1["highlights"])
                fold_hl["ext"].append(100 * float(s1["highlights"]))

            hl_fold_means["base"].append(float(np.mean(fold_hl["base"])))
            hl_fold_means["ext"].append(float(np.mean(fold_hl["ext"])))
            if f == 0 and info.get("last_ext") is not None:
                block_stats(np.asarray(info["last_ext"], dtype=float),
                            base_w, L0B_NAMES, BASE_NAMES)
            print(f"fold {f}: {time.time() - t0:.0f}s  "
                  f"total base={np.mean([per_arm['base'][Path(albums[i][0]).stem] for i in test_idx]):.2f} "
                  f"ext={np.mean([per_arm['ext'][Path(albums[i][0]).stem] for i in test_idx]):.2f}  "
                  f"hl base={hl_fold_means['base'][-1]:.2f} "
                  f"ext={hl_fold_means['ext'][-1]:.2f}  "
                  f"(memoized frames: {len(fit_cache)}, patched calls: {info['calls']})",
                  flush=True)
    finally:
        sp.DEFAULTS.update(saved)
        tm.fit_key_ranker = _KEYRANK_ORIG

    stems = sorted(per_arm["base"])
    deltas = np.array([per_arm["ext"][s] - per_arm["base"][s] for s in stems])
    hl_deltas = np.array([per_arm_hl["ext"][s] - per_arm_hl["base"][s] for s in stems])
    mean = float(deltas.mean())
    se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
    hl_mean = float(hl_deltas.mean())
    hl_se = float(hl_deltas.std(ddof=1) / np.sqrt(len(hl_deltas)))
    adopt = mean > 2 * se and mean > 0.3

    print("\n===== lane L0b paired results =====")
    print(f"albums scored: {len(stems)}  base mean total="
          f"{np.mean([per_arm['base'][s] for s in stems]):.2f}  "
          f"ext mean total={np.mean([per_arm['ext'][s] for s in stems]):.2f}")
    print(f"base mean highlights={np.mean([per_arm_hl['base'][s] for s in stems]):.2f}  "
          f"ext mean highlights={np.mean([per_arm_hl['ext'][s] for s in stems]):.2f}")
    print(f"paired total delta  = {mean:+.3f}  SE={se:.3f}  "
          f"t={mean / se if se > 0 else float('inf'):+.1f}  "
          f">2SE={mean > 2 * se}  >+0.3={mean > 0.3}")
    print(f"paired hl delta     = {hl_mean:+.3f}  SE={hl_se:.3f}")
    print(f"per-fold hl delta   = "
          f"{[round(b - a, 2) for a, b in zip(hl_fold_means['base'], hl_fold_means['ext'])]}")
    print("ADOPT" if adopt else "KEEP base (shipped stage-2)")

    # --- extended-model importances, averaged over folds -------------
    ok = [m for m in (hgb_importances(m) for m in ext_models) if m is not None]
    if ok:
        avg = np.mean(np.stack(ok), axis=0)
        names = (BASE_NAMES + L0B_NAMES if len(BASE_NAMES) == base_widths[0]
                 else [f"b{j:02d}" for j in range(base_widths[0])] + L0B_NAMES)
        order = np.argsort(-avg)
        print("\nextended stage-2 importances (mean over folds):")
        for j in order[:15]:
            tag = "L0B" if j >= base_widths[0] else "base"
            print(f"  {names[j]:<28s} {avg[j]:.4f}  [{tag}]")
        print("L0b columns alone:")
        for k, name in enumerate(L0B_NAMES):
            print(f"  {name:<28s} {avg[base_widths[0] + k]:.4f}")
    else:
        print("\n(feature importances unavailable on this sklearn build)")

    if smoke:
        print("\n[smoke] paired numbers above are plumbing diagnostics only.")
    print(f"total wall time: {(time.time() - t_all) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
