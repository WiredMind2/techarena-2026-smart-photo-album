"""Lane B CV - stage-2 feature wave 2, paired measurement.

base = shipped two-stage key ranker (stage-2 HGB over the shipped 28-col
       matrix, exactly ``solution_pipeline._stage2_feature_matrix``)
ext  = same stage-2 refit per fold over base + 9 lane columns
       (``lane_b_features.append_lane_features``, wrapped into BOTH the
       stage-2 fit and the scoring path so train/serve match exactly)

Paired GroupKFold(5) over the 40 kit train albums (np.array_split, same
fold structure as src/stage2_cv.py).  Both arms share: shipped DEFAULTS,
OOF stage-1 scores from ``fit_stage2_model``'s inner GroupKFold(4), and the
shipped segmentation artifacts (boundary_model.pkl -- ranker-independent,
identical in both arms).

Adoption rule (written before measuring, per brief):
    adopt only if paired mean delta > 2 SE  AND  > +0.3 total.

Usage:  .venv/Scripts/python.exe -I src/lane_b_cv.py [--smoke]
        --smoke: 12 albums, plumbing/diagnostics only (numbers not usable).
"""

from __future__ import annotations

import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
import train_models as tm  # noqa: E402
from official_scorer import INPUT_COLUMNS, score_album  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model  # noqa: E402
from solution_pipeline import _parse_timestamps, resolve_columns  # noqa: E402
import lane_b_features as lbf  # noqa: E402

# Shipped stage-2 base column names (order as coded in
# solution_pipeline._stage2_feature_matrix); used for the importance table.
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

    Safe because ``fit_stage2_model`` runs its ``process_album`` calls while
    ``pipe.stage2_model is None`` on BOTH fit pipes: the output then depends
    only on the shared ``arts`` (segmentation is ranker-independent), so the
    base and extended fits would compute byte-identical frames.  The cache
    holds only fit-phase results and is never installed on scoring pipes
    (those have distinct fitted stage-2 models and must re-run for real).
    """
    orig = sp.SolutionPipeline.process_album  # unbound: no bound-method capture

    def memoized(album_df, _pipe=pipe, _cache=cache, _orig=orig):
        key = lbf.album_fingerprint(album_df, resolve_columns(album_df))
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
        tuple(sorted(lbf.album_fingerprint(df, resolve_columns(df)) for df in albums)),
        c, min_df, class_weight, context,
    )
    hit = _KEYRANK_CACHE.get(key)
    if hit is not None:
        return hit
    out = _KEYRANK_ORIG(albums, c=c, min_df=min_df, class_weight=class_weight,
                        context=context)
    _KEYRANK_CACHE[key] = out
    return out


def make_stage2_patch(info: dict):
    """Wrap ``SolutionPipeline._stage2_feature_matrix`` for the extended arm:
    shipped base matrix + 9 lane columns, same wrapper used at stage-2 fit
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
        return lbf.append_lane_features(base, ordered, cols, story_ids, info)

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


def main() -> int:
    smoke = "--smoke" in sys.argv
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    if smoke:
        albums = albums[:12]
    n = len(albums)
    print(f"lane_b_cv: {n} albums (smoke={smoke}); fold structure "
          f"np.array_split(np.arange(n), 5); both arms two_stage_keys=True",
          flush=True)

    saved = {k: sp.DEFAULTS[k] for k in ("two_stage_keys", "serve_flattened_type_text")}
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
            fps = [lbf.album_fingerprint(df, resolve_columns(df)) for df in train_albums]
            if len(set(fps)) != len(fps):
                raise RuntimeError("duplicate album fingerprints; fold map unsafe")
            inner = list(GroupKFold(4).split(list(range(len(train_albums))),
                                             groups=list(range(len(train_albums)))))
            fold_of_fp: dict[str, int] = {}
            for k, (_tr, te) in enumerate(inner):
                for local_i in te:
                    fold_of_fp[fps[local_i]] = k
            tables = lbf.build_rate_tables(train_albums, fold_of_fp)
            if smoke:
                g = tables["global"]
                n_buckets_cat = len(tables["all"]["cat"])
                n_buckets_expr = len(tables["all"]["expr"])
                print(f"  rate tables: global={g:.4f} cats={n_buckets_cat} "
                      f"expr_buckets={n_buckets_expr}", flush=True)

            arts = fit_artifacts(train_albums)

            # --- base arm: shipped stage-2, untouched -------------------
            # fit pipes share ONE process_album cache (identical fit-phase
            # inputs; see memoize_process_album) and the key-ranker cache.
            fit_cache: dict = {}
            _KEYRANK_CACHE.clear()
            pipe_fit_base = make_pipe(arts)
            memoize_process_album(pipe_fit_base, fit_cache)
            stage2_base = fit_stage2_model(train_albums, arts, pipe_fit_base)

            # --- extended arm: patched matrix, refit stage-2 ------------
            pipe_fit_ext = make_pipe(arts)
            memoize_process_album(pipe_fit_ext, fit_cache)
            info: dict = {"fold_of_fp": fold_of_fp, "tables": tables,
                          "pipe": pipe_fit_ext, "calls": 0}
            pipe_fit_ext._stage2_feature_matrix = make_stage2_patch(info)
            stage2_ext = fit_stage2_model(train_albums, arts, pipe_fit_ext)

            # --- scoring pipes: fresh, stage-2 model attached -----------
            pipe_base = make_pipe(arts)
            pipe_base.stage2_model = stage2_base
            pipe_ext = make_pipe(arts)
            info["pipe"] = pipe_ext  # patch must score with the SERVE pipe
            pipe_ext._stage2_feature_matrix = make_stage2_patch(info)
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
            assert ext_m.shape == (len(ordered0), base_w + lbf.N_LANE_FEATURES), \
                f"extended width {ext_m.shape} != {(base_w + lbf.N_LANE_FEATURES,)}"
            assert int(stage2_ext.n_features_in_) == base_w + lbf.N_LANE_FEATURES, \
                "fitted extended stage-2 width mismatch"
            if len(BASE_NAMES) != base_w:
                print(f"  [warn] BASE_NAMES ({len(BASE_NAMES)}) != base width "
                      f"{base_w}; importance table will use generic names",
                      flush=True)
            base_widths.append(base_w)
            ext_models.append(stage2_ext)

            # --- paired scoring on the held-out albums ------------------
            fold_hl = {"base": [], "ext": []}
            for i in test_idx:
                p, album = albums[i]
                stem = Path(p).stem
                pred = pipe_base.process_album(album[INPUT_COLUMNS].copy())
                s0 = score_album(pred, album)
                per_arm["base"][stem] = 100 * float(s0["total"])
                per_arm_hl["base"][stem] = 100 * float(s0["highlights"])
                fold_hl["base"].append(100 * float(s0["highlights"]))

                calls_before = info.get("calls", 0)
                pred = pipe_ext.process_album(album[INPUT_COLUMNS].copy())
                assert info.get("calls", 0) > calls_before, \
                    "extended stage-2 matrix not invoked during scoring"
                s1 = score_album(pred, album)
                per_arm["ext"][stem] = 100 * float(s1["total"])
                per_arm_hl["ext"][stem] = 100 * float(s1["highlights"])
                fold_hl["ext"].append(100 * float(s1["highlights"]))

            hl_fold_means["base"].append(float(np.mean(fold_hl["base"])))
            hl_fold_means["ext"].append(float(np.mean(fold_hl["ext"])))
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

    print("\n===== lane B paired results =====")
    print(f"albums scored: {len(stems)}  base mean total="
          f"{np.mean([per_arm['base'][s] for s in stems]):.2f}  "
          f"ext mean total={np.mean([per_arm['ext'][s] for s in stems]):.2f}")
    print(f"base mean highlights={np.mean([per_arm_hl['base'][s] for s in stems]):.2f}  "
          f"ext mean highlights={np.mean([per_arm_hl['ext'][s] for s in stems]):.2f}")
    print(f"paired total delta  = {mean:+.3f}  SE={se:.3f}  "
          f"t={mean / se if se > 0 else float('inf'):+.1f}  >2SE={mean > 2 * se}  >+0.3={mean > 0.3}")
    print(f"paired hl delta     = {hl_mean:+.3f}  SE={hl_se:.3f}")
    print(f"per-fold hl delta   = "
          f"{[round(b - a, 2) for a, b in zip(hl_fold_means['base'], hl_fold_means['ext'])]}")
    print(f"ADOPT" if adopt else "KEEP base (shipped stage-2)")

    # --- extended-model importances, averaged over folds -------------
    ok = [m for m in (hgb_importances(m) for m in ext_models) if m is not None]
    if ok:
        avg = np.mean(np.stack(ok), axis=0)
        names = (BASE_NAMES + lbf.LANE_NAMES if len(BASE_NAMES) == base_widths[0]
                 else [f"b{j:02d}" for j in range(base_widths[0])] + lbf.LANE_NAMES)
        order = np.argsort(-avg)
        print("\nextended stage-2 importances (mean over folds):")
        for j in order[:15]:
            tag = "LANE" if j >= base_widths[0] else "base"
            print(f"  {names[j]:<28s} {avg[j]:.4f}  [{tag}]")
        print("lane columns alone:")
        for k, name in enumerate(lbf.LANE_NAMES):
            print(f"  {name:<28s} {avg[base_widths[0] + k]:.4f}")
    else:
        print("\n(feature importances unavailable on this sklearn build)")

    if smoke:
        print("\n[smoke] paired numbers above are plumbing diagnostics only.")
    print(f"total wall time: {(time.time() - t_all) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
