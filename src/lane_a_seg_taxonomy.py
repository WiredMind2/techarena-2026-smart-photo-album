"""D5 segmentation error taxonomy (diagnostic only — no pipeline changes).

Runs the ADOPTED segmentation config (learned boundary HGB @ threshold 0.5 +
noise-first marking + min_story_size 4) on held-out GroupKFold(5) folds with
the exact ``boundary_cv`` plumbing, then classifies every remaining
segmentation error per held-out album:

  true stories  matched (IoU >= .5) / split (>=2 preds covering >30% each) /
                merged (one pred covers >=2 true stories >30% each) /
                missed (no pred overlap >10%) / partial (residual)
  predicted     fake (mostly TRUE-Noise photos) / mixed (true + TRUE-Noise)
  merges        which consecutive-pair boundary failed to break, with the
                pair-feature values (gap seconds, POI change, distance km,
                caption cosine) + the model probability at that pair
  cost          per-bucket share of the segmentation score: task formula for
                merges/splits/missed, exact counterfactual rescoring for
                fakes/mixed, failed-link cuts, and precision/full-oracle
                noise marking

The script also re-implements the serving segmentation path (chain pairs over
the non-marked subsequence + union-find + min_story_size + noise marking) and
asserts it reproduces ``process_album``'s story_ids exactly, so the recorded
pair features ARE the decisions the shipped pipeline made.

Usage:  .venv/Scripts/python.exe -I src/lane_a_seg_taxonomy.py
"""

from __future__ import annotations

import glob
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts, fit_boundary_model  # noqa: E402

NOISE = sp.NOISE_ID
THRESH = 0.5  # adopted boundary_threshold
MIN_STORY = 4  # adopted min_story_size


# ------------------------------------------------------------- replica ----


def ordered_view(album: pd.DataFrame):
    """Verbatim replica of process_album's time ordering."""
    cols = sp.resolve_columns(album)
    ts_ns, valid = sp._parse_timestamps(album[cols["timestamp"]])
    tie_col = next(
        (c for c in album.columns if sp._normalize_column(c) == "event id"),
        cols["caption"],
    )
    tie_rank = np.argsort(
        np.array([sp._safe_str(v) for v in album[tie_col].tolist()], dtype=object),
        kind="stable",
    ).argsort()
    order = np.lexsort((tie_rank, ts_ns))
    ordered = album.iloc[order].reset_index(drop=True)
    return cols, ts_ns, valid, order, ordered


def pre_marked_mask(pipe, ordered: pd.DataFrame, cols: dict) -> np.ndarray:
    """Noise-first marking (US-006): P(noise) >= noise_threshold, verbatim."""
    raw_texts = ordered[cols["caption"]].tolist()
    sub_labels = ([sp._safe_str(v) for v in ordered[cols["labels"]].tolist()]
                  if "labels" in cols else None)
    proba = pipe.noise_model.predict_proba(
        pipe.noise_vectorizer.transform(sp.key_photo_texts(raw_texts, sub_labels))
    )[:, 1]
    return proba >= float(sp.DEFAULTS["noise_threshold"])


def chain_and_features(ordered, cols, ts_ordered, valid_ordered, keep_mask,
                       caption_vectorizer):
    """Verbatim replica of _segment_learned's eligible chain + 9 features.

    ``keep_mask`` marks the rows the chain may use (serving: NOT noise-marked
    and valid ts).  Returns (eligible pairs, feature matrix, per-pair dicts)."""
    n = len(ordered)
    eligible = []
    last_kept = None
    for i in range(n):
        if not keep_mask[i]:
            continue
        if last_kept is not None:
            eligible.append((last_kept, i))
        last_kept = i
    if not eligible:
        return [], np.zeros((0, 9)), []

    raw = ordered[cols["caption"]].tolist()
    texts = [sp.caption_feature_text(c) for c in raw]
    vecs = caption_vectorizer.transform(texts)

    city = ordered[cols["city"]].astype("object").to_numpy() if "city" in cols else None
    poi = ordered[cols["poi"]].astype("object").to_numpy() if "poi" in cols else None
    aoi = ordered[cols["aoi"]].astype("object").to_numpy() if "aoi" in cols else None
    poicat = ordered[cols["poi_cat"]].astype("object").to_numpy() if "poi_cat" in cols else None
    district = ordered[cols["district"]].astype("object").to_numpy() if "district" in cols else None
    labels_col = ordered[cols["labels"]].astype("object").to_numpy() if "labels" in cols else None
    lat = (pd.to_numeric(ordered[cols["lat"]], errors="coerce").to_numpy(dtype=float)
           if "lat" in cols else None)
    lon = (pd.to_numeric(ordered[cols["lon"]], errors="coerce").to_numpy(dtype=float)
           if "lon" in cols else None)

    rows, extras = [], []
    for i_prev, i in eligible:
        gap = (ts_ordered[i] - ts_ordered[i_prev]) / 1e9
        poi_ch = float(isinstance(poi[i_prev], str) and isinstance(poi[i], str)
                       and poi[i_prev] != poi[i]) if poi is not None else 0.0
        aoi_ch = float(isinstance(aoi[i_prev], str) and isinstance(aoi[i], str)
                       and aoi[i_prev] != aoi[i]) if aoi is not None else 0.0
        poicat_ch = float(isinstance(poicat[i_prev], str) and isinstance(poicat[i], str)
                          and poicat[i_prev] != poicat[i]) if poicat is not None else 0.0
        dist_ch = float(isinstance(district[i_prev], str) and isinstance(district[i], str)
                        and district[i_prev] != district[i]) if district is not None else 0.0
        city_ch = float(isinstance(city[i_prev], str) and isinstance(city[i], str)
                        and city[i_prev] != city[i]) if city is not None else 0.0
        lab_ch = float(isinstance(labels_col[i_prev], str) and isinstance(labels_col[i], str)
                       and labels_col[i_prev] != labels_col[i]) if labels_col is not None else 0.0
        d_km = 0.0
        if lat is not None:
            d_km = sp._haversine_km(lat[i_prev:i_prev + 1], lon[i_prev:i_prev + 1],
                                    lat[i:i + 1], lon[i:i + 1])[0]
            d_km = d_km if np.isfinite(d_km) else 0.0
        cos = float(vecs[i_prev].multiply(vecs[i]).sum())
        rows.append([
            math.log1p(max(gap, 0.0)),
            poi_ch, aoi_ch, poicat_ch, dist_ch, city_ch, lab_ch,
            math.log1p(max(d_km, 0.0)),
            cos,
        ])
        extras.append({"u": i_prev, "v": i, "gap_s": max(gap, 0.0), "d_km": max(d_km, 0.0),
                       "cos": cos, "poi_ch": poi_ch, "aoi_ch": aoi_ch,
                       "poicat_ch": poicat_ch, "dist_ch": dist_ch,
                       "city_ch": city_ch, "lab_ch": lab_ch})
    return eligible, np.array(rows, dtype=float), extras


def seg_from_chain(pipe, ordered, cols, ts_ns, valid, order, keep_mask,
                   post_mask, true_ordered=None, cut_differing=False):
    """Segment a mask variant: chain over ``keep_mask`` rows, link with the
    boundary model @ THRESH (optionally forcing off every linked pair whose
    two sides carry different TRUE story ids — needs ``true_ordered``), then
    assign ids and mark rows where ``post_mask`` is False as Noise.

    Returns (story ids in ORIGINAL row order, eligible, linked, proba, extras).
    """
    ts_ordered = ts_ns[order]
    valid_ordered = valid[order]
    eligible, feats, extras = chain_and_features(
        ordered, cols, ts_ordered, valid_ordered, keep_mask, pipe.type_vectorizer)
    uf = sp._UnionFind(len(ordered))
    linked = np.zeros(len(eligible), dtype=bool)
    proba = np.zeros(len(eligible))
    if len(eligible):
        proba = pipe.boundary_model.predict_proba(feats)[:, 1]
        for k, (pr, (u, v)) in enumerate(zip(proba, eligible)):
            if pr >= THRESH:
                if cut_differing and true_ordered is not None \
                        and true_ordered[u] != NOISE and true_ordered[v] != NOISE \
                        and true_ordered[u] != true_ordered[v]:
                    continue  # a perfect boundary model would never link these
                uf.union(u, v)
                linked[k] = True
    roots = np.array([uf.find(i) for i in range(len(ordered))], dtype=np.int64)
    story = sp._assign_story_ids(roots, ts_ordered, valid_ordered, MIN_STORY)
    story = np.where(post_mask, story, NOISE)
    out = np.empty(len(ordered), dtype=object)
    out[order] = story
    return out, eligible, linked, proba, extras


# ----------------------------------------------------------- reporting ----


def summarize(recs, name, out):
    if not recs:
        out(f"  {name}: none")
        return
    g = np.array([r["gap_s"] for r in recs])
    km = np.array([r["d_km"] for r in recs])
    cs = np.array([r["cos"] for r in recs])
    pb = np.array([r["proba"] for r in recs])
    mb = np.array([r["marked_between"] for r in recs])
    out(f"  {name} (n={len(recs)})")
    out(f"    gap_s : med={np.median(g):8.1f}  p25={np.quantile(g, .25):8.1f}  p75={np.quantile(g, .75):8.1f}")
    out(f"    km    : med={np.median(km):8.2f}  p25={np.quantile(km, .25):8.2f}  p75={np.quantile(km, .75):8.2f}")
    out(f"    cosine: med={np.median(cs):8.3f}  p25={np.quantile(cs, .25):8.3f}  p75={np.quantile(cs, .75):8.3f}")
    out(f"    proba : med={np.median(pb):8.3f}  min={pb.min():8.3f}  max={pb.max():8.3f}")
    for flag in ("poi_ch", "city_ch", "dist_ch", "poicat_ch", "aoi_ch", "lab_ch"):
        rate = float(np.mean([r[flag] for r in recs]))
        out(f"    {flag:9s} rate = {rate:.3f}")
    out(f"    chain pair skips >=1 noise-marked row: {int((mb > 0).sum())}/{len(recs)}")


# ---------------------------------------------------------------- main ----


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    sp.DEFAULTS.update({"learned_boundaries": True, "noise_first": True,
                        "boundary_threshold": THRESH})

    true_buckets = Counter()
    pred_buckets = Counter()
    per_album_rows = []
    merge_events = []
    failed_links = []       # linked chain pairs across two different TRUE stories
    broken_bounds = []      # unlinked chain pairs across two TRUE stories
    within_links = []       # linked chain pairs inside one TRUE story
    within_broken = []      # unlinked chain pairs inside one TRUE story
    noise_cross_links = []  # linked pairs with TRUE-Noise on one side
    seg_scores, tot_scores = [], []
    n_mismatch = 0
    marked_conf = Counter()

    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        test_idx = list(test_idx)
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)
        boundary = fit_boundary_model(train_albums, arts["type_vectorizer"])
        pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0, "stage2_model": None, "burst_model": None,
            "boundary_model": boundary,
        })
        for i in test_idx:
            path, album = albums[i]
            stem = Path(path).stem
            pred = pipe.process_album(album[INPUT_COLUMNS].copy())
            s = score_album(pred, album)
            seg = 100 * s["segmentation"]
            seg_scores.append(seg)
            tot_scores.append(100 * s["total"])

            cols, ts_ns, valid, order, ordered = ordered_view(album)
            pre_marked = pre_marked_mask(pipe, ordered, cols)
            valid_ordered = valid[order]
            true_ids = album["story_id"].to_numpy(str)
            tn_orig = true_ids == NOISE
            tn_ordered = tn_orig[order]
            true_ordered = true_ids[order]

            # ---- served-path replica (assert below pins it) ----
            story_o, eligible, linked, bproba, extras = seg_from_chain(
                pipe, ordered, cols, ts_ns, valid, order,
                keep_mask=(~pre_marked) & valid_ordered,
                post_mask=~pre_marked)
            pred_ids = pred["story_id"].to_numpy(object)
            bad = [k for k in range(len(album))
                   if str(story_o[k]) != str(pred_ids[k])]
            if bad:
                n_mismatch += 1
                raise AssertionError(f"{stem}: replica mismatch at rows {bad[:5]}")

            # ---- photo-level sets (original row positions) ----
            true_sets = {t: set(np.flatnonzero(true_ids == t))
                         for t in np.unique(true_ids) if t != NOISE}
            pred_sets = {p: set(np.flatnonzero(pred_ids == p))
                         for p in np.unique(pred_ids) if p != NOISE}
            true_noise_rows = set(np.flatnonzero(tn_orig))
            NT, NP = len(true_sets), len(pred_sets)
            denom = max(NT, NP, 1)

            # noise-marking confusion (photo level)
            pre_orig = np.empty(len(album), dtype=bool)
            pre_orig[order] = pre_marked
            fp_rows = set(np.flatnonzero(pre_orig & ~tn_orig))
            fn_rows = set(np.flatnonzero(~pre_orig & tn_orig))
            for orig in range(len(album)):
                tn = tn_orig[orig]
                pm = bool(pre_orig[orig])
                marked_conf["TP" if tn and pm else "FP" if pm else "FN" if tn else "TN"] += 1

            # interleaved true stories (positions in time order not contiguous)
            pos_of = {int(orig): k for k, orig in enumerate(order)}
            pos_range = {}
            for t, tset in true_sets.items():
                ps = sorted(pos_of[r] for r in tset)
                pos_range[t] = (ps[0], ps[-1])
            n_interleaved = sum(1 for t, tset in true_sets.items()
                                if pos_range[t][1] - pos_range[t][0] + 1 != len(tset))

            # ---- true-story buckets ----
            cov_trues_per_pred = {
                p: [t for t, ts in true_sets.items()
                    if len(pred_sets[p] & ts) / len(ts) > 0.30]
                for p in pred_sets}
            split_gain = missed_gain = 0.0
            for t, tset in true_sets.items():
                ious = {p: len(tset & pset) / len(tset | pset) for p, pset in pred_sets.items()
                        if tset & pset}
                covers = {p: len(tset & pset) / len(tset) for p, pset in pred_sets.items()
                          if tset & pset}
                best_iou = max(ious.values()) if ious else 0.0
                split_parts = [p for p, c in covers.items() if c > 0.30]
                merged_into = [p for p in split_parts if len(cov_trues_per_pred[p]) >= 2]
                if best_iou >= 0.5:
                    bucket = "matched"
                elif len(split_parts) >= 2:
                    bucket = "split"
                    split_gain += (1 - best_iou) / denom
                elif merged_into:
                    bucket = "merged"
                elif not covers or max(covers.values()) <= 0.10:
                    bucket = "missed"
                    missed_gain += 1.0 / denom
                else:
                    bucket = "partial"
                true_buckets[bucket] += 1

            # ---- predicted-story buckets + merge events ----
            fake_map, mixed_map = {}, {}
            album_fakes = album_mixed = 0
            for p, pset in pred_sets.items():
                noise_n = len(pset & true_noise_rows)
                true_n = len(pset) - noise_n
                if noise_n > true_n:
                    bucket = "fake"
                    album_fakes += 1
                    for r in pset:
                        fake_map[r] = NOISE
                elif noise_n > 0:
                    bucket = "mixed"
                    album_mixed += 1
                    for r in pset & true_noise_rows:
                        mixed_map[r] = NOISE
                else:
                    bucket = "clean"
                pred_buckets[bucket] += 1
                if len(cov_trues_per_pred[p]) >= 2:
                    order_trues = sorted(cov_trues_per_pred[p],
                                         key=lambda t: min(true_sets[t]))
                    merge_events.append({
                        "album": stem, "pred": p, "size": len(pset),
                        "noise_n": noise_n, "true_n": true_n,
                        "trues": [(t, len(true_sets[t]),
                                   len(pset & true_sets[t]) / len(true_sets[t]))
                                  for t in order_trues],
                        "bucket": bucket,
                    })

            # ---- stray fragments: a pred story whose photos belong mostly to
            # a TRUE story already matched elsewhere (over-segmentation residue
            # below the 30% split threshold).  Counterfactual: fold the
            # fragment into the matched pred story. ----
            best_pred_of_true = {}
            for t, tset in true_sets.items():
                ious_t = {p: len(tset & pset) / len(tset | pset)
                          for p, pset in pred_sets.items() if tset & pset}
                if ious_t and max(ious_t.values()) >= 0.5:
                    best_pred_of_true[t] = max(ious_t, key=ious_t.get)
            stray_map = {}
            album_stray = 0
            for p, pset in pred_sets.items():
                shares = {t: len(pset & ts) / len(pset)
                          for t, ts in true_sets.items() if pset & ts}
                if not shares:
                    continue
                dom = max(shares, key=shares.get)
                if shares[dom] >= 0.5 and best_pred_of_true.get(dom) \
                        and best_pred_of_true[dom] != p:
                    album_stray += 1
                    target = best_pred_of_true[dom]
                    for r in pset:
                        stray_map[r] = target
            pred_buckets["stray"] += album_stray

            # ---- chain-pair classes ----
            story_by_pos = {k: story_o[order[k]] for k in range(len(ordered))}
            for k, ex in enumerate(extras):
                u, v = ex["u"], ex["v"]
                tu, tv = true_ordered[u], true_ordered[v]
                inter = (tu != NOISE and tv != NOISE
                         and pos_range[tu][0] <= pos_range[tv][1]
                         and pos_range[tv][0] <= pos_range[tu][1])
                rec = {**ex, "proba": float(bproba[k]), "tu": tu, "tv": tv,
                       "marked_between": int(pre_marked[u + 1:v].sum()),
                       "album": stem, "pu": str(story_by_pos[u]), "interleaved": inter}
                if tu == NOISE or tv == NOISE:
                    if linked[k]:
                        noise_cross_links.append(rec)
                elif tu == tv:
                    (within_links if linked[k] else within_broken).append(rec)
                else:
                    if linked[k]:
                        failed_links.append(rec)
                    else:
                        broken_bounds.append(rec)

            # ---- counterfactual rescoring ----
            def rescore(mapping):
                if not mapping:
                    return seg
                p2 = pred.copy()
                col = p2["story_id"].to_numpy(object).copy()
                for r, new in mapping.items():
                    col[r] = new
                p2["story_id"] = col
                return 100 * score_album(p2, album)["segmentation"]

            cf_fakes = rescore(fake_map)
            cf_mixed = rescore(mixed_map)
            cf_stray = rescore(stray_map)

            # cut the failed true-true links on the ACTUAL chain
            n_cut = sum(1 for k, ex in enumerate(extras)
                        if linked[k] and true_ordered[ex["u"]] != NOISE
                        and true_ordered[ex["v"]] != NOISE
                        and true_ordered[ex["u"]] != true_ordered[ex["v"]])
            ids_cut, _, _, _, _ = seg_from_chain(
                pipe, ordered, cols, ts_ns, valid, order,
                keep_mask=(~pre_marked) & valid_ordered,
                post_mask=~pre_marked, true_ordered=true_ordered,
                cut_differing=True)
            p3 = pred.copy()
            p3["story_id"] = ids_cut
            cf_cut = 100 * score_album(p3, album)["segmentation"]

            # precision-oracle noise marking: mark ONLY true-noise photos
            # (FP photos rejoin the chain; FN true-noise photos stay out)
            mark_prec = pre_marked & tn_ordered
            ids_fp0, _, _, _, _ = seg_from_chain(
                pipe, ordered, cols, ts_ns, valid, order,
                keep_mask=(~mark_prec) & valid_ordered,
                post_mask=~mark_prec)
            p4 = pred.copy()
            p4["story_id"] = ids_fp0
            cf_fp0 = 100 * score_album(p4, album)["segmentation"]

            # full-oracle noise marking: mark exactly the TRUE-noise photos
            ids_or, _, _, _, _ = seg_from_chain(
                pipe, ordered, cols, ts_ns, valid, order,
                keep_mask=(~tn_ordered) & valid_ordered,
                post_mask=~tn_ordered)
            p5 = pred.copy()
            p5["story_id"] = ids_or
            cf_oracle = 100 * score_album(p5, album)["segmentation"]

            # combined: full-oracle noise AND a boundary model that never
            # links across two different true stories
            ids_both, _, _, _, _ = seg_from_chain(
                pipe, ordered, cols, ts_ns, valid, order,
                keep_mask=(~tn_ordered) & valid_ordered,
                post_mask=~tn_ordered, true_ordered=true_ordered,
                cut_differing=True)
            p6 = pred.copy()
            p6["story_id"] = ids_both
            cf_both = 100 * score_album(p6, album)["segmentation"]

            merge_formula = 100 * sum(
                (1 - max((len(pred_sets[m["pred"]] & true_sets[t]) /
                          len(pred_sets[m["pred"]] | true_sets[t]))
                         for t, _sz, _c in m["trues"])) / denom
                for m in merge_events if m["album"] == stem)

            per_album_rows.append({
                "album": stem, "seg": seg, "NT": NT, "NP": NP,
                "n_failed": n_cut, "fp": len(fp_rows), "fn": len(fn_rows),
                "n_interleaved": n_interleaved,
                "fakes": album_fakes, "mixed": album_mixed, "stray": album_stray,
                "cf_fakes": cf_fakes - seg, "cf_mixed": cf_mixed - seg,
                "cf_stray": cf_stray - seg,
                "cf_cut": cf_cut - seg, "cf_fp0": cf_fp0 - seg,
                "cf_oracle": cf_oracle - seg, "cf_both": cf_both - seg,
                "merge_formula": merge_formula,
                "split_formula": 100 * split_gain, "missed_formula": 100 * missed_gain,
            })
        print(f"fold {f}: done", flush=True)

    # ----------------------------------------------------------- report --
    L = []

    def P(s=""):
        print(s, flush=True)
        L.append(s)

    P("=" * 78)
    P("D5 SEGMENTATION ERROR TAXONOMY — adopted config (learned boundaries @0.5,")
    P("noise-first @0.70, min_story_size 4) on held-out folds (boundary_cv plumbing)")
    P("=" * 78)
    P(f"reproduction: mean seg = {np.mean(seg_scores):.2f}  (reference 96.23)")
    P(f"              mean total = {np.mean(tot_scores):.2f}   over {len(seg_scores)} albums")
    P(f"replica check: story_ids mismatches = {n_mismatch} (must be 0)")
    P()
    P("--- noise-first marking (photo level) ---")
    tot = sum(marked_conf.values())
    for k in ("TP", "FP", "FN", "TN"):
        P(f"  {k}: {marked_conf[k]:5d}  ({100 * marked_conf[k] / tot:.1f}%)")
    P(f"  precision vs TRUE-Noise = "
      f"{marked_conf['TP'] / max(1, marked_conf['TP'] + marked_conf['FP']):.3f}"
      f"  recall = "
      f"{marked_conf['TP'] / max(1, marked_conf['TP'] + marked_conf['FN']):.3f}")
    P()

    P("--- TRUE-story buckets (per true story) ---")
    for b in ("matched", "split", "merged", "missed", "partial"):
        P(f"  {b:8s}: {true_buckets[b]:4d}")
    P()

    P("--- PREDICTED-story buckets (per predicted story) ---")
    for b in ("clean", "fake", "mixed", "stray"):
        P(f"  {b:8s}: {pred_buckets[b]:4d}")
    P("  (stray = fragment of a true story already matched elsewhere;")
    P("   a story may be both mixed and stray — buckets overlap)")
    P()

    P("--- MERGE events (one predicted story covering >=2 true stories >30% each) ---")
    P(f"  total merge events: {len(merge_events)}")
    for m in merge_events:
        ts_txt = ", ".join(f"{t}(n={sz},cov={c:.2f})" for t, sz, c in m["trues"])
        P(f"  {m['album']:12s} pred={m['pred']:>4s} size={m['size']:3d} "
          f"(true={m['true_n']}, truenoise={m['noise_n']}) [{m['bucket']}] :: {ts_txt}")
    P()

    P("--- Boundary contrast (consecutive-pair chain, TRUE-true pairs) ---")
    summarize(failed_links, "FAILED boundaries (linked across true stories)", P)
    summarize(broken_bounds, "BROKEN boundaries (correctly unlinked)", P)
    summarize(within_links, "WITHIN-story linked pairs (should link)", P)
    summarize(within_broken, "WITHIN-story unlinked pairs (model-induced splits)", P)
    summarize(noise_cross_links, "TRUE-Noise cross links (linked into a story)", P)
    P()

    P("--- Per-feature what-if: single-rule cuts at the chain level ---")
    for feat, direction in (("gap_s", ">"), ("cos", "<"), ("d_km", ">")):
        vals_f = np.array([r[feat] for r in failed_links]) if failed_links else None
        vals_w = np.array([r[feat] for r in within_links]) if within_links else None
        if vals_f is None or vals_w is None or vals_f.size == 0 or vals_w.size == 0:
            continue
        pool = np.concatenate([vals_f, vals_w])
        for q in (0.50, 0.75, 0.90, 0.97):
            t = float(np.quantile(pool, q))
            cut = int((vals_f > t).sum()) if direction == ">" else int((vals_f < t).sum())
            lost = int((vals_w > t).sum()) if direction == ">" else int((vals_w < t).sum())
            P(f"  {feat:6s} {direction} {t:10.2f}: cuts {cut:2d}/{len(vals_f):2d} failed,"
              f"  loses {lost:3d}/{len(vals_w):4d} within-story links")
    P()

    P("--- POI-change-restricted what-if ---")
    P("  (poi_ch=1 at 52% of failed vs 98% of broken boundaries: half the")
    P("   failures have NO POI change and need a time/distance guard instead)")
    f0 = [r for r in failed_links if r["poi_ch"] == 0]
    f1 = [r for r in failed_links if r["poi_ch"] == 1]
    w0 = [r for r in within_links if r["poi_ch"] == 0]
    w1 = [r for r in within_links if r["poi_ch"] == 1]
    P(f"  failed poi_ch=1: {len(f1)}  |  failed poi_ch=0: {len(f0)}")
    P(f"  within-linked poi_ch=1: {len(w1)}  |  within-linked poi_ch=0: {len(w0)}")
    g0 = np.array([r["gap_s"] for r in f0]) if f0 else np.array([])
    gw0 = np.array([r["gap_s"] for r in w0]) if w0 else np.array([])
    for t in (600, 1200, 1800, 3600, 7200):
        cut0 = int((g0 > t).sum()) if g0.size else 0
        lost0 = int((gw0 > t).sum()) if gw0.size else 0
        P(f"  rule 'poi SAME and gap > {t:5d}s -> cut': fixes {cut0:2d}/{len(f0):2d} failed,"
          f"  loses {lost0:4d}/{len(gw0):4d} within links")
    P()

    P("--- Failed-boundary probability margin (threshold 0.5) ---")
    if failed_links:
        pb = np.array([r["proba"] for r in failed_links])
        pw = np.array([r["proba"] for r in within_links]) if within_links else np.array([])
        for lo, hi in ((0.5, 0.6), (0.6, 0.8), (0.8, 1.01)):
            P(f"  failed with proba in [{lo:.1f},{hi:.1f}): "
              f"{int(((pb >= lo) & (pb < hi)).sum())}")
        if pw.size:
            for t in (0.6, 0.7, 0.8):
                P(f"  threshold {t:.1f}: would cut {int((pb >= t).sum())}/{len(pb)} failed,"
                  f"  lose {int((pw >= t).sum())}/{len(pw)} within-story links")
    P()

    P("--- COST accounting (segmentation points, mean over 40 albums) ---")
    rows = per_album_rows
    agg = [
        ("actual seg", np.mean([r["seg"] for r in rows])),
        ("merge — task formula sum((1-IoU)/max)", np.mean([r["merge_formula"] for r in rows])),
        ("merge — counterfactual: cut failed links (net)", np.mean([r["cf_cut"] for r in rows])),
        ("fake stories — counterfactual: -> Noise", np.mean([r["cf_fakes"] for r in rows])),
        ("mixed stories — counterfactual: noise rows -> Noise",
         np.mean([r["cf_mixed"] for r in rows])),
        ("stray fragments — counterfactual: fold into matched story",
         np.mean([r["cf_stray"] for r in rows])),
        ("noise FP marks — counterfactual: precision-oracle", np.mean([r["cf_fp0"] for r in rows])),
        ("noise FP+FN — counterfactual: full-oracle marks", np.mean([r["cf_oracle"] for r in rows])),
        ("combined — full-oracle noise + cut failed links", np.mean([r["cf_both"] for r in rows])),
        ("split — formula sum((1-bestIoU)/max)", np.mean([r["split_formula"] for r in rows])),
        ("missed — formula sum(1/max)", np.mean([r["missed_formula"] for r in rows])),
    ]
    for k, v in agg:
        P(f"  {k:52s}: {v:+7.3f}")
    P(f"  {'gap to perfect (100 - actual seg)':52s}: {100 - np.mean(seg_scores):+7.3f}")
    P("  (counterfactuals are gains over actual, each measured from the same base;")
    P("   buckets overlap, so sums need not equal the gap)")
    P()

    P("--- Albums with errors (cf_* = seg points recoverable by that fix) ---")
    for r in rows:
        if (r["cf_fakes"] or r["cf_mixed"] or r["cf_cut"] or r["cf_stray"]
                or r["merge_formula"] or r["split_formula"] or r["missed_formula"]
                or r["seg"] < 99.9):
            P(f"  {r['album']:12s} seg={r['seg']:6.2f} NT={r['NT']:2d} NP={r['NP']:2d} "
              f"failed={r['n_failed']} fp={r['fp']:2d} fn={r['fn']:2d} "
              f"interleaved={r['n_interleaved']:2d} fakes={r['fakes']} mixed={r['mixed']} "
              f"stray={r['stray']} "
              f"cf_cut={r['cf_cut']:+6.2f} cf_fp0={r['cf_fp0']:+6.2f} "
              f"cf_oracle={r['cf_oracle']:+6.2f} cf_both={r['cf_both']:+6.2f} "
              f"cf_stray={r['cf_stray']:+6.2f} "
              f"cf_fakes={r['cf_fakes']:+6.2f} cf_mixed={r['cf_mixed']:+6.2f}")
    P()

    P("--- FAILED boundary detail (the exact pairs a fix must break) ---")
    for r in sorted(failed_links, key=lambda r: -r["proba"]):
        flags = "".join(f"{f}={r[f]:.0f} " for f in
                        ("poi_ch", "aoi_ch", "poicat_ch", "dist_ch", "city_ch", "lab_ch"))
        P(f"  {r['album']:12s} true {r['tu']} -> {r['tv']}  gap={r['gap_s']:8.1f}s "
          f"km={r['d_km']:7.2f} cos={r['cos']:.3f} proba={r['proba']:.3f} "
          f"interleaved={int(r['interleaved'])} {flags}pred_story={r['pu']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
