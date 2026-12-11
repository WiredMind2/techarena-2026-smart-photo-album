"""Lane FORENSIC — step 1: miss taxonomy conditioned on the shipped selection.

Reconstructs the shipped system's own selection on held-out folds
(GroupKFold(5), fold-fitted artifacts, harness pattern copied from
src/lane_d_count_cv.py) and dumps one record per photo of every matched
predicted story, with:

  bucket     tp | fp | fn_below_cut | fn_selection_rule | fn_noise
             | fn_unmatched | nonkey  (from the selection's point of view)
  beat_true  TRUE-story consecutive-same-title burst structure
             (beat_pos 0-based within burst, beat_size, beat_last)
  occ_true   TRUE-story title-cluster occurrence structure
  burst_pred / occ_pred  the same structure in the PREDICTED story
             (what the pipeline can actually see)
  caption fields: title, gist, scene dict, main-entity summaries
             (types, actions, facial expressions), rest-entity type tags,
             labels, poi, poi_cat, gap_prev_s
  scores: s1, s2, rank (0-based within predicted story), k_pred

Also dumps picked-side records (tp keys AND fp picks) so every later
contrast can count both sides.

KNOWN HARNESS CAVEAT (same as lane D): the pipe dict omits boundary_model,
so process_album lazy-loads the shipped all-40 boundary_model.pkl for
held-out albums — segmentation here is in-sample.  Every downstream
analysis in this lane conditions on this same reconstruction on both sides
of every contrast, so paired comparisons stay internally valid; absolute
cross-fold levels inherit the caveat.

Usage:  .venv/Scripts/python.exe -I -u src/lane_forensic_taxonomy.py
Writes: eval_out/lane_forensic_keys.pkl, eval_out/lane_forensic_taxonomy.txt
"""

from __future__ import annotations

import glob
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model  # noqa: E402

OUT_TXT = ROOT / "eval_out" / "lane_forensic_taxonomy.txt"
OUT_PKL = ROOT / "eval_out" / "lane_forensic_keys.pkl"


def _ordered_view(album: pd.DataFrame):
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


def _burst_structure(positions: list[int], titles: list[str]) -> dict[int, dict]:
    """Consecutive-same-title runs in the given (time-ordered) positions."""
    runs: list[list[int]] = []
    for j in positions:
        if runs and titles[runs[-1][-1]] == titles[j]:
            runs[-1].append(j)
        else:
            runs.append([j])
    out: dict[int, dict] = {}
    for b in runs:
        size = len(b)
        for pos_in_b, j in enumerate(b):
            out[j] = {
                "beat_pos": pos_in_b,
                "beat_size": size,
                "beat_last": 1 if pos_in_b == size - 1 else 0,
            }
    return out


def _cluster_structure(positions: list[int], titles: list[str]) -> dict[int, dict]:
    """Same-title cluster occurrence structure across the whole story."""
    occ: dict[str, list[int]] = {}
    for j in positions:
        occ.setdefault(titles[j], []).append(j)
    out: dict[int, dict] = {}
    for t, js in occ.items():
        n = len(js)
        for r, j in enumerate(js):
            out[j] = {
                "occ_pos": r,
                "occ_n": n,
                "occ_last": 1 if r == n - 1 else 0,
            }
    return out


def _cap_fields(caption: object) -> dict:
    cap = sp.parse_caption(caption) if isinstance(caption, str) else {}
    main = cap.get("<MAIN_ENTITY>")
    types: list[str] = []
    actions: list[str] = []
    exprs: list[str] = []
    humans = 0
    if isinstance(main, dict):
        for k, v in main.items():
            tag = str(k)
            t = tag[1:-1] if tag.startswith("<") and tag.endswith(">") else tag
            t = "".join(ch for ch in t if not ch.isdigit())
            types.append(t)
            if t.startswith("Human"):
                humans += 1
            if isinstance(v, dict):
                a = v.get("action")
                if isinstance(a, str):
                    actions.append(a)
                e = v.get("facial_expression")
                if isinstance(e, str):
                    exprs.append(e)
    rest = cap.get("<REST_ENTITY>")
    rest_types: list[str] = []
    if isinstance(rest, dict):
        for k, v in rest.items():
            tv = v if isinstance(v, str) else ""
            tv = tv.strip("<>")
            rest_types.append(f"{tv}:{k}")
    scene = cap.get("<SCENE>")
    scene_d = scene if isinstance(scene, dict) else {}
    return {
        "title": str(cap.get("<TITLE>", "")),
        "gist": str(cap.get("<GIST>", "")),
        "scene": json.dumps(scene_d, sort_keys=True),
        "main_types": types,
        "main_actions": actions,
        "main_exprs": exprs,
        "n_humans": humans,
        "rest_types": rest_types,
        "labels": "",
    }


def main() -> int:
    txt_lines: list[str] = []
    say = lambda s: (txt_lines.append(s), print(s, flush=True))

    out_pkl = ROOT / "eval_out" / "lane_forensic_keys.pkl"
    out_txt = ROOT / "eval_out" / "lane_forensic_taxonomy.txt"
    if "--smoke" in sys.argv:
        out_pkl = ROOT / "eval_out" / "lane_forensic_keys_smoke.pkl"
        out_txt = ROOT / "eval_out" / "lane_forensic_taxonomy_smoke.txt"

    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)
    folds = list(np.array_split(np.arange(n), 5))
    if "--smoke" in sys.argv:
        folds = folds[:1]

    records: list[dict] = []
    replica_mismatch = 0
    buckets = Counter()
    beat_x_bucket = Counter()

    for f, test_idx in enumerate(folds):
        t0 = time.perf_counter()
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

        for i in test_idx:
            p, album = albums[i]
            stem = Path(p).stem
            work = album[INPUT_COLUMNS].copy()
            pred = pipe.process_album(work)          # the serving output itself
            order, cols = _ordered_view(work)
            ordered = work.iloc[order].reset_index(drop=True)
            n_rows = len(ordered)
            story_ids_o = pred["story_id"].to_numpy(str)[order]
            pick_o = np.array([1 if v == sp.KEY_PHOTO else 0
                               for v in pred["key_photo"].to_numpy(str)])
            true_ids = album["story_id"].to_numpy(str)
            true_keys = album["key_photo"].to_numpy(str)
            true_key_o = true_keys[order]
            true_id_o = true_ids[order]

            # --- serving-identical scores (copy of _select_key_photos body) ---
            raw = ordered[cols["caption"]].tolist()
            labels = ([sp._safe_str(v) for v in ordered[cols["labels"]].tolist()]
                      if "labels" in cols else None)
            titles = [str(sp.parse_caption(c).get("<TITLE>", ""))
                      if isinstance(c, str) else "" for c in raw]
            texts = sp.key_photo_texts(raw, labels)
            if sp.DEFAULTS.get("context_window_text"):
                texts = pipe._add_story_context(texts, titles, story_ids_o)
            s1 = pipe.key_ranker.predict_proba(pipe.key_vectorizer.transform(texts))[:, 1]
            s2 = pipe._stage2_scores(ordered, cols, story_ids_o, s1)
            if s2 is None:
                s2 = s1  # serving fallback path

            # k_pred exactly as _select_key_photos computes it
            ts_cnt, valid_cnt = sp._parse_timestamps(ordered[cols["timestamp"]])
            sub_labels_cnt = labels
            try:
                noise_proba_cnt = pipe.noise_model.predict_proba(
                    pipe.noise_vectorizer.transform(
                        sp.key_photo_texts(raw, sub_labels_cnt)))[:, 1]
            except Exception:
                noise_proba_cnt = np.zeros(n_rows)
            counts = sp._story_key_counts(
                story_ids_o, pipe.count_model, ordered=ordered, cols=cols,
                ts_ns=ts_cnt, valid_ts=valid_cnt, noise_proba=noise_proba_cnt,
                titles=titles)

            members: dict[str, list[int]] = {}
            for j, sid in enumerate(story_ids_o):
                if sid != sp.NOISE_ID:
                    members.setdefault(sid, []).append(j)

            # replica check: my per-story picks must equal process_album's
            replica = np.zeros(n_rows, dtype=int)
            for sid, positions in members.items():
                k = counts.get(sid, 1)
                for j in sp._pick_story_keys(positions, texts, titles, s2, k):
                    replica[j] = 1
            if not (replica == pick_o).all():
                replica_mismatch += 1

            # per-story ranks (same ordering rule as _pick_story_keys)
            ranks = np.full(n_rows, -1, dtype=int)
            for sid, positions in members.items():
                scores = s2[positions].astype(float) - np.arange(len(positions)) * 1e-9
                order_by_score = np.argsort(-scores, kind="stable")
                for rank, local_j in enumerate(order_by_score):
                    ranks[positions[local_j]] = rank

            # scorer-identical Hungarian matching
            t_names = [s for s in np.unique(true_ids) if s != "Noise"]
            p_names = [s for s in np.unique(story_ids_o) if s != sp.NOISE_ID]
            match: dict[str, str] = {}  # pred_sid -> true_sid
            if t_names and p_names:
                iou = np.zeros((len(t_names), len(p_names)))
                for a, t in enumerate(t_names):
                    tset = set(np.flatnonzero(true_ids == t))
                    for b, q in enumerate(p_names):
                        inter = len(tset & set(np.flatnonzero(story_ids_o == q)))
                        if inter:
                            iou[a, b] = inter / len(tset | set(np.flatnonzero(story_ids_o == q)))
                rows_i, cols_i = linear_sum_assignment(-iou)
                for r, c in zip(rows_i, cols_i):
                    match[str(p_names[c])] = str(t_names[r])

            # story-level structures (predicted scope = what the pipe sees)
            beat_pred_all: dict[int, dict] = {}
            occ_pred_all: dict[int, dict] = {}
            for sid, positions in members.items():
                pos = sorted(positions, key=lambda j: int(ts_cnt[j]))
                beat_pred_all.update(_burst_structure(pos, titles))
                occ_pred_all.update(_cluster_structure(pos, titles))

            # TRUE-story structures for true keys (true-scope artifact).
            # Map original rows -> ordered positions first.
            inv = np.empty(n_rows, dtype=int)
            inv[order] = np.arange(n_rows)
            true_structs: dict[str, tuple[list[int], dict, dict]] = {}
            for t_sid in np.unique(true_ids):
                if t_sid == "Noise":
                    continue
                t_pos = sorted((int(inv[r]) for r in np.flatnonzero(true_ids == t_sid)),
                               key=lambda q: int(ts_cnt[q]))
                true_structs[str(t_sid)] = (
                    t_pos,
                    _burst_structure(t_pos, titles),
                    _cluster_structure(t_pos, titles),
                )

            # per-album captions + metadata for the ordered frame
            gaps_prev = np.full(n_rows, np.nan)
            for sid, positions in members.items():
                pos = sorted(positions, key=lambda j: int(ts_cnt[j]))
                for r in range(1, len(pos)):
                    if valid_cnt[pos[r]] and valid_cnt[pos[r - 1]]:
                        gaps_prev[pos[r]] = (ts_cnt[pos[r]] - ts_cnt[pos[r - 1]]) / 1e9

            cap_recs = [_cap_fields(c) for c in raw]
            poi = [sp._safe_str(v) for v in ordered[cols["poi"]].tolist()] if "poi" in cols else [""] * n_rows
            poi_cat = ([sp._safe_str(v) for v in ordered[cols["poi_cat"]].tolist()]
                       if "poi_cat" in cols else [""] * n_rows)
            lab = labels if labels is not None else [""] * n_rows

            for j in range(n_rows):
                sid = story_ids_o[j]
                tk = 1 if true_key_o[j] == "Y" else 0
                pk = int(pick_o[j])
                if sid == sp.NOISE_ID:
                    bucket = ("fn_noise" if tk else "nonkey_noise")
                else:
                    t_sid = match.get(sid)
                    if t_sid is None:
                        bucket = ("fn_unmatched" if tk else "nonkey_unmatched")
                    else:
                        k = counts.get(sid, 1)
                        if pk:
                            bucket = "tp" if tk else "fp"
                        elif tk:
                            bucket = ("fn_selection_rule" if ranks[j] < k
                                      else "fn_below_cut")
                        else:
                            bucket = "nonkey"
                bt = beat_pred_all.get(j, {})
                ot = occ_pred_all.get(j, {})
                cf = cap_recs[j]
                records.append({
                    "album": stem, "fold": f, "order_pos": j,
                    "story_pred": sid, "bucket": bucket,
                    "is_true_key": tk, "is_picked": pk,
                    "rank": int(ranks[j]), "k_pred": int(counts.get(sid, 1)) if sid != sp.NOISE_ID else -1,
                    "story_size_pred": len(members.get(sid, [])) if sid != sp.NOISE_ID else -1,
                    "s1": float(s1[j]), "s2": float(s2[j]),
                    "gap_prev_s": float(gaps_prev[j]) if np.isfinite(gaps_prev[j]) else -1.0,
                    "beat_pos_pred": bt.get("beat_pos", -1),
                    "beat_size_pred": bt.get("beat_size", -1),
                    "beat_last_pred": bt.get("beat_last", 0),
                    "occ_pos_pred": ot.get("occ_pos", -1),
                    "occ_n_pred": ot.get("occ_n", -1),
                    "occ_last_pred": ot.get("occ_last", 0),
                    "title": cf["title"], "gist": cf["gist"],
                    "scene": cf["scene"], "main_types": cf["main_types"],
                    "main_actions": cf["main_actions"], "main_exprs": cf["main_exprs"],
                    "n_humans_cap": cf["n_humans"], "rest_types": cf["rest_types"],
                    "labels": lab[j], "poi": poi[j], "poi_cat": poi_cat[j],
                })
                # TRUE-story structure for true keys only (the artifact scope)
                buckets[bucket] += 1
                if tk:
                    t_sid = str(true_id_o[j])
                    t_pos, bt_t, ot_t = true_structs.get(t_sid, ([], {}, {}))
                    r_in = bt_t[j]["beat_pos"] if j in bt_t else -1
                    if r_in >= 0:
                        records[-1]["beat_pos_true"] = bt_t[j]["beat_pos"]
                        records[-1]["beat_size_true"] = bt_t[j]["beat_size"]
                        records[-1]["beat_last_true"] = bt_t[j]["beat_last"]
                        records[-1]["occ_pos_true"] = ot_t[j]["occ_pos"]
                        records[-1]["occ_n_true"] = ot_t[j]["occ_n"]
                        records[-1]["occ_last_true"] = ot_t[j]["occ_last"]
                        records[-1]["true_story_size"] = len(t_pos)
                    else:
                        records[-1]["beat_pos_true"] = -1
                        records[-1]["beat_size_true"] = -1
                        records[-1]["beat_last_true"] = -1
                        records[-1]["occ_pos_true"] = -1
                        records[-1]["occ_n_true"] = -1
                        records[-1]["occ_last_true"] = -1
                        records[-1]["true_story_size"] = -1
                    beat_x_bucket[(records[-1]["beat_last_true"], bucket)] += 1

        say(f"fold {f}: done in {time.perf_counter() - t0:.0f}s")

    say("")
    say("=== lane FORENSIC taxonomy (held-out folds, fold-fitted, in-sample boundary caveat) ===")
    say(f"records: {len(records)}   replica mismatches: {replica_mismatch} (albums)")
    say("")
    say("key buckets (all true keys):")
    key_total = sum(v for k, v in buckets.items() if k.startswith(("tp", "fn")))
    for k in ("tp", "fn_below_cut", "fn_selection_rule", "fn_noise", "fn_unmatched"):
        v = buckets[k]
        say(f"  {k}: {v} ({100 * v / max(key_total, 1):.1f}% of {key_total} keys)")
    say("")
    say("keys by beat_last_true x bucket:")
    for (bl, bucket), v in sorted(beat_x_bucket.items()):
        say(f"  beat_last_true={bl}  {bucket}: {v}")
    fp_total = sum(v for k, v in buckets.items() if k.startswith("fp"))
    nk_total = sum(v for k, v in buckets.items() if k.startswith("nonkey"))
    say(f"  picked non-keys (fp): {fp_total}   non-key rows in non-matched/noise: {nk_total}")

    with open(out_pkl, "wb") as fh:
        pickle.dump(records, fh)
    say(f"wrote {out_pkl.name}: {len(records)} records")
    out_txt.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
