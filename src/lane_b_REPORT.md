# Lane B report — stage-2 feature wave 2 (experiment lane, 2026-12-09)

**Verdict: REJECTED — keep the shipped 28-column stage-2 matrix.**
Paired total delta over the 40 kit train albums (GroupKFold(5), both arms the
two-stage ranker): **+0.016 total, SE 0.075 (t = +0.2)**. Adoption rule
(written before measuring): adopt only if paired mean delta > 2 SE AND
> +0.3 total. Neither holds (0.016 << 0.075·2 = 0.15, and << 0.3). Nothing
from this wave moves into `solution_pipeline.py` / `train_models.py`.

## Deliverables

- `src/lane_b_features.py` — `append_lane_features(base_matrix, ordered_df,
  cols, story_ids, oof_split_info)` + `build_rate_tables` (OOF priors) +
  `album_fingerprint` (order-invariant album identity for the fold map).
- `src/lane_b_cv.py` — paired driver, `--smoke` mode. Runs to completion
  (`KEEP base`, exit 0). Full run: 15.9 min wall on a contended machine.

## Measured numbers (full run, 40 albums)

base mean total = 75.64, ext mean total = 75.66
base mean highlights = **46.54** (matches the shipped anchor ≈ 46.5 — harness
calibrated), ext mean highlights = 46.58.

| fold | s | base total | ext total | base hl | ext hl |
|---|---|---|---|---|---|
| 0 | 224 | 72.27 | 72.40 | 41.92 | 42.23 |
| 1 | 256 | 76.45 | 76.52 | 45.11 | 45.30 |
| 2 | 166 | 78.02 | 78.05 | 48.76 | 48.84 |
| 3 | 159 | 73.11 | 73.21 | 45.14 | 45.39 |
| 4 | 151 | 78.35 | 78.10 | 51.77 | 51.14 |

- paired total delta = **+0.016 ± 0.075** (per-album, n=40)
- paired highlights delta = +0.039 ± 0.187; per-fold hl deltas
  [+0.32, +0.19, +0.08, +0.25, −0.63] — 4/5 positive but negligible, fold 4
  negative. No fold shows a real gain.
- Smoke run (12 albums, plumbing diagnostic only): +0.222 ± 0.243,
  per-fold hl [+1.95, +2.15, −1.99, −0.42, −0.41] — sign-flipping, consistent
  with noise.

## The 9 appended columns (base 28 → 37)

1. `rest_n_entries` — len(`<REST_ENTITY>`). Note: exact duplicate of shipped
   base col 20 (`n_rest_entities`, importance 0.0000 measured for the copy —
   kept per the brief's literal spec).
2. `rest_first_type_ord` — stable md5 ordinal (64 buckets) of the first
   `<REST_ENTITY>` entry's type value (15 distinct tags observed; md5%64
   keeps collisions rare).
3. `scene_weather_ord` — md5 % 4 of `<SCENE>.weather` (per brief; 10 distinct
   weather values → guaranteed bin merges, but stable train/serve).
4. `cat_key_prior_oof` — smoothed P(key | Labels category), 25 categories.
5. `expr_key_prior_oof` — smoothed P(key | facial_expression bucket, md5%8).
6. `story_type_ord` — predicted story type → index in the fold type model's
   sorted `classes_` (unseen type → len(classes)).
7. `type_cohort_score_rank` — rank by stage-1 score among all non-noise
   album photos whose story has the same predicted type, normalized.
8. `burst_rel_pos` — position within the title-burst (maximal consecutive
   same-title run in the story), normalized.
9. `burst_size` — title-burst length.

### Brief deviations (deliberate, one line each)

- **story_type_ord is a `classes_` index, not an md5 ordinal.** md5%N on the
  19 real story types collides ~5 pairs at N=32; the sorted-`classes_` index
  is equally stable within a fold (train and serve share the pipe) and
  collision-free. Unseen types fall to a constant `len(classes)` slot.
- **"rank-in-story within same-type photos" is the album-wide same-type
  cohort, not within-story.** A story has ONE predicted type, so the
  within-story reading duplicates shipped cols `s1_rank_norm`/`rel_pos`
  exactly; the cohort reading is the non-trivial one and is what shipped to
  the CV.
- **Priors are smoothed** toward the global key rate with S=20 pseudo-photos:
  `(keys + 20·global)/(n + 20)`; unseen buckets return ≈global.

## Leakage controls (as specified in the brief)

- Rate tables built from **ground-truth labels of the outer-train albums
  only**, over ground-truth in-story rows (true `story_id != "Noise"`).
- Stage-2 TRAIN rows of outer-train album i use rates from albums **outside
  i's inner GroupKFold(4) fold** — the same fold structure
  `fit_stage2_model` uses for its OOF stage-1 scores (`fold_of_fp` maps the
  album fingerprint to that fold). Full-data rates are never used for
  training rows.
- Serve rows (outer-test albums; fingerprint absent from the fold map) use
  the full outer-train table. Held-out albums contribute to no table.
- Stage-1 scores feeding lane cols are the same OOF/shipped scores the base
  arm uses — no new label path was introduced.

## Train/serve parity

The same `make_stage2_patch` wrapper (shipped `_stage2_feature_matrix` +
`append_lane_features`) is installed on BOTH the extended stage-2 fit pipe
(`fit_stage2_model` calls the patched matrix for its X rows) and the scoring
pipe (`process_album → _stage2_scores`). Width asserted per fold:
`ext == base_w + 9 == stage2_ext.n_features_in_`; per-album scoring asserts
the patched matrix actually ran (a silent `_stage2_scores` fallback to
stage-1 would otherwise fake a zero delta). The appended block is
nan/inf-sanitized and falls back to safe constants on any internal failure —
the wrapper never raises.

Speed memoization (runtime only, no forbidden files touched): the two arms'
fit pipes share one fingerprint-keyed `process_album` cache (identical
fit-phase inputs: `stage2_model is None` on both, segmentation is
ranker-independent) and `train_models.fit_key_ranker` is wrapped with a
cache keyed on the exact album set + hyperparameters; both restored in
`finally`. This cut the smoke run from >8 min/fold to ~1 min/fold without
changing any fitted result.

## Extended-model importances (HGB `feature_importances_`, mean over the 5 fold models)

Lane columns alone:
`burst_rel_pos 0.0188, cat_key_prior_oof 0.0047, burst_size 0.0042,
expr_key_prior_oof 0.0025, type_cohort_score_rank 0.0025, story_type_ord
0.0010, rest_first_type_ord 0.0005, scene_weather_ord 0.0004,
rest_n_entries 0.0000`.
Top overall: `s1_z 0.564, s1_score 0.093, s1_minus_max 0.090,
is_last_in_cluster 0.041, s1_rank_norm 0.039, log_gap_next 0.037,
rank_in_cluster 0.021, burst_rel_pos 0.019 (LANE), ...`.

Reading: the only lane column with any weight (`burst_rel_pos`, ~9th place
overall at 0.019) adds nothing the shipped title-cluster features don't
already express — hence the +0.016 ± 0.075 total delta. The caption-side
priors and hashed ordinals are dead weight at this data size (46k photos,
4.8k keys).

## Side finding (not this lane's to fix)

`pipeline_data/stage2_model.pkl` expects **26** features while the current
`solution_pipeline._stage2_feature_matrix` builds **28** (the 2026-12-09
delta-text wave added 2 cols without a repack). With shipped artifacts the
serving path silently falls back to stage-1 scores (`_stage2_scores` catches
the width error). Harmless for this paired CV (both arms fit their stage-2
in memory), but the shipped zip's stage-2 is currently inert — needs a
repack or a width guard by whoever owns the packaging lane.

## Verification trail

- Unit checks on the pure helpers (burst runs, cohort ranks incl. tie
  stability, shrinkage rates, stable ordinal): all pass.
- Smoke (12 albums) validated the full plumbing end-to-end (rate tables 24
  cat / 8 expr buckets, fold maps, width asserts, engagement counters,
  importances extraction) before the full run.
- Full run: 5/5 folds with 32 memoized frames and 41 patched calls each
  (32 X-rows + 1 width probe + 8 scoring albums) — exactly the expected
  call pattern; `DEFAULTS` restored in `finally`; exit 0.
- Nothing committed; no files outside the lane allowlist modified (scratch
  probe/helper scripts created during the session were removed).
