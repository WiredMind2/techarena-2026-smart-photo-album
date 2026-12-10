# Lane L0b report — cheap engineered per-photo features as stage-2 additions (experiment lane, 2026-12-10)

**Verdict: REJECTED — keep the shipped 28-column stage-2 matrix.**
Paired total delta over the 40 kit train albums (GroupKFold(5), both arms the
two-stage ranker): **−0.113 total, SE 0.124 (t = −0.9)**. Adoption rule
(written before measuring, per brief): adopt only if paired mean delta
> 2 SE AND > +0.3 total. Neither holds — the delta is negative
(−0.113 < 0 < 2·0.124, and << +0.3). Nothing from this wave moves into
`solution_pipeline.py` / `train_models.py`.

## Deliverables

- `src/lane_l0b_features_cv.py` — the 7 L0b columns (`_l0b_columns` +
  `append_l0b_features`) and the paired driver (wrapper pattern copied from
  `src/lane_b_cv.py`; fold structure from `src/stage2_cv.py`). Runs to
  completion (`KEEP base`, exit 0). Full run: 25.0 min wall on a heavily
  contended machine (a concurrent session ran a long CPU job throughout;
  per-fold wall times 471/421/372/140/96 s are contention-inflated).
- This report.

## Measured numbers (full run, 40 albums)

base mean total = 73.67, ext mean total = 73.56
base mean highlights = 41.63, ext mean highlights = 41.35

| fold | s  | base total | ext total | base hl | ext hl |
|---|---|---|---|---|---|
| 0 | 471 | 71.09 | 70.96 | 38.97 | 38.65 |
| 1 | 421 | 75.16 | 74.56 | 41.89 | 40.40 |
| 2 | 372 | 75.04 | 75.28 | 41.31 | 41.92 |
| 3 | 140 | 71.62 | 71.34 | 41.41 | 40.71 |
| 4 | 96  | 75.46 | 75.66 | 44.56 | 45.06 |

- paired total delta = **−0.113 ± 0.124** (per-album, n=40, t = −0.9)
- paired highlights delta = −0.282 ± 0.309; per-fold hl deltas
  [−0.32, −1.49, +0.61, −0.70, +0.50] — 2/5 positive, sign-flipping. No fold
  pattern supports adoption.
- Smoke run (12 albums, plumbing diagnostics only): +0.069 ± 0.304, per-fold
  hl [−0.89, +2.68, −1.96, −0.42, +0.73] — noise, as expected at n=12.

### Anchor note (honesty item)

This lane's base arm measured hl 41.63 / total 73.67, whereas lane B
(2026-12-09, same fold structure, same flags) measured base hl 46.54 /
total 75.64. The tree has moved since lane B's run: `solution_pipeline.py`
was edited today (00:01, a `build_ranker_inputs` method added by a concurrent
session), and `pipeline_data/stage2_model.pkl` is now 28-wide (lane B's side
finding reported it 26-wide/inert — since repacked by the packaging lane).
My paired comparison is internally consistent (both arms share everything
except the 7 appended columns, per-fold, same artifacts), which is what the
adoption rule consumes; the absolute-anchor drift belongs to whoever owns the
tree today and is flagged here, not diagnosed by this lane.

## The 7 appended columns (base 28 → 35)

Computed per non-noise story in time order; noise rows stay 0.0 like the
base matrix. `caption_feature_text` (flattened caption, NO labels appended)
is the TF-IDF input; the vectorizer is the pipe's own `key_vectorizer`
(TfidfVectorizer fit by `fit_artifacts` on outer-train texts, L2-normalized
rows — so every cosine is a plain dot product).

1. `tfidf_cos_story_centroid` — cosine of the photo's vector to its story's
   centroid (mean of ALL story photos' vectors incl. itself; m=1 → 1.0).
   "How representative is this shot."
2. `tfidf_cos_prev` — cosine to the previous photo in the story (story start
   → 0.0). `tfidf_cos_next` — same forward (story end → 0.0). "How much did
   the scene change around this shot."
3. `gist_novelty` — number of GIST tokens of this photo not seen in any
   earlier photo of the story (first-occurrence count).
4. `title_modal_sim` — set-cosine between the photo's GIST tokens and the
   story's modal (most common) TITLE tokens: |A∩B|/sqrt(|A|·|B|), 0 if
   either side is empty.
5. `burst_shot_idx` — 0-based index of the shot inside its title BURST
   (maximal run of consecutive same-title photos in the story's time order).
6. `burst_pos_frac` — the burst's position within the story: burst_idx /
   n_bursts (brief-literal form; single-burst stories → 0.0).

### Brief deviations (deliberate, one line each)

- **TF-IDF source is the shipped `key_vectorizer`, not a fresh vectorizer.**
  It is outer-fold-local, present identically on fit and serve pipes, and
  L2-normalized — train/serve semantics cannot drift, and no new fitting
  cost is added. Its vocabulary was fit on outer-train `key_photo_texts`
  (captions + labels); our transform inputs are caption-only texts, which is
  consistent on both sides.
- **Centroid includes the photo itself** (brief-literal "all story photos'
  mean vector"); m=1 stories give cos 1.0 by construction. A leave-self-out
  variant would decorrelate small stories but was not the specified feature.
- **`title_modal_sim` is a set-cosine, not Jaccard/overlap** — bounded [0,1],
  scale-fair, well-defined for empty sets.
- **`burst_pos_frac` uses burst_idx / n_bursts verbatim** (not
  burst_idx/(n_bursts−1)); single-burst stories collapse to 0.0.

## Per-feature contribution (HGB `feature_importances_`, mean over the 5 fold models)

| column | importance | max |corr| vs a base column |
|---|---|---|
| tfidf_cos_next | **0.0416** (4th overall) | −0.490 (is_last_in_cluster) |
| burst_pos_frac | 0.0124 | **+0.990 (rel_pos)** |
| tfidf_cos_story_centroid | 0.0100 | +0.702 (gist_len) |
| tfidf_cos_prev | 0.0092 | +0.676 (rank_in_cluster) |
| burst_shot_idx | 0.0063 | +0.812 (rank_in_cluster) |
| title_modal_sim | 0.0022 | +0.293 (cluster_size) |
| gist_novelty | 0.0020 | +0.577 (is_first_in_cluster) |

Reading: the model genuinely USES `tfidf_cos_next` (4th-largest importance,
ahead of every base column except the stage-1 score block) — but the paired
delta is still negative, so the extra capacity does not generalize to better
held-out key selection; it partly re-expresses end-of-story structure
(`is_last_in_cluster`, `log_gap_next`) the base already carries. The two
burst columns are near-duplicates of shipped columns on this data:
`burst_pos_frac` correlates 0.990 with base `rel_pos` (most predicted stories
have few bursts), and `burst_shot_idx` 0.812 with `rank_in_cluster`. Column
variance is healthy (fold-0 serve-block stats in the run log: e.g.
`tfidf_cos_prev` mean 0.47 std 0.34; `gist_novelty` mean 4.7 std 4.4;
`burst_shot_idx` nonzero 42% — albums vary, e.g. bologna.txt has zero
consecutive same-title pairs while athens.txt has 429 multi-shot bursts,
verified by a ground-truth probe).

## Leakage / train-serve parity

- No label path anywhere: all 7 columns derive from captions, timestamps,
  and the predicted story ids — ground truth is never touched. The only
  fitted artifact they consume (`key_vectorizer`) is the same outer-fold
  artifact the shipped base already uses for stage-1 scoring; its exposure
  (fit on all outer-train albums incl. stage-2's inner-test) matches the
  shipped design's treatment of `noise_vectorizer`/`count_model`.
- The same `make_l0b_patch` wrapper (shipped `_stage2_feature_matrix` +
  `append_l0b_features`) is installed on BOTH the extended stage-2 fit pipe
  (`fit_stage2_model` calls the patched matrix for its X rows) and the
  scoring pipe (`process_album → _stage2_scores`), so the extended matrix is
  byte-identical on both sides. Width asserted per fold:
  `ext == base_w + 7 == stage2_ext.n_features_in_` (28+7=35); per-album
  scoring asserts the patched matrix actually ran (a silent `_stage2_scores`
  fallback to stage-1 would otherwise fake a zero delta). `append_l0b_features`
  never raises: any internal failure yields a loud stderr line and a zero
  block, so train/serve dimensions can never drift silently.
- Fold hygiene identical to `lane_b_cv.py`: per fold, outer `fit_artifacts`
  shared by both arms; OOF stage-1 scores from `fit_stage2_model`'s inner
  GroupKFold(4); fingerprint-keyed fit-phase `process_album` cache and a
  `fit_key_ranker` cache (runtime monkey-patches, restored in `finally`).
  With today's 28-wide shipped `stage2_model.pkl` the base fit pipe now
  SUCCEEDS against the shipped pickle during its fit-phase `process_album`
  calls while the ext arm's 35-col matrix fails to None — the cached frames'
  key-selection columns can differ between arms, but `fit_stage2_model`
  consumes only `pred["story_id"]` (ranker-independent), so the cache is
  safe; the driver docstring states this reasoning.
- Engagement check passed every fold: memoized frames = 32, patched calls =
  41 (= 32 stage-2 fit calls + 1 width probe + 8 held-out albums scored).

## Verification trail

- Unit checks on synthetic data (script written to the OS temp dir, outside
  the repo, so it never entered the tree): prev/next cosine symmetry across neighbors,
  hand-computed gist novelty for a 6-photo story, modal-title set-cosine
  exact values, burst idx/frac on an AA-BB-AA pattern, m=1 story → centroid
  cos 1.0, noise rows zero, determinism, and the broken-vectorizer case
  falling back to zeros without raising. ALL PASS.
- Smoke (12 albums) validated the full plumbing end-to-end (width asserts,
  engagement counters, stats/redundancy tables, importance extraction,
  summary printing) before the full run; exit 0.
- Full run: 5/5 folds, expected call pattern every fold, `DEFAULTS` restored
  in `finally`, exit 0, 25.0 min wall.
- Nothing committed; no files outside the lane allowlist
  (`src/lane_l0b_features_cv.py`, this report) were created or modified.
  Run logs live in the harness temp dir, not the repo.

## Concurrency note

`solution_pipeline.py` was being edited by a concurrent session while this
lane read it (line numbers shifted mid-read; content of
`_stage2_feature_matrix` unchanged at 28 columns, same order). The run
imports the module once at launch, so a running CV is immune to later disk
edits; the driver also prints the module path and the DEFAULTS snapshot it
ran under (28 keys; `two_stage_keys=True`, `serve_flattened_type_text=True`
forced in both arms, restored afterwards), so any future tree drift is
detectable from the log.
