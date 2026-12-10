# Lane C — word + char n-gram TF-IDF union for stage-1 text models (2026-12-09)

Candidate: `FeatureUnion([word 1-2 TF-IDF (= shipped hyperparams), char_wb 3-5 TF-IDF
(min_df=2, sublinear, max_features=200000)])` → the same `LogisticRegression`
(C=4, max_iter=2000, random_state=0; balanced for the key ranker, plain for the type model).
Script: `src/lane_c_char_cv.py` (no files written; all output to stdout).

## Setup

- Folds: `np.array_split(arange(40), 5)` — the same GroupKFold-by-album folds as
  `src/stage2_cv.py` / `src/cv_official.py`; official scorer
  (`kit_dl/local_score.py` via `src/official_scorer.py`).
- Serving config in ALL arms: `two_stage_keys=True`, `serve_flattened_type_text=True`
  (the stage2_cv convention), `context_window_text=False` (see concurrency note).
- KEY arm: union ranker substituted everywhere it is fit — `fit_artifacts` AND
  `fit_stage2_model`'s inner OOF — via a temporary monkey-patch of
  `train_models.fit_key_ranker` (module-global lookup at call time; no file edited).
  Text building in the replacement is a verbatim copy of the executed `fit_key_ranker`
  (re-verified against the 17:02 version of `src/train_models.py` that the run imported).
- TYPE-PIN (primary): union type model predicts story types; segmentation keeps the
  fold's word vectorizer for `caption_cosine` (runtime wrapper swaps the vectorizer
  only inside `solution_pipeline._predict_story_types`) → delta isolates the type head.
- TYPE-NAIVE (diagnostic): union dropped into `pipe.type_vectorizer`, i.e. the code-free
  artifact swap; the learned boundary model's `caption_cosine` feature shifts too.
- Adoption rules (written before measuring): KEY adopt iff paired mean total delta
  > 2 SE AND > +0.3; TYPE adopt iff paired mean cat delta > 2 SE AND > +0.3 pp.

## Results (paired deltas over 40 held-out albums)

| Arm | Metric | Base | Union | Paired delta | SE | >2SE | >+0.3 | Verdict |
|---|---|---|---|---|---|---|---|---|
| KEY (two-stage) | total | 75.64 | 75.80 | **+0.161** | 0.171 | no | no | **KEEP base** |
| KEY | highlights | 46.54 | 46.94 | +0.402 | 0.427 | no | — | info; fold hl deltas `[+0.84, +2.11, −0.30, −0.65, +0.01]` (3/5 positive) |
| TYPE-PIN | story_type | 93.84 | 94.70 | **+0.864 pp** | 0.319 | yes (0.638) | yes | **ADOPT per rule** |
| TYPE-NAIVE | story_type | 93.84 | 94.18 | +0.337 pp | 0.352 | no | yes | diagnostic |
| TYPE-NAIVE | segmentation | — | — | −0.566 | 0.485 | no | — | diagnostic |
| TYPE-NAIVE | total | — | — | −0.131 | 0.225 | no | — | diagnostic |

Calibration: the base arm reproduces the established references exactly
(highlights 46.54 ≈ 46.5, cat 93.84 ≈ 93.8). Probe (8 albums): key-union LR converged
at n_iter=51 (well under max_iter=2000). Fold fit times: base 84–136 s, char 207–368 s,
type union 22–50 s.

## Verdicts

1. **KEY ranker — REJECTED.** +0.161 ± 0.171 total: fails both adoption conditions.
   The char arm adds little on top of word 1-2 grams for key selection (highlights
   +0.40 ± 0.43, not significant either). Keep the shipped word-only stage-1 ranker.
2. **Type classifier — ADOPTED per rule, on the PINNED measurement.** +0.864 ± 0.319 pp
   cat, significant at >2 SE and > +0.3 pp.
   - The naive code-free swap (union into `type_vectorizer.pkl`) is NOT shippable as-is:
     the boundary model's `caption_cosine` feature (trained on word-vectorizer cosines)
     shifts, seg −0.57, and the total effect turns negative (−0.13 ± 0.23).
   - Ship paths for the pinned gain (parent's call; both outside this lane's file scope):
     - **A (measured):** keep a separate word-only caption vectorizer for
       `_segment_learned` cosines and use the union only in `_predict_story_types`.
       Needs a small `solution_pipeline.py` seam (e.g. `boundary_caption_vectorizer.pkl`
       holding today's word vec) — the swap itself is what TYPE-PIN measured.
     - **B (unmeasured):** refit `boundary_model.pkl` with union-based cosines
       (`train_models.fit_boundary_model` takes `caption_vectorizer`), then swap
       `type_vectorizer.pkl` code-free. Plausible but unmeasured — would need its own CV.

## Zip budget (pickle lengths, fitted on all 40 albums)

| Artifact | Union | Shipped | Delta |
|---|---|---|---|
| key_vectorizer | 4.79 MB | 2.74 MB | +2.05 MB |
| key_ranker (LR) | 1.22 MB | 0.84 MB | +0.38 MB |
| type_vectorizer | 3.26 MB | 1.44 MB | +1.81 MB |
| type_model (LR) | 15.57 MB | 8.75 MB | +6.82 MB |

- KEY rejected → its +2.4 MB is not spent.
- TYPE adopted (option A) costs ≈ +1.81 +6.82 +1.44 (re-shipping the word vec under the
  boundary-cosine name) ≈ **+10.1 MB** → zip ≈ 22.4 MB of the 50 MB limit. Comfortable.
  Option B: ≈ +8.6 MB → ≈ 21 MB.
- Vocabularies (full train): key union word 95,051 / char 57,113; type union word
  57,572 / char 44,862 — `max_features=200000` never binds; `min_df=2` is the active cap.

## Concurrency note (scope of validity)

While the run was in flight, another session flipped `DEFAULTS["context_window_text"]`
False→True and refit `key_vectorizer.pkl`/`key_ranker.pkl`/`stage2_model.pkl`
(18:41 mtimes). This lane's process imported the module before that flip, so BOTH arms
ran consistently under `context_window_text=False` and the paired deltas are internally
valid for that baseline. Consequences:

- The KEY rejection is measured against the no-context baseline. The union-vs-word
  question on top of the new context-window baseline is NOT answered by this run; if the
  parent wants it, re-run `src/lane_c_char_cv.py` after the context adoption settles
  (the script inherits whatever DEFAULTS are current).
- The TYPE result is unaffected: type prediction and segmentation seams
  (`_predict_story_types`, `_segment_learned`, `key_photo_texts`, `caption_feature_text`)
  are byte-identical in the 18:41 file, and the base-arm cat (93.84) matches the
  pre-existing reference.

## Reproduce

```
.venv/Scripts/python.exe -I src/lane_c_char_cv.py           # full run (~25 min)
.venv/Scripts/python.exe -I src/lane_c_char_cv.py --probe   # 8-album timing/vocab probe
```
