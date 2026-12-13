# TechArena 2026 — Smart Photo Album (project)

Sprint to server deadline **2026-12-13**. Eval env: Python 3.12, numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1 (venv at `.venv`, created from `py -3.12`). Full plan + decisions: memory file `techarena-2026-sprint.md`; Opus-reviewed 2026-12-09 (15 findings accepted).

## Work register

Maintained in `docs/work/` (index: `docs/work/README.md`). Edit `docs/work/items/` directly; scan `docs/work/README.md` before minting an id; statuses `Ready | In progress | Done`; a story is Done only when its ACs are checked with evidence (see `docs/work/definition-of-done.md`). There is no `docs/agile/` pack; never delete `docs/work/`.

## Current state (2026-12-13) — read `docs/HANDOFF.md` first

Server best **93.8** (sub 58577) in `submissions/best_submission_20261213_sub58577_93.8.zip`, built by `hunt_out/build15.py`. The team asked for extra attempts after using its regular allocation. The deadline is 23:55 CET Dec 13 and the next ordinary reset is 00:00 CET Dec 14. The best submission counts. The current target is 96.3 on the server. See `hunt_out/README.md` for the code map and `hunt_out/FINDINGS.md` for measurements. The repo is public. Commit locally, never push without the user's explicit OK.

## Key commands

- If an attempt is granted, the recommended unsubmitted candidate is `submissions/submission_focus.zip`. Build it with `.venv/Scripts/python.exe -u hunt_out/build27.py`, or add `--cv sorted` or `--cv rotated` for whole-album validation. The local mean is 98.8406. See `docs/work/items/US-032.md` for verification and the limits of the search. Preserve Continuity, Gestures, Intervals, Spacing, Framing, Occasions, Moments, Consensus, Variety and Balance.
- Rebuild the submitted `submissions/submission_adaptive.zip` with `.venv/Scripts/python.exe -u hunt_out/build15.py`, or add `--cv sorted` or `--cv rotated` for album-held-out scores. See `docs/work/items/US-026.md` for verification and the server result. Preserve the scored archives and the earlier sequence ZIP.
- Rebuild and verify the previous 92.4 ZIP with `.venv/Scripts/python.exe -u hunt_out/build7.py`. For held-out estimates use `.venv/Scripts/python.exe -u hunt_out/cv7.py`, optionally with `--rotated`.
- Highlight research frame (album-mean Dice by family on predicted stories): `hunt_out/research/div.py` → `fit.py` → `explore.py`, `quality()`; honest nested CV: `hunt_out/research/nested_cv.py` (82.12)
- Tests: `.venv/Scripts/python.exe -m pytest tests -q`
- Build+verify submission: `.venv/Scripts/python.exe build_submission.py`
- Local eval on synthetic data: `src/local_scorer.py` via `src/cv.py`

## Hard rules

- pandas 3.x trap (found 2026-12-09): `pd.to_datetime` on mixed-precision ISO strings infers the resolution from the FIRST element and silently coerces finer-precision strings to NaT (139/140 rows lost in a smoke test). Always parse timestamps per element (`pd.Timestamp(v).value`) — the pipeline's `_parse_timestamps` does this; never replace it with a bare `to_datetime` call.
- CV-harness lazy-load trap (found 2026-12-11, Opus-flagged then verified): `process_album` resolves missing pipe attributes with `getattr(self, "boundary_model", None)` and then **lazy-loads the shipped all-40 `boundary_model.pkl` from disk** (`solution_pipeline.py:966` — line numbers drift; grep the getattr) — a CV harness whose pipe dict omits an artifact attribute silently scores that component IN-SAMPLE on held-out albums. Verified for `src/lane_d_count_cv.py` and `src/cv_official.py` (segmentation was in-sample in every held-out estimate; P8's +1.99 count prediction was conditioned on in-sample grouping quality — a concrete mechanism for its +0.2 server transfer). Paired deltas sharing the in-sample component remain internally valid only when the treatment does not interact with it: count/burst treatments interact with grouping quality (P8 failed to transfer); min_story_size/two-stage did not (P3/P4 transferred).
- EXIF-format trap (found 2026-12-09): `pd.Timestamp("2024:05:01 12:00:00")` silently parses as TIME-ONLY (year 0001) instead of failing — the pipeline normalizes `YYYY:MM:DD` to dashes first (`_EXIF_DATE_RE`). Integer timestamps are read as nanoseconds by `pd.Timestamp(int)` — epoch unit is detected from magnitude.
- Probe-decomposition trap (found 2026-12-09): when recovering hidden metric terms from score deltas, EVERY probe keeps the terms it does not force to zero — P2 (story_type forced "-") still carried 0.4·highlights. A candidate decomposition must be checked against ALL probe equations, not just the one it fits; a "perfect reproduction" of one equation validates nothing.
- Gap_from_prev trap (found 2026-12-13): it is just the published timestamp delta rounded to its unit, in 40/40 albums (`hunt_out/research/timeline.py`). The "two timelines / hidden semantic timeline" claim in `src/lane_artifact_REPORT.md` came from a parsing bug — do not build on it.
- `solution_pipeline.py` must stay **standalone**: module-level imports are stdlib + numpy/pandas/scikit-learn only; `onnxruntime` (eval-env pin 1.31.1, mirrored in `.venv`) is allowed **only as a lazy import inside the transformer seam's try block**, and any ORT import/load/run failure must fall back to the 31-column stage-2 (`stage2_model_fallback.pkl` — never to stage-1, never raise). No torch/transformers, no local imports; the ONNX model, vocab and both stage-2 pickles load from `Path(__file__).parent / "pipeline_data"`. The tokenizer class is embedded verbatim from `src/tf_tokenizer_py.py`, and its parity is checked on the exact `build_ranker_inputs` strings (`src/tf_text_parity_check.py`).
- Never allocate dense n×n matrices (10k photos ⇒ ~800 MB float64): sliding time window + union-find only.
- Kit-dependent seams are marked `# KIT:` in code — resolve them the day the starter kit lands (exact column names, 19 category names, official scorer).
- Never commit competition data (`train/`, `test/`); the zip ships only `solution_pipeline.py` + `pipeline_data/`.
