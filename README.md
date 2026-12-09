# Smart Photo Album — Story Dimension Analysis

Huawei Tech Arena 2026 Poland (deadline **2026-12-13**). Metadata-only pipeline:
given a photo album DataFrame (AOI/POI fields, timestamp, caption), it adds
`story_id` ("s0", … or "Noise"), `story_type` (19 categories or "-"), and
`key_photo` ("Y"/"-").

## Layout

- `solution_pipeline.py` — **the submission file**. Standalone: stdlib + numpy/pandas/sklearn only. Union-find story segmentation (time-gap + city-move + teleport guards), story-level typing, diversity key-photo selection. Loads optional fitted models from `pipeline_data/`; falls back to built-in heuristics when absent.
- `pipeline_data/` — fitted artifacts (`type_vectorizer.pkl`, `type_model.pkl`, `count_model.pkl`, `key_ranker.pkl`, `type_prior.json`). Empty until real training data exists.
- `src/synth_data.py` — synthetic album generator (brief's schema).
- `src/local_scorer.py` — scorer per the brief's metrics (**placeholder** — swap for the kit's official script).
- `src/train_models.py` — fits all artifacts from labelled albums (kit train TSVs).
- `src/cv.py` — GroupKFold-by-album evaluation harness.
- `build_submission.py` — builds `submission.zip` and enforces every hard gate.
- `docs/work/` — sprint work register.

## Commands

```bash
.venv/Scripts/python.exe -m pytest tests -q          # test suite
.venv/Scripts/python.exe -m src.cv                    # CV on synthetic albums
.venv/Scripts/python.exe src/train_models.py train/   # fit artifacts (needs kit data)
.venv/Scripts/python.exe build_submission.py          # build + verify submission.zip
```

## Status

- **Server best: 70.0/100** (Submission 58088, sha `22023e4b…`). Progression: 68.0 baseline → 68.8 (`min_story_size` 4) → 70.0 (two-stage key ranker). Every submission attributed by a paired-CV prediction (3/3 confirmed).
- **All scheduled levers measured and closed** (see [submission log](docs/notes/submission-log.md)): adopted — min_size 4, two-stage ranker; dead — count multiplier, ranker C/min_df, noise threshold, noise-aware keys, Dice-optimal selection, re-dissolve, type voting (+0.29 ± 0.23, under the bar), boundary re-grid beyond min_size 4.
- **Headroom oracle**: of the lost highlights points, ~57 pp were within-story photo choice; the two-stage ranker captured ~2.5 pp of highlights. Segmentation/counts were oracle-verified near-perfect.
- Final artifact: 12.3 MB zip, 9 artifacts, isolated-run 10k photos 1.8 s / 202 MB, real-caption latency 3.5 s/10k, per-artifact inference checks, 21 tests green.
- Stop-rules: code freeze Dec 12 20:00 CET; last modelling submission Dec 13 18:00 CET; 2 slots reserved Dec 13.
- Real-data facts that shaped the design: stories are single-POI (within-story POI change ~1%); POI change marks 93% of true boundaries; captions are structured JSON; keys are narrative milestones, not time-slices; per-photo voting ≈ pooled (adjacent-category confusions are semantic, not aggregation problems).

## pandas 3.x trap

`pd.to_datetime` infers resolution from the first element and silently NaTs finer-precision strings — the pipeline parses timestamps per element (`_parse_timestamps`). Do not replace it.
