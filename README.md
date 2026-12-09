# Smart Photo Album — Story Dimension Analysis

Huawei Tech Arena 2026 Poland (deadline **2026-12-13**). A metadata-only pipeline: given a photo album DataFrame (AOI/POI fields, timestamp, structured-JSON captions), it adds `story_id` ("s0", … or "Noise"), `story_type` (19 categories or "-"), and `key_photo` ("Y"/"-").

**Server best: 70.0/100** (Submission 58088). Progression: 68.0 → 68.8 → 70.0, every step attributed by paired-CV predictions that the server confirmed 3/3.

## Layout

- `solution_pipeline.py` — **the submission file**. Standalone (stdlib + numpy/pandas/sklearn only): union-find story segmentation (POI-aware boundary rules, adaptive gap threshold), story-level type classifier, two-stage key-photo ranker (TF-IDF+LR stage 1 → HGB stage 2 over story-relative features), photo-level noise classifier. Loads fitted models from `pipeline_data/`; heuristic fallbacks when absent.
- `pipeline_data/` — the 9 fitted artifacts (committed for reproducibility).
- `kit_dl/local_score.py` — the official scorer from the starter kit (wrapped by `src/official_scorer.py`).
- `src/train_models.py` — fits every artifact from labelled albums (incl. the nested-OOF two-stage training).
- `src/cv_official.py` — honest GroupKFold(5)-by-album evaluation with the official scorer.
- `src/count_sweep.py`, `src/ranker_sweep.py`, `src/type_vote_cv.py`, `src/dice_cv.py`, `src/stage2_cv.py` — paired-CV experiment harnesses (each lever measured vs 2 SE before adoption).
- `src/highlights_oracle.py` — the headroom decomposition that located the remaining headroom.
- `build_submission.py` — builds `submission.zip` and enforces the hard gates (zip size, isolated `python -I` run, 10k-photo latency, peak memory, per-artifact inference checks, official-scorer sanity).
- `docs/work/` — the sprint work register; `docs/notes/submission-log.md` — the full experiment ledger.

## Commands

```bash
.venv/Scripts/python.exe -m pytest tests -q          # 21 tests
.venv/Scripts/python.exe -I src/train_models.py train  # fit artifacts (needs kit data)
.venv/Scripts/python.exe -I src/cv_official.py         # held-out CV, official scorer
.venv/Scripts/python.exe build_submission.py           # build + verify submission.zip
```

## What the data taught us

- True keys are **narrative milestones** (a wedding story's keys cluster at ceremony moments), not even time-slices; near-duplicate bursts differ only in caption sub-fields.
- Stories are single-POI: POI change marks 93% of true boundaries vs 1% within-story — city changes only 13%.
- The caption JSON is rich enough to reach ~93% category accuracy from text alone; the residual errors are adjacent-category confusions (Festival vs Dining Out).
- A headroom oracle proved ~57 of the 58 lost highlights points sat in within-story photo choice — segmentation and counts were near-perfect.
- pandas 3.x traps: `to_datetime` resolution inference silently NaTs mixed-precision strings; `pd.Timestamp(int)` reads epoch ints as ns; EXIF `2024:05:01` parses as time-only year 0001.

## IP / provenance

Original work. Model artifacts are trained on the competition's provided training set (Huawei/Agorize starter kit, Dec 2026); the official scorer (`kit_dl/local_score.py`) is competition-provided, used locally for evaluation only and not redistributed beyond its original kit context.

## pandas 3.x trap

`pd.to_datetime` infers resolution from the first element and silently NaTs finer-precision strings — the pipeline parses timestamps per element (`_parse_timestamps`). Do not replace it.
