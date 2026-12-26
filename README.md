# Smart Photo Album: story dimension analysis

Huawei Tech Arena 2026 Poland (submission deadline 2026-12-13). A metadata-only pipeline. Given a photo album table (place fields, timestamp, structured JSON captions), it adds `story_id` ("s0", ... or "Noise"), `story_type` (19 categories or "-") and `key_photo` ("Y" or "-"). No image pixels are used.

## Result

**Best server score: 93.8 / 100** (submission 58577, 2026-12-13). Source: [`docs/notes/submission-log.md`](docs/notes/submission-log.md) (table "scene selection through the final upload") and [`docs/work/items/US-026.md`](docs/work/items/US-026.md). The server returned only the total, never the component scores or the hidden labels.

Server scores of the submissions recorded in the repo:

| Submission | Server score | What changed |
|---|---:|---|
| 58287, 58308, 58316, 58405 | 76.2 | Per-photo key-photo ranker (two-stage TF-IDF + gradient boosting). Same archive scored four times. |
| 58400 | 75.9 | Adds a fine-tuned bert-tiny score as a ranker feature: **-0.3**, so it was dropped |
| 58532 | 84.7 | Scene-level selector (conditional logit over scenes) |
| 58542 | 88.7 | Integer selector and type-aware re-ranker |
| 58545 | 89.3 | Balanced type model, burst rule for albums with mostly distinct titles |
| 58550 | 92.4 | Context grouping, type evidence, comparison with earlier scenes |
| 58577 | **93.8** | Adaptive highlight selection |

The main lever was the highlights term (`key_photo`): choosing key photos by **scene** instead of ranking each photo alone moved the server score from 76.2 to 88.7 ([US-018](docs/work/items/US-018.md)).

Local numbers are not server numbers. The adaptive model scored 96.61 and 96.67 on two album-held-out five-fold checks over the 40 development albums, which is 2.84 points above its server score ([US-026](docs/work/items/US-026.md)). The 40 albums also informed many design decisions. Several later candidates (Sequence, Focus and others) have local scores above 96 and **were never submitted**, so this repo claims no server score for them.

## Tests

```bash
python -m pip install -r requirements.txt pytest pytest-cov
python -m pytest tests -q --cov=.
```

Measured on 2026-12-25 (Python 3.12.10, pytest 9.2.0, pandas 3.1.0, scikit-learn 1.9.1, numpy 2.5.4, Windows):

- **153 passed in 97.9 s** with the competition scorer present at `kit_dl/local_score.py`.
- Line coverage: `solution_pipeline.py` 80% (1051 statements). All non-test Python in the repo, including the research scripts, 63% (5097 statements).
- Without the scorer, `tests/test_robustness.py` and `tests/test_tf_hardening.py` fail at collection. With those two files ignored, 116 tests pass and 11 more fail with `official scorer missing`. The scorer is part of the competition starter kit and is not redistributed here.

## Reproduce

The competition data and the starter kit are **not included**. Participants download them from the competition site. Place the training albums under `train/` and the official scorer at `kit_dl/local_score.py`.

```bash
python -m venv .venv && . .venv/bin/activate        # Python 3.12; on Windows use .venv\Scripts\activate
pip install -r requirements.txt                      # add torch (CPU wheel) for the research builds
python src/train_models.py train                     # fits the artifacts in pipeline_data/
python src/cv_official.py                            # held-out CV with the official scorer
python build_submission.py                           # builds and verifies submission.zip
python hunt_out/build15.py                           # builds the submitted 93.8 archive (submission_adaptive.zip)
python hunt_out/build15.py --cv sorted               # album-held-out check (96.61 local); also --cv rotated
```

Notes:

- `pipeline_data/` holds the artifacts of the **earlier 76.2 pipeline**. The scene-selector models behind 93.8 are trained by `hunt_out/build*.py` from the competition training data and are not committed. The submitted archives (`*.zip`) are not in the repo either.
- Docs and commands elsewhere in the repo use `.venv/Scripts/python.exe` (Windows).
- Entry point of the submission: `solution_pipeline.py` (stdlib, numpy, pandas, scikit-learn; `onnxruntime` only as a lazy import).

## Layout

| Path | Content |
|---|---|
| `solution_pipeline.py` | The submission file: noise-first ordering, learned story boundaries, story type classifier, key-photo selection |
| `hunt_out/` | The scene-structured highlight selector and its builders (`build7.py` to `build27.py`), validators and audits |
| `src/` | Training, official-scorer wrapper, cross-validation, one `lane_*.py` and report per measured idea |
| `tests/` | 153 tests: pipeline contract, robustness, selectors, transformer seam |
| `docs/notes/submission-log.md` | Full experiment ledger |
| `docs/notes/pipeline-history-p0-p14.md` | Archived README of the 76.2 pipeline (P0 to P14) |
| `docs/work/` | Sprint work register (user stories with evidence) |
| `docs/HANDOFF.md`, `hunt_out/FINDINGS.md` | Handoff and findings |

## What the data taught us

- True keys are narrative milestones (the last shot of a beat), not evenly spaced photos.
- Stories are single-POI: a POI change marks 93% of true boundaries and 1% of within-story steps.
- Gates were written before measurement (paired CV, a minimum gain, a kill rule). Most ideas closed negative. The ledger records both the failures and the two self-caught measurement errors (a probe-decomposition algebra error and a swallowed exception that disabled a ranker stage). See the archived README for the details.

## Provenance and licences

- Original work for the competition. Model artifacts in `pipeline_data/` are trained on the competition training set, which is not redistributed. The TF-IDF vocabularies in the vectorizer pickles are derived from that set.
- Pretrained model: `google/bert_uncased_L-2_H-128_A-2` (bert-tiny), licence Apache-2.0 per its model card, fine-tuned for a key-photo score. It scored -0.3 on the server (submission 58400), so the transformer column is switched off in the shipped pipeline (`DEFAULTS["tf_column"] = False`, `solution_pipeline.py` line 366). The int8 ONNX export and vocabulary remain in `pipeline_data/`.
- Pickle files execute code when loaded. Load only files you trust.
- No licence has been chosen for this repository yet.
