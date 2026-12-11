# Smart Photo Album — Story Dimension Analysis

Huawei Tech Arena 2026 Poland (submission deadline **2026-12-13**). A metadata-only pipeline: given a photo album DataFrame (AOI/POI fields, timestamp, structured-JSON captions), it adds `story_id` ("s0", … or "Noise"), `story_type` (19 categories or "-"), and `key_photo` ("Y"/"-").

**Server best: 76.2/100** (Submission 58287, Dec 10). Progression: 68.0 → 68.8 → 70.0 → 75.9 → 76.0 → 76.2 — every change attributed by a paired-CV prediction before submission.

## Server progression (each step predicted by paired CV, then server-verified)

| # | Change | Paired-CV Δ | Server Δ | Verdict |
|---|---|---|---|---|
| P0 | baseline (POI boundaries + noise 0.70 + caption ranker) | — | 68.0 | held-out CV 65.60 ± 6.65 predicted it within 1σ |
| P3 | min_story_size 3 → 4 | +0.93 ± 0.18 | +0.8 → 68.8 | transferred ≈ CV |
| P4 | two-stage key ranker (OOF stage-2 HGB) | +1.37 ± 0.27 | +1.2 → 70.0 | transferred ≈ CV |
| P5 | learned boundaries + noise-first + composition refit | +6.7 (composed) | +5.9 → 75.9 | transferred at ~0.85 slope |
| P7 | stage-2 refit on the 31-dim lexicon builder | +7.35 ± 0.83 | **+0.1 → 76.0** | **seg component transfer FAILED** |
| P8 | 6-feature HGB-Poisson count model | +1.99 ± 0.37 | **+0.2 → 76.2** | **count transfer FAILED** (see lesson) |

The transfer pattern, verified across 11 submissions: **structural changes transferred at ~0.85 slope early; everything measured late — component refits (+0.1/+0.2 of predicted) and a fully-controlled selection-stage rule (−0.1 of +0.748 predicted, P12) — delivered ≈ 0 on the server. The 40-kit-album paired CV has no predictive power for the hidden test albums at margins ≤ ~+2 total; it remains useful only as a no-go filter.**

## Layout

- `solution_pipeline.py` — **the submission file**. Standalone (stdlib + numpy/pandas/sklearn; `onnxruntime` only as a lazy import inside the transformer seam with a 31-column fallback): per-element timestamp parsing, noise-first ordering, learned story boundaries (union-find over predicted-boundary pairs), story-level type classifier, per-story key counts (HGB-Poisson over 6 story-context features), two-stage key-photo ranker (TF-IDF+LR stage 1 → HGB stage 2 over 31 story-relative features incl. context/delta text, + the cross-fitted bert-tiny transformer column served via int8 ONNX), photo-level noise classifier. Loads fitted models from `pipeline_data/`; heuristic fallbacks when absent.
- `pipeline_data/` — the 12 fitted artifacts (committed for reproducibility).
- `kit_dl/local_score.py` — the official scorer from the starter kit (wrapped by `src/official_scorer.py`).
- `src/train_models.py` — fits every artifact from labelled albums (nested-OOF two-stage training, fold-parameterized).
- `src/cv_official.py` — honest GroupKFold(5)-by-album evaluation with the official scorer.
- `src/lane_*.py` / `src/lane_*_REPORT.md` — the measured lane harnesses and reports: every idea got a pre-written gate (>2 SE, >+0.3), a kill-rule, and a report.
- `src/build_probe.py` — decomposition probes with cross-column checks (a probe must not move what it does not mean to move).
- `build_submission.py` — builds `submission.zip` (deterministic bytes: pinned member mtimes) and enforces the hard gates (zip size, isolated `python -I` run, 10k-photo latency ≤ 20 s, peak memory ≤ 1.5 GB, per-artifact inference checks incl. the real 6-feature count contract, official-scorer sanity).
- `docs/work/` — the sprint work register (US-001…US-013); `docs/notes/submission-log.md` — the full experiment ledger.

## What the data taught us

- True keys are **narrative milestones** (a wedding story's keys cluster at ceremony moments), not even time-slices; near-duplicate sibling bursts differ by one GIST clause.
- Stories are single-POI: POI change marks 93% of true boundaries vs 1% within-story; city changes only 13%.
- The LLM annotator's key judgment is only partially encoded in the captions: a near-duplicate train burst predicts its test twin's key label 88% of the time — label-transfer, not within-story ordering (the k-NN lane measured −1.44 end-to-end: competing bursts match the same popular landmarks, so the signal is a popularity prior with no within-story ordering information).
- The caption JSON reaches ~93% category accuracy from text alone; the residual errors are adjacent-category confusions (Traditional Festival vs Dining Out).
- **Metadata-only ceiling: highlights ~50–55 → total ~77–78.** The within-story headroom (~53 pp at the campaign start) resisted every measured text-model family (per-photo TF-IDF, burst-level text, coarse keyness, engineered features, fine-tuned transformers, listwise loss, k-NN near-duplicate, count calibration, Dice-optimal selection).

## Measured and rejected (each closed by its own pre-written gate)

| Lever | Paired-CV Δtotal | Why it failed |
|---|---|---|
| Burst keyness model (E1) | −2.34 ± 0.26 | burst-level scores too coarse vs per-photo |
| Burst text rankers (A') | −2.79 / −3.40 | burst TF-IDF cannot rank within-story |
| Transformer BCE fine-tune (T) | −6.73 (Δhl) — **RETRACTED**: the harness never measured the column (fitted 31 cols, served 32; the swallowed exception silently disabled stage-2) | misdiagnosis corrected by Lane T2: cross-fitted column = **+2.62 ± 0.21 (12.2σ), Δhl +6.55, 5/5 folds** |
| Listwise softmax loss (L4) | −14.95 (Δhl) | listwise scores much worse at selection |
| Engineered features (L0b) | −0.11 ± 0.12 | flat |
| k-NN near-duplicate burst keyness (K) | −1.44 ± 0.27, 0/5 folds | popularity prior, no within-story ordering; 90 s/10k latency |
| Dice-optimal selection | −1.02 ± 0.28 | worse than greedy at the scorer's matching math |
| Same-POI long-gap guard | −1.50 ± 0.29 | fragment penalty exceeds merge savings |
| Stage-2 feature wave 2 (B) | +0.02 ± 0.08 | flat |
| Per-photo type voting | +0.29 ± 0.23 | under the adoption bar |
| Count-rate calibration | dead | counts balanced (over 494 / under 401 / exact 531) |
| Milestone-vocabulary bump (F, λ=0.25) | +0.748 ± 0.193 CV, 5/5 folds — **server −0.1 (P12)** | third transfer failure: the two-sided accounting transferred to CV but not to the server |

## The harness-leak lesson (why the last two predictions over-delivered CV and under-delivered server)

`process_album` resolves missing pipe attributes with `getattr(self, "boundary_model", None)` and then **lazy-loads the shipped all-40 `boundary_model.pkl` from disk** — a CV harness whose pipe dict omits an artifact attribute silently scores that component **in-sample** on held-out albums. Verified for the lane harnesses: segmentation was in-sample in every held-out estimate. Paired deltas sharing the in-sample component stay valid only when the treatment does not interact with it: min_story_size / two-stage did not (P3/P4 transferred); count/burst treatments interact with grouping quality (P7/P8 did not transfer).

## Server decomposition (probe-measured, consistent across all three probe equations)

| Term | Value | Source |
|---|---|---|
| highlights h | **47.75** | P9 probe (58303: key_photo "-" → 57.1; h = (76.2 − 57.1)/0.4) |
| categorization c | **≈ 93.8** (with the held-out CV cat anchor; f ≈ 6.8%) | derived |
| segmentation s | **≈ 96.5** | derived: f+s = 103.33 (P10), c−f = 87.0 (P8−P9) |
| P10 check | 0.3·f + 0.3·s + 0.4·h = 50.1 ✓ (Submission 58307, story_type "-") | all three equations consistent |

The headroom ranking follows: highlights ~52 pp × 0.4 (measured-unreachable — see the rejected-lanes table), segmentation ~4 pp × 0.3 (component-level CV gains on it failed to transfer twice), categorization ~6 pp × 0.3 (adjacent-category confusions).

pandas 3.x traps recorded in [AGENTS.md](AGENTS.md): `to_datetime` resolution inference → NaT; `pd.Timestamp(int)` reads epoch ints as ns; EXIF `2024:05:01` parses time-only (year 0001).

## Reproducibility

```bash
.venv/Scripts/python.exe -m pytest tests -q           # unit + robustness tests
.venv/Scripts/python.exe -I src/train_models.py train  # fit artifacts (needs kit data)
.venv/Scripts/python.exe -I src/cv_official.py         # held-out CV, official scorer
.venv/Scripts/python.exe build_submission.py           # build + verify submission.zip
```

- The zip build is **byte-deterministic** (member mtimes pinned); a rebuild is content-identical to the archived best zip (`best_submission_20261211.zip`, sha1 `99190a92…`, verified CRC-per-member).
- Artifacts are sklearn 1.9.1 / numpy 2.5.4 / pandas 3.1.0 pickles exactly matching the eval environment.

## IP / provenance

Original work. Model artifacts are trained on the competition's provided training set (Huawei/Agorize starter kit, Dec 2026); the official scorer (`kit_dl/local_score.py`) is competition-provided, used locally for evaluation only and not redistributed beyond its original kit context.
