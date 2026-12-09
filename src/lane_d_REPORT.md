# Lane D — per-story key-count model upgrade (paired GroupKFold(5), official scorer)

Run: 2026-12-09, `python -I src/lane_d_count_cv.py`, 40 kit train albums, 5 folds of 8.
Full log: `src/lane_d_full.log` (smoke log: `src/lane_d_smoke.log`, fold 0 only — identical numbers).

## Arms

- **base** — shipped count model: `PoissonRegressor(alpha=1.0)` on `[log1p(size)]` (`train_models.fit_count_model`), k clamped to `[1, 15]` and `min(k, size)` exactly as `solution_pipeline._story_key_counts` does.
- **up** — upgraded: `StandardScaler + PoissonRegressor(alpha=1.0)` on 6 per-story features `[log1p(size), distinct POI count, log1p(duration s), story-type hashed ordinal (_stable_ordinal(type, 19)), mean P(noise), distinct title clusters]`, trained on outer-train **TRUE** stories, label = TRUE key count.
- **oracle** — k per **matched** predicted story set to the matched TRUE key count (scorer's own Hungarian-IoU matching, reimplemented with `linear_sum_assignment`); unmatched stories keep base k. Count-only ceiling on held-out folds.

Plumbing copied from `src/stage2_cv.py` / `src/d1_forensic.py`. Segmentation, types, stage-1 and stage-2 scores are **identical in all arms**: the arms differ only in the selection count k fed to `_pick_story_keys` (two-pass serving reconstruction). Stage-2 feature columns that carry k_pred keep base counts in every arm — this isolates the count effect and avoids a stage-2 train/serve skew. A real adoption would also retrain stage-2 on the new counts (not measured here).

**Plumbing verification:** the base-arm replica reproduced `process_album`'s own `key_photo` column on **40/40 albums with 0 mismatches** — the reconstruction is serving-exact.

## Paired deltas (per-album, n=40)

| arm | mean_total | mean_hl | keys picked | paired Δtotal (mean ± SE) | Δhl | >2SE | >+0.3 |
|---|---|---|---|---|---|---|---|
| base | 75.63 | 46.54 | 4848 | — | — | — | — |
| up | 75.73 | 46.79 | 4853 | **+0.099 ± 0.093** | +0.248 | no | no |
| oracle | 76.19 | 47.94 | 4864 | **+0.559 ± 0.127** | +1.398 | yes | yes |

Per-fold Δtotal (up−base): +0.234 / −0.025 / +0.295 / −0.057 / +0.051 — sign flips across folds.
Per-fold Δtotal (oracle−base): +0.635 / +0.684 / +0.452 / +0.500 / +0.524 — positive in 5/5 folds.
True keys inside matched stories: 4826 (base picks 4848 → aggregate balance, but see per-story errors below).

## Per-story count error vs matched true count (all folds, n=1418 matched stories)

| arm | over | under | exact | mean (k−true) | median \|diff\| |
|---|---|---|---|---|---|
| base | 530 (37.4%) | 330 (23.3%) | 558 (39.4%) | −0.011 | 1 |
| up | 358 (25.2%) | 313 (22.1%) | 747 (52.7%) | −0.002 | 0 |
| oracle | 0 | 0 | 1418 (100%) | 0.000 | 0 |

**Residual balance:** the upgraded model does what it was designed to do — per-story errors move sharply toward balance (exact 39.4% → 52.7%, over-stories 530 → 358, mean bias −0.011 → −0.002). Note base is *not* per-story balanced despite aggregate balance: many small overs (+1) are offset by fewer but larger unders. D1's forensic (`over 494 / under 401 / exact 531`) differs slightly from this base row because D1's inline k_pred omitted the `min(k, size)` clamp; this run is serving-exact.

## Verdict: REJECTED (keep the single-feature count model)

Adoption rule (written before measuring): adopt only if paired mean Δtotal > 2 SE **and** > +0.3.
Measured: +0.099 vs 2·SE = 0.186 — fails both. The error distribution improved materially but converts to only ~18% of the available headroom (0.099 of 0.559).

**Count-only ceiling:** +0.559 ± 0.127 total, +1.398 highlights — count residual still costs ~0.56 total points on held-out folds, positive in every fold. If this lane is revisited, the headroom is real but these six linear-Poisson features do not capture it; a candidate for the remaining gap is a non-linear count model (e.g. HGB Poisson) or fixing only the systematic over-count (the 530 over-stories).

## Caveats

- Type feature is a hashed ordinal (md5 mod 19 via `solution_pipeline._stable_ordinal`) — trained on the TRUE type, served the PREDICTED type; a linear model can barely use it, by design of the spec.
- Noise P(mean) at train time is in-sample (fold noise model on its own training albums), same convention as the existing fits.
- Stage-2 k_pred features kept at base counts in all arms (isolation, see above); adopting any upgraded count model should refit stage-2 before shipping.
- Deterministic: smoke fold 0 (+0.234) reproduced exactly in the full run.
