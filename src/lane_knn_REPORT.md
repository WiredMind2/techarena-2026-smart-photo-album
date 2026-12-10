# Lane K — burst k-NN keyness selection (K1, the direct test of the P0 mechanism)

Run: 2026-12-10, `.venv/Scripts/python.exe -I src/lane_knn_cv.py`, 40 kit train albums,
folds = `np.array_split(arange(40), 5)` (the lane_d folds), official scorer, paired
per-album deltas. Artifacts: full log `eval_out/lane_knn_results.txt`, per-album pickle
`eval_out/lane_knn_per_album.pkl`, smoke log `eval_out/lane_knn_smoke.txt` (fold 0,
identical numbers), photo-level coverage probe `eval_out/lane_knn_probe_dup.txt`
(script `src/lane_knn_probe_dup.py`).

## Arms

- **base** — the shipped selection, scored through `pipe.process_album` itself
  (fold-fitted artifacts incl. the 6-feature HGB-Poisson count model adopted
  2026-12-10, consumed via the full-context `_story_key_counts` call).
- **K1** — same groupings, counts and stage-2 scores; per story, bursts are ranked by
  a fold-fitted k-NN keyness score: cosine-weighted mean `is_key` of the top-5 train
  bursts with char_wb(3-5) TF-IDF cosine >= 0.9 (the exact P0 representation and
  threshold; no qualifying neighbor -> train prior). Top bursts contribute one shot
  each (the burst's LAST photo, the US-011 convention) up to k = the base per-story
  count; any remainder is filled with the best stage-2 photos outside chosen bursts.
  Stories whose candidate scores are flat (all equal, incl. all-at-prior) keep the
  shipped per-photo stage-2 selection — the k-NN signal is absent there, and the
  fallback keeps base behaviour (45.0% of stories: 647/1439).
- **K2** — pre-registered as "extra stage-2 column, OOF-ified"; NOT built, because its
  trigger (K1 Δhl > 0 in >=3/5 folds) failed at 0/5.

Fold-fitted only: TF-IDF vocabulary and the neighbor index are built over TRAIN-fold
bursts; held-out albums never enter the index.

## Plumbing self-checks (all passed before any delta was read)

1. **Replica (serving-exactness):** the hand reconstruction of the base selection
   (counts via the full-context call + context-window s1 texts + stage-2 +
   `_pick_story_keys`) equals `process_album`'s own `key_photo` column on **40/40
   albums, 0 mismatches**. This fixes the stale inline reconstruction visible in
   `eval_out/lane_d_final_results.txt` (40/40 mismatches there: 2-arg
   `_story_key_counts` rate-fallback + plain-text s1). Both arms here share identical
   per-story counts and stage-2 scores — the measured delta is purely the ranking rule.
2. **Base anchor:** 74.15 total / 42.84 hl — reproduces `lane_d_definitive`
   (2026-12-10, same folds, HGB counts) **exactly** (deterministic harness). The
   "~46.5" anchor in the lane brief is stale: 46.54 was the pre-HGB-count-model state
   (lane_d REPORT, 2026-12-09); today's shipped path re-anchors to 74.15/42.84.
3. **k-NN variance:** fold-level std 0.060/0.086/0.086/0.060/0.095 across folds. A
   per-album std of 0 is legitimate sparsity, not dead plumbing: e.g. bologna has zero
   photo-level train near-dups (max cosine 0.849; probe file), and athens has photo
   dups (19/1597, max 0.983) but no burst clearing 0.9.
4. **Cross-lane consistency:** 3135/31376 bursts (10.0%) have >=1 train near-dup —
   the count equals P0's n=3135 exactly (`eval_out/aprime_results.txt`), i.e. this
   lane probed precisely the P0 near-duplicate population (agreement 0.880 there).

## Variant table

| variant | mean_total | mean_hl | paired Δtotal ± SE | Δhl | folds Δhl>0 | gate |
|---|---|---|---|---|---|---|
| base | 74.15 | 42.84 | — | — | — | — |
| K1 | 72.71 | 39.24 | **-1.444 ± 0.266** | -3.609 | **0/5** | FAILS |
| K2 | not built | — | — | — | — | not triggered (0/5 < 3/5) |

Per-fold Δtotal (K1-base): -0.624 / -1.542 / -1.623 / -1.071 / -2.359 — negative in
**5/5 folds**. Gate (pre-written): Δtotal > 2 SE (0.532) AND > +0.3 AND Δhl > 0 in
>=4/5 folds. Measured: -1.444, Δhl -3.609, 0/5.

## Verdict: REJECT — lane closed after one variant (kill-rule honoured)

K2 not built. Nothing to wire into `solution_pipeline.py`.

## Why (mechanism)

P0 measured the right quantity for a *label-transfer claim*: a held-out burst with a
>0.9-cosine train duplicate carries that duplicate's key label 88% of the time. But
selection does not need a burst-level label — it needs a *within-story ordering* of
candidate bursts, and the two come apart in exactly the regime P0 created. The
near-duplicate population is template-repeated landmark shots: the probe shows
coverage is bimodal, with ~1/3 of albums carrying 150-260 exact-duplicate photos each
(many at cosine 1.000) and the rest almost none. Within a story, several candidate
bursts typically match the *same popular landmarks*, so their k-NN scores all sit near
the POI-level key rate — the score estimates marginal P(key | caption text), a
cross-album popularity prior, which is close to constant among a story's own
competitors and carries no information about *this* story's narrative culmination.
Where the score did vary (55% of stories), its advice displaced the shipped stage-2
per-photo ranking — and the last-in-burst shot convention forfeited stage-2's
photo-level ordering inside every chosen burst. The result was a consistent
loss (negative in 5/5 folds) concentrated in the stories the fallback did not
protect. Consistently, the A' lane's text-matching burst rankers failed the same way
end-to-end (-2.79/-3.40) even though the matcher's *agreement* was high: agreement
with a noisy binary label is achievable by any popularity prior, while within-story
ranking gain is not. The near-duplicate mechanism is real (88% agreement) but it
answers "does this kind of burst ever hold a key", not "which of *these* bursts holds
this story's key" — the question the scorer pays for.

## Latency note (adoption-blocking regardless of accuracy)

k-NN scoring cost 523 s over 57,776 photos = **9.06 s per 1,000 photos (~90 s per
10k)** — nearly 1.5x the ENTIRE serving budget (60 s/10k; the shipped pipeline runs
5.7 s/10k). The cost is the chunked sparse matmul against the ~34k-burst char_wb(3-5)
TF-IDF index and is roughly per-album constant. Any future variant of this idea needs
a cheaper index (word-only TF-IDF, dimension cap, or approximate NN) before its
accuracy is even worth measuring.

## Caveats

- The CV pipe loads the SHIPPED `boundary_model.pkl` from disk (the lane_d harness
  convention); it is identical across arms and cancels in the paired delta, but the
  base arm is not fold-clean in segmentation.
- `fit_stage2_model` is used with `context=False` (the lane_d/anchor convention);
  serving computes s1 over context-window texts. This skew is in both arms equally.
- K1's ranking hyperparameters (k=5 neighbors, tau=0.9 = P0's threshold, cosine
  weights, last-in-burst shot) were fixed a priori from P0/US-011; no tuning was run
  (2-variant kill-rule budget).
