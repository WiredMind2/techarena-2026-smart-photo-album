# Lane A — D5 segmentation error taxonomy (2026-12-09)

Diagnostic only — no pipeline changes. Script: [src/lane_a_seg_taxonomy.py](lane_a_seg_taxonomy.py)
(runs to completion, prints the taxonomy; `python -I -X utf8 src/lane_a_seg_taxonomy.py`, ~4 min).

## Method

Adopted config (learned boundary HGB @ 0.5, noise-first @ 0.70, min_story_size 4) run on
held-out folds with the exact `src/boundary_cv.py` plumbing (`fit_artifacts` +
`fit_boundary_model` per fold on outer-train, 5 folds × 8 albums). The script re-implements
the serving segmentation path (chain over the non-marked subsequence, union-find @ 0.5,
`_assign_story_ids`, noise marking) and **asserts it reproduces `process_album`'s
story_ids exactly — 0/40 mismatches**, so every recorded pair feature is a decision the
shipped pipeline actually made.

- Reproduction: **mean seg = 95.84**, mean total = 73.98 over 40 albums. (The 95.84 matches
  the value recorded in `solution_pipeline.DEFAULTS`'s learned-boundaries comment for this
  plumbing; the 96.23 quoted in the brief differs by 0.39 — likely a different
  artifact/fold variant. All findings below are structural and relative, unaffected.)
- Photo level: 57,776 photos; noise-first marks 8.3% of photos. vs TRUE-Noise:
  precision 0.948 (259 false-positive marks on true-story photos), recall 0.903
  (511 unmarked true-noise photos).

## Headline: where the remaining 4.16 seg points go

True-story buckets: **matched 1407 / split 0 / merged 18 / missed 0 / partial 1** (1426 true
stories). Predicted stories: clean 1273, mixed 148, fake 7, stray 13. There are **no split
and no missed stories** — every remaining point sits in four measured buckets:

| Bucket | Count | Cost (seg pts, mean/40) | Evidence |
|---|---|---|---|
| **1. Merged true stories** (boundary model links across a true boundary) | 18 true stories, 20 pred stories, 42 failed chain links (14 albums with failed links, 13 with merge events) | **+0.96** net, counterfactual "cut every failed link" (task formula gives +0.47; excluding the 2 interleaved albums where naive cutting backfires: ~+1.28) | per-album `cf_cut`: athens +8.04, valencia +7.34, milan +4.03, rome +4.08, brussels +3.96, barcelona +3.88, krakow +3.91, dublin +3.63, warsaw +3.46, riga +3.24, london +3.26, prague +2.23 |
| **2. Stray fragments** (a pred story holding a leftover chunk of a true story already matched elsewhere — below the 30% split threshold) | 13 stories: bologna 5, prague 4, budapest/porto/seville/zurich 1 each | **+0.90**, counterfactual "fold fragment into the matched pred story" | one stray costs ~3.5–3.9 pts on its album (fragment IoU + the NP>NT denominator penalty): budapest +3.48, porto +3.91, seville +3.49, zurich +3.60, prague +10.69, bologna +10.63 |
| **3. Noise-classifier errors** (full-oracle marks counterfactual) | FP 259 photos; 148 mixed stories; 7 fake stories | **+1.71** total, decomposed: FP marks +0.80 (precision-oracle), FN absorbed into stories +0.40, FN fake stories +0.34, interaction ~+0.18 | fake stories concentrate in bologna (6 of 7, +10.92 of the +0.34 corpus cost); FP concentrates in riga (38), hamburg (20), edinburgh (18), paris (16) |
| **4. Interleaved same-POI story pairs** (residual) | 26 of 42 failed links: bologna act33/34 + act7/8, wroclaw act25/26, prague act13/14, athens act5/6 | **~+0.6** of the gap is not recoverable by any tested counterfactual (cf_both leaves wroclaw at **−11.16**) | pair features at those links are indistinguishable from within-story links |

Sum of buckets 1+2+3 = **3.57 of 4.16** (86% attributed with measured counterfactuals).
Counterfactuals measured independently from the same base; buckets overlap slightly.

## Bucket 1 — merges: the failed boundaries, with exact feature values

Failed boundary = a linked chain pair whose two sides carry different true story ids
(n=42). Contrast with correctly-broken boundaries (n=1256) and within-story linked pairs
(n=50,645):

| feature (raw units) | FAILED (42) | BROKEN (1256) | WITHIN linked (50,645) |
|---|---|---|---|
| gap_s med (p25–p75) | **306 (143–1363)** | 79,047 (17,811–354,353) | 5.7 (3.3–91.9) |
| distance km med | **0.12** | 2.21 | 0.06 |
| caption cosine med | **0.048** | 0.024 | 0.685 |
| model proba med | **0.924** (min 0.535) | 0.001 | 1.000 |
| POI change rate | **0.524** | 0.978 | 0.012 |
| poi_cat / district / aoi change | 0.52 / 0.24 / 0.29 | 0.96 / 0.72 / 0.89 | 0.01 / 0.01 / 0.01 |
| labels change rate | 0.833 | 0.908 | 0.207 |

Three failure subgroups (overlap: (c) cuts across (a)/(b); exact per-link values in the
script's final table):

- **(a) POI-revisit merges — 10 links, poi_ch=0, gap 1451–8637 s, ≤0.6 km, cos ≤0.23.**
  The story pair returns to the *same* POI hours later (afternoon vs evening at one venue).
  The model links them because every local feature says "same place". All 10:
  brussels 22→23 gap 8637 s proba 0.815; riga 17→18 gap 7203 s proba 0.567; milan 14→15
  gap 6523 s proba 0.622; rome 23→24 gap 6254 s proba 0.950; warsaw 6→7 gap 6061 s
  proba 0.665; valencia 10→11 gap 3142 s proba 0.846; bologna 5→6 gap 2653 s proba 0.811;
  bologna 23→24 gap 1929 s proba 0.944; valencia 3→4 gap 1485 s proba 0.867;
  athens 31→32 gap 1451 s proba 0.936.
- **(b) POI-changed-but-linked — 22 links, poi_ch=1, gap 12–2215 s, km 0.01–6.64,
  proba 0.535–0.999** (e.g. athens 15→16 gap 301 s km 6.64 proba 0.980; barcelona 31→32
  gap 395 s km 4.41 proba 0.962; london 14→15 gap 1021 s km 6.01 proba 0.583;
  krakow 28→29 gap 2215 s cos 0.515 proba 0.836).
- **(c) Interleaved same-POI pairs — 26 of the 42 links carry interleaved=1**
  (bologna 33↔34 ×9 with poi_ch=0; bologna 7↔8 ×4, wroclaw 25↔26 ×6, prague 13↔14 ×6,
  athens 5→6 ×1 with poi_ch=1): gap 4–1099 s, km ≤0.09 where POI is unchanged.
  Pair features cannot separate these from within-story pairs.

Key negative results (both measured, both kill obvious "fixes"):

- **Threshold tuning is a dead end**: 30/42 failed boundaries have proba ≥ 0.8 — the model
  is *confidently* wrong. Raising the threshold to 0.6/0.7/0.8 cuts 36/33/30 failed but
  **loses 50,640/50,633/50,612 of the 50,645 within-story links** (destroys segmentation).
- **Noise-first ordering is not causing merges**: only 1/42 failed chain pairs skips a
  noise-marked row (within-linked pairs: 927/50,645 do — same rate).

### What-if single rules at the chain level (cut = link suppressed)

| rule | fixes | collateral |
|---|---|---|
| gap > 700 s | 13/42 failed | loses 1,508/50,645 within links (3.0%) |
| **poi SAME and gap > 1200 s** | **10/20 poi_ch=0 failed** | **loses 120/50,035 (0.24%)** |
| **poi SAME and gap > 1800 s** | **8/20** | **loses 13/50,035 (0.03%)** |
| poi SAME and gap > 3600 s | 5/20 | loses 1 |
| cosine < 0.68 (any) | 42/42 | loses 25,301 within links — useless |
| d_km > 0.57 | 11/42 | loses 5,058 within links |

The same-POI long-gap guard cleanly targets subgroup (a): at 1200 s it repairs the
rome/milan/brussels/warsaw/riga/valencia-s8/bologna-s4 family (measured cf_cut for the
clean single-merge albums rome 4.08 + milan 4.03 + brussels 3.96 + warsaw 3.46 + riga
3.24 + most of valencia's 7.34 ≈ **+0.55–0.9 corpus seg points**), at ~3% → 0.03%
within-link collateral. It cannot touch subgroups (b)/(c).

## Bucket 2 — noise errors: FP and FN live in different albums

- FP marks (true photo → Noise, shrinking a matched story's IoU): 259 photos = +0.80 pts.
  Worst: riga 38 (+2.83 on that album alone), hamburg 20, edinburgh 18, paris 16,
  bordeaux 14, brussels 13.
- FN photos (true-noise kept): 511 photos. Absorbed into stories: 148 mixed stories,
  +0.40 pts (krakow 16 mixed, +2.03). Formed fake stories: 7, +0.34 pts — **6 of the 7
  fakes are in bologna** (117 FN photos there; fakes alone cost bologna +10.92 album pts).
- FP-heavy and FN-heavy albums are *disjoint* (riga vs bologna), so a global
  `noise_threshold` move cannot collect this ceiling — the 2026-12-09 end-to-end sweep
  (0.50→0.95 moved total by <0.2) already showed that. Collecting any of the +1.71 needs
  noise-model features/text, not a threshold.

## Bucket 3 — stray fragments: the mirror image of merges

13 pred stories are orphan chunks (≥4 photos, so min_story_size keeps them) of a true
story that is matched elsewhere. Mechanism: a within-story pair left unlinked because it
*looks* like a boundary — within-story unlinked pairs (n=6) have gap med 1217 s and
poi_ch rate 1.00, exactly the failed-boundary profile. Cost +0.90 pts; a cheap detector
exists: **any album with NP = NT+1** (budapest, porto, seville, zurich) — each extra pred
story costs ~2.7 denominator points plus the fragment IoU.

## Recommended fix, ranked by expected segmentation points

1. **Same-POI long-gap guard on the boundary link** — cut the link when `poi_ch=0 and
   gap > 1800 s` (1200 s collects 2 more merges at 0.24% collateral). Expected
   **+0.5–0.9 seg pts**; implemented as a serving rule in the link loop or as features
   (`gap_s > median_gap × k`, `poi_revisit` flag) retrained into the HGB. *Per the
   adoption rule: re-run `src/boundary_cv.py` paired deltas before adopting.*
2. **Stray-fragment absorption post-pass** — after `_assign_story_ids`, fold a pred story
   into its temporally adjacent pred story when the gap between them is < ~2 h, POI
   matches, and the combined size ≥ 4 (or, minimally, when NT-1 = NP detect + absorb).
   Ceiling **+0.90 pts**; needs a paired-CV arm because a wrong fold creates a merge.
3. **Boundary-model features for the medium-gap regime** — the 42 false links + 6 false
   cuts all live where gap ∈ [84 s, 1400 s]: add (a) log-gap minus album-median log-gap,
   (b) POI-change persistence over the previous 2–3 pairs (a real boundary changes POI
   for all following pairs; a within-story POI blip does not), (c) time-of-day jump.
   Targets subgroups (b) and the strays; ceiling ≈ +1.3–1.9.
4. **Noise-model precision/recall features** — ceiling +1.71 but FP/FN split by album;
   only worth it if a feature (not threshold) fixes both directions. Lowest priority per
   effort.
5. **Do NOT attempt**: threshold moves (measured destructive), naive failed-link cutting
   in interleaved albums (wroclaw −12.13), or pair-feature rules for subgroup (c)
   (bologna 33/34, wroclaw 25/26, prague 13/14) — those need story-level assignment and
   are ~0.6 pts.

## Caveats

- Merge-cost counterfactual cuts *all* differing-true-id links; in interleaved albums
  this fragments stories further (wroclaw cf_cut −12.13), so the +0.96 merge figure is a
  net lower bound and subgroup (c) is effectively unfixable by cutting.
- The task's estimate formula `(1−IoU)/max(NT,NP)` per merge gives +0.47 vs +0.96
  measured — the formula omits the unmatched second story of each merge.
- 95.84 reproduced vs 96.23 quoted: same plumbing as `boundary_cv.py` (which is the value
  recorded in DEFAULTS); verify which artifact set produced 96.23 before comparing costs
  against it.
